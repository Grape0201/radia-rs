use glam::Vec3A;
use rayon::prelude::*;

use crate::csg::{CSG_CACHE_LEN, CsgEvaluator, EMPTY_CACHE_SENTINEL, World};
use crate::mass_attenuation::MaterialIndex;
use crate::primitive::{BATCH_SIZE, RayBatch64};
use crate::simd_math::{F32x4, exp_f32x4};
use crate::source::PointSource;

pub trait DoseCollector {
    /// Set to `true` for collectors that discard all callbacks, enabling compile-time fast paths.
    const IS_NOOP: bool = false;

    fn begin_detector(&mut self, position: Vec3A);
    fn begin_source(&mut self, position: Vec3A, intensity: f32);
    fn record_ray_segment(
        &mut self,
        material_id: Option<MaterialIndex>,
        physical_thickness: f32,
        optical_thickness: f32,
    );
    fn record_buildup_material(&mut self, material_id: Option<MaterialIndex>);
    fn record_energy_group(
        &mut self,
        group_index: usize,
        uncollided_flux: f32,
        buildup: f32,
        uncollided_dose: f32,
        total_dose: f32,
    );
    fn merge(&mut self, other: Self)
    where
        Self: Sized;
}

#[derive(Default)]
pub struct FastCollector;

impl DoseCollector for FastCollector {
    const IS_NOOP: bool = true;

    #[inline(always)]
    fn begin_detector(&mut self, _: Vec3A) {}
    #[inline(always)]
    fn begin_source(&mut self, _: Vec3A, _: f32) {}
    #[inline(always)]
    fn record_ray_segment(&mut self, _: Option<MaterialIndex>, _: f32, _: f32) {}
    #[inline(always)]
    fn record_buildup_material(&mut self, _: Option<MaterialIndex>) {}
    #[inline(always)]
    fn record_energy_group(&mut self, _: usize, _: f32, _: f32, _: f32, _: f32) {}
    #[inline(always)]
    fn merge(&mut self, _: Self) {}
}

/// Reusable per-thread working buffers to eliminate heap allocations inside hot loops.
pub(crate) struct KernelScratch {
    batch: RayBatch64,
    t_mins: Vec<f32>,
    t_maxs: Vec<f32>,
    events: Vec<u64>,
    segments_buffer: Vec<(Option<MaterialIndex>, f32)>,
    grouped_segments: Vec<(MaterialIndex, f32)>,
    total_ots: Vec<f32>,
    ot_batch: Vec<f32>,
    csg_cache: [(u64, u16); CSG_CACHE_LEN],
}

impl KernelScratch {
    pub(crate) fn new(n_prims: usize, num_groups: usize) -> Self {
        Self {
            batch: RayBatch64::new(),
            t_mins: vec![f32::INFINITY; n_prims * BATCH_SIZE],
            t_maxs: vec![f32::NEG_INFINITY; n_prims * BATCH_SIZE],
            events: Vec::with_capacity(n_prims * 2),
            segments_buffer: Vec::with_capacity(32),
            grouped_segments: Vec::with_capacity(32),
            total_ots: vec![0.0; num_groups],
            ot_batch: vec![0.0; num_groups * BATCH_SIZE],
            csg_cache: [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN],
        }
    }

    #[inline]
    fn ensure_capacity(&mut self, n_prims: usize, num_groups: usize) {
        let range_len = n_prims * BATCH_SIZE;
        if self.t_mins.len() < range_len {
            self.t_mins.resize(range_len, f32::INFINITY);
            self.t_maxs.resize(range_len, f32::NEG_INFINITY);
        }
        if self.total_ots.len() < num_groups {
            self.total_ots.resize(num_groups, 0.0);
        }
        let ot_len = num_groups * BATCH_SIZE;
        if self.ot_batch.len() < ot_len {
            self.ot_batch.resize(ot_len, 0.0);
        }
    }
}

thread_local! {
    static KERNEL_SCRATCH: std::cell::RefCell<KernelScratch> =
        std::cell::RefCell::new(KernelScratch::new(0, 0));
}

#[inline]
fn with_kernel_scratch<R>(
    n_prims: usize,
    num_groups: usize,
    needs_cache: bool,
    f: impl FnOnce(&mut KernelScratch) -> R,
) -> R {
    KERNEL_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.ensure_capacity(n_prims, num_groups);
            if needs_cache {
                guard.csg_cache = [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN];
            }
            f(&mut guard)
        } else {
            let mut local = KernelScratch::new(n_prims, num_groups);
            f(&mut local)
        }
    })
}

#[inline]
fn with_prefactors<R>(
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    let n = conversion_factors.len();
    if n <= 32 {
        let mut buf = [0.0f32; 32];
        for ig in 0..n {
            buf[ig] = conversion_factors[ig] * intensity_by_group[ig];
        }
        f(&buf[..n])
    } else {
        let mut vec = vec![0.0f32; n];
        for ig in 0..n {
            vec[ig] = conversion_factors[ig] * intensity_by_group[ig];
        }
        f(&vec)
    }
}

/// Determine the appropriate buildup material ID for a ray path.
///
/// Rule:
/// 1. Group segments into contiguous blocks of the same material.
/// 2. Compare the last block (closest to detector) with the previous distinct material block.
/// 3. If the previous block's optical thickness is larger than the last block's, adopt the previous material.
pub fn select_buildup_material(
    grouped_segments: &[(MaterialIndex, f32)],
    mus: &[f32],
    num_groups: usize,
    ig: usize,
) -> Option<MaterialIndex> {
    if grouped_segments.is_empty() {
        return None;
    }

    let last_idx = grouped_segments.len() - 1;
    let (last_mat, last_len) = grouped_segments[last_idx];
    let last_ot = mus[last_mat * num_groups + ig] * last_len;

    if grouped_segments.len() >= 2 {
        let (prev_mat, prev_len) = grouped_segments[last_idx - 1];
        let prev_ot = mus[prev_mat * num_groups + ig] * prev_len;
        if prev_ot > last_ot {
            return Some(prev_mat);
        }
    }

    Some(last_mat)
}

#[inline(always)]
fn select_buildup_from_last_two(
    last_mat: Option<MaterialIndex>,
    last_len: f32,
    prev_mat: Option<MaterialIndex>,
    prev_len: f32,
    mu_data: &[f32],
    num_groups: usize,
    ig: usize,
) -> Option<MaterialIndex> {
    let lm = last_mat?;
    let last_ot = mu_data[lm * num_groups + ig] * last_len;
    if let Some(pm) = prev_mat {
        let prev_ot = mu_data[pm * num_groups + ig] * prev_len;
        if prev_ot > last_ot {
            return Some(pm);
        }
    }
    Some(lm)
}

fn calculate_dose_rate_inner<C: DoseCollector>(
    physics: &crate::physics::MaterialPhysicsTable,
    world: &World,
    evaluator: &CsgEvaluator<'_>,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    prefactors: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    collector: &mut C,
    scratch: &mut KernelScratch,
) -> f64 {
    let mut total_dose = 0.0f64;
    let num_groups = conversion_factors.len();
    let n_prims = world.primitives.len();
    let mu_data = physics.get_mu_data();
    let no_buildup = physics.all_buildup_constant_one();

    scratch.ensure_capacity(n_prims, num_groups);

    if !C::IS_NOOP {
        collector.begin_detector(detector_position);
    }

    let has_rpps = world.primitives.has_rpps();

    for source_batch in sources.chunks(BATCH_SIZE) {
        let batch_len = source_batch.len();
        scratch
            .batch
            .fill_from_sources(source_batch, detector_position, has_rpps);

        if n_prims > 0 {
            world.primitives.get_ranges_batched_soa(
                &scratch.batch,
                &mut scratch.t_mins,
                &mut scratch.t_maxs,
            );
        }

        if C::IS_NOOP {
            // Fast path: zero intermediate segment allocation, fused SoA SIMD physics evaluation.
            let padded = (batch_len + 3) & !3;
            if batch_len == BATCH_SIZE {
                scratch.ot_batch[..num_groups * BATCH_SIZE].fill(0.0);
            } else {
                for ig in 0..num_groups {
                    let base = ig * BATCH_SIZE;
                    scratch.ot_batch[base..base + padded].fill(0.0);
                }
            }

            let mut last_mats = [None; BATCH_SIZE];
            let mut last_lens = [0.0f32; BATCH_SIZE];
            let mut prev_mats = [None; BATCH_SIZE];
            let mut prev_lens = [0.0f32; BATCH_SIZE];

            for i in 0..batch_len {
                if !scratch.batch.valid[i] {
                    continue;
                }
                let ray_len = scratch.batch.ray_len[i];
                let mut l_mat: Option<MaterialIndex> = None;
                let mut l_len = 0.0f32;
                let mut p_mat: Option<MaterialIndex> = None;
                let mut p_len = 0.0f32;

                world.trace_ray_fast_soa(
                    i,
                    ray_len,
                    &scratch.t_mins,
                    &scratch.t_maxs,
                    evaluator,
                    &mut scratch.events,
                    &mut scratch.csg_cache,
                    |mat_id, length| {
                        if let Some(m_idx) = mat_id {
                            if !no_buildup {
                                if l_mat == Some(m_idx) {
                                    l_len += length;
                                } else {
                                    p_mat = l_mat;
                                    p_len = l_len;
                                    l_mat = Some(m_idx);
                                    l_len = length;
                                }
                            }
                            let mus = &mu_data[m_idx * num_groups..(m_idx + 1) * num_groups];
                            for (ig, &mu) in mus.iter().enumerate() {
                                scratch.ot_batch[ig * BATCH_SIZE + i] += mu * length;
                            }
                        }
                    },
                );

                if !no_buildup {
                    last_mats[i] = l_mat;
                    last_lens[i] = l_len;
                    prev_mats[i] = p_mat;
                    prev_lens[i] = p_len;
                }
            }

            let mut source_doses = [0.0f32; BATCH_SIZE];

            if no_buildup {
                for (ig, &pf) in prefactors.iter().enumerate() {
                    let pref = F32x4::splat(pf);
                    let ot_slice = &scratch.ot_batch[ig * BATCH_SIZE..];
                    for i in (0..padded).step_by(4) {
                        let ot4 = F32x4::load(&ot_slice[i..]);
                        let att4 = exp_f32x4(ot4.neg());
                        let cur = F32x4::load(&source_doses[i..]);
                        pref.mul_add(att4, cur).store(&mut source_doses[i..]);
                    }
                }
            } else {
                let mut bmat = [None; BATCH_SIZE];
                for (ig, &pf) in prefactors.iter().enumerate() {
                    let pref = F32x4::splat(pf);
                    let ot_slice = &scratch.ot_batch[ig * BATCH_SIZE..];

                    for i in 0..batch_len {
                        bmat[i] = select_buildup_from_last_two(
                            last_mats[i],
                            last_lens[i],
                            prev_mats[i],
                            prev_lens[i],
                            mu_data,
                            num_groups,
                            ig,
                        );
                    }

                    for i in (0..batch_len).step_by(4) {
                        if i + 4 <= batch_len
                            && bmat[i] == bmat[i + 1]
                            && bmat[i] == bmat[i + 2]
                            && bmat[i] == bmat[i + 3]
                        {
                            let ot4 = F32x4::load(&ot_slice[i..]);
                            let val4 = if let Some(mat_id) = bmat[i] {
                                physics.eval_attenuated_buildup_x4(mat_id, ig, ot4)
                            } else {
                                exp_f32x4(ot4.neg())
                            };
                            let cur = F32x4::load(&source_doses[i..]);
                            pref.mul_add(val4, cur).store(&mut source_doses[i..]);
                        } else {
                            let end = (i + 4).min(batch_len);
                            for k in i..end {
                                let total_ot = ot_slice[k];
                                let buildup = if let Some(mat_id) = bmat[k] {
                                    physics.get_buildup(mat_id, ig, total_ot)
                                } else {
                                    1.0
                                };
                                source_doses[k] += pf * (-total_ot).exp() * buildup;
                            }
                        }
                    }
                }
            }

            for i in 0..batch_len {
                if scratch.batch.valid[i] {
                    total_dose += (scratch.batch.inv_4pi_dist2[i] * source_doses[i]) as f64;
                }
            }
        } else {
            // Detailed collector path: reuses SoA intersections and compiled CSG sweep-line.
            for (i, source) in source_batch.iter().enumerate() {
                let src_pos = Vec3A::from(source.position);
                collector.begin_source(src_pos, source.intensity);
                if !scratch.batch.valid[i] {
                    continue;
                }

                let ray_len = scratch.batch.ray_len[i];
                scratch.segments_buffer.clear();
                world.trace_ray_fast_soa(
                    i,
                    ray_len,
                    &scratch.t_mins,
                    &scratch.t_maxs,
                    evaluator,
                    &mut scratch.events,
                    &mut scratch.csg_cache,
                    |mat_id, length| scratch.segments_buffer.push((mat_id, length)),
                );

                scratch.grouped_segments.clear();
                scratch.total_ots[..num_groups].fill(0.0);
                for &(mat_id, length) in &scratch.segments_buffer {
                    if let Some(m_idx) = mat_id {
                        if let Some(last) = scratch.grouped_segments.last_mut() {
                            if last.0 == m_idx {
                                last.1 += length;
                            } else {
                                scratch.grouped_segments.push((m_idx, length));
                            }
                        } else {
                            scratch.grouped_segments.push((m_idx, length));
                        }

                        let mus = &mu_data[m_idx * num_groups..(m_idx + 1) * num_groups];
                        for ig in 0..num_groups {
                            scratch.total_ots[ig] += mus[ig] * length;
                        }
                    }
                    collector.record_ray_segment(mat_id, length, 0.0);
                }

                let geo_src = scratch.batch.inv_4pi_dist2[i];
                let mut source_dose = 0.0f32;

                for ig in 0..num_groups {
                    let buildup_material_id = select_buildup_material(
                        &scratch.grouped_segments,
                        mu_data,
                        num_groups,
                        ig,
                    );
                    collector.record_buildup_material(buildup_material_id);

                    let total_ot = scratch.total_ots[ig];
                    let buildup = if let Some(mat_id) = buildup_material_id {
                        physics.get_buildup(mat_id, ig, total_ot)
                    } else {
                        1.0
                    };
                    let material_attenuation = (-total_ot).exp();

                    let uncollided_flux = material_attenuation * intensity_by_group[ig];
                    let uncollided_dose = conversion_factors[ig] * uncollided_flux;
                    let group_total_dose = uncollided_dose * buildup;

                    collector.record_energy_group(
                        ig,
                        uncollided_flux * geo_src,
                        buildup,
                        uncollided_dose * geo_src,
                        group_total_dose * geo_src,
                    );

                    source_dose += prefactors[ig] * material_attenuation * buildup;
                }

                total_dose += (geo_src * source_dose) as f64;
            }
        }
    }

    total_dose
}

pub fn calculate_dose_rate(
    physics: &crate::physics::MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    collector: &mut impl DoseCollector,
) -> f32 {
    let num_groups = conversion_factors.len();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();

    with_prefactors(conversion_factors, intensity_by_group, |prefactors| {
        with_kernel_scratch(n_prims, num_groups, needs_cache, |scratch| {
            calculate_dose_rate_inner(
                physics,
                world,
                &evaluator,
                conversion_factors,
                intensity_by_group,
                prefactors,
                detector_position,
                sources,
                collector,
                scratch,
            ) as f32
        })
    })
}

pub fn calculate_dose_rate_parallel<C: DoseCollector + Send + Default>(
    physics: &crate::physics::MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    chunk_size: usize,
    global_collector: &mut C,
) -> f32 {
    let num_groups = conversion_factors.len();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();
    let chunk_size = chunk_size.max(1);

    with_prefactors(conversion_factors, intensity_by_group, |prefactors| {
        if C::IS_NOOP {
            let total_dose: f64 = sources
                .par_chunks(chunk_size)
                .map(|source_chunk| {
                    with_kernel_scratch(n_prims, num_groups, needs_cache, |scratch| {
                        let mut collector = C::default();
                        calculate_dose_rate_inner(
                            physics,
                            world,
                            &evaluator,
                            conversion_factors,
                            intensity_by_group,
                            prefactors,
                            detector_position,
                            source_chunk,
                            &mut collector,
                            scratch,
                        )
                    })
                })
                .sum();
            total_dose as f32
        } else {
            let (total_dose, merged_collector) = sources
                .par_chunks(chunk_size)
                .fold(
                    || (0.0f64, C::default()),
                    |(mut dose_acc, mut collector), source_chunk| {
                        dose_acc +=
                            with_kernel_scratch(n_prims, num_groups, needs_cache, |scratch| {
                                calculate_dose_rate_inner(
                                    physics,
                                    world,
                                    &evaluator,
                                    conversion_factors,
                                    intensity_by_group,
                                    prefactors,
                                    detector_position,
                                    source_chunk,
                                    &mut collector,
                                    scratch,
                                )
                            });
                        (dose_acc, collector)
                    },
                )
                .reduce(
                    || (0.0f64, C::default()),
                    |(dose_a, mut coll_a), (dose_b, coll_b)| {
                        coll_a.merge(coll_b);
                        (dose_a + dose_b, coll_a)
                    },
                );

            global_collector.merge(merged_collector);
            total_dose as f32
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buildup::BuildupModel;
    use crate::csg::{Cell, FlatCSG, Instruction, PrimitiveStorage};
    use crate::physics::MaterialPhysicsTable;
    use crate::primitive::{Primitive, Ray};
    use crate::source::generate_sphere_source;
    use glam::Vec3;

    fn setup_dummy_physics() -> MaterialPhysicsTable {
        let mu_data = vec![0.0];
        let buildup_models = vec![BuildupModel::Constant(1.0)];
        MaterialPhysicsTable::generate_for_test(mu_data, buildup_models, 1, 1)
    }

    fn reference_calculate_dose_rate(
        physics: &MaterialPhysicsTable,
        world: &World,
        conversion_factors: &[f32],
        intensity_by_group: &[f32],
        detector_position: Vec3A,
        sources: &[PointSource],
    ) -> f64 {
        let num_groups = conversion_factors.len();
        let n_prims = world.primitives.len();
        let mu_data = physics.get_mu_data();
        let mut total_dose = 0.0f64;
        let mut ranges = vec![(f32::INFINITY, f32::NEG_INFINITY); n_prims];
        let mut segments = Vec::new();
        let mut grouped: Vec<(MaterialIndex, f32)> = Vec::new();
        let mut buf_ts = Vec::new();

        for src in sources {
            let origin = Vec3A::from(src.position);
            let ray = Ray {
                origin,
                vector: detector_position - origin,
            };
            let dist_sq = ray.vector.length_squared();
            if dist_sq < 1e-12 {
                continue;
            }
            if n_prims > 0 {
                world
                    .primitives
                    .get_ranges_batched(&[ray.clone()], &mut ranges);
                world.get_ray_segments_from_ranges(&ray, &ranges, &mut segments, &mut buf_ts);
            } else {
                segments.clear();
                segments.push((None, ray.vector.length()));
            }
            grouped.clear();
            let mut total_ots = vec![0.0f32; num_groups];
            for &(mat_id, len) in &segments {
                if let Some(m) = mat_id {
                    if let Some(last) = grouped.last_mut() {
                        if last.0 == m {
                            last.1 += len;
                        } else {
                            grouped.push((m, len));
                        }
                    } else {
                        grouped.push((m, len));
                    }
                    let mus = &mu_data[m * num_groups..(m + 1) * num_groups];
                    for ig in 0..num_groups {
                        total_ots[ig] += mus[ig] * len;
                    }
                }
            }
            let geo = 1.0 / (4.0 * std::f32::consts::PI * dist_sq);
            let mut source_dose = 0.0f32;
            for ig in 0..num_groups {
                let bmat = select_buildup_material(&grouped, mu_data, num_groups, ig);
                let ot = total_ots[ig];
                let buildup = bmat
                    .map(|m| physics.get_buildup_model(m, ig).calculate(ot))
                    .unwrap_or(1.0);
                source_dose += conversion_factors[ig] * intensity_by_group[ig] * (-ot).exp() * buildup;
            }
            total_dose += (src.intensity * geo * source_dose) as f64;
        }
        total_dose
    }

    #[test]
    fn test_unshielded_point_source_spectrum() {
        let world = World {
            primitives: PrimitiveStorage::new(),
            cells: vec![],
        };

        let source = PointSource {
            position: Vec3::ZERO,
            intensity: 100.0,
        };

        let detector = Vec3A::new(10.0, 0.0, 0.0);
        let physics = setup_dummy_physics();

        let conversion_factors = vec![1.0];
        let intensity_by_group = vec![1.0];

        let mut collector = FastCollector::default();
        let dose = calculate_dose_rate(
            &physics,
            &world,
            &conversion_factors,
            &intensity_by_group,
            detector,
            &[source],
            &mut collector,
        );

        let expected_geometric = 1.0 / (4.0 * std::f32::consts::PI * 100.0);
        let expected_dose = 100.0 * expected_geometric * 1.0;
        assert!((dose - expected_dose).abs() < 1e-6);
    }

    #[test]
    fn test_select_buildup_material() {
        let _num_groups = 1;
        let mu_data = vec![1.0, 2.0];

        assert_eq!(
            select_buildup_material(&[(0, 10.0)], &mu_data, 1, 0),
            Some(0)
        );
        assert_eq!(
            select_buildup_material(&[(0, 1.0), (1, 10.0)], &mu_data, 1, 0),
            Some(1)
        );
        assert_eq!(
            select_buildup_material(&[(0, 10.0), (1, 1.0)], &mu_data, 1, 0),
            Some(0)
        );
    }

    #[test]
    fn test_kernel_parity_with_scalar_reference() {
        let mut primitives = PrimitiveStorage::new();
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 100.0,
        });
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 2500.0,
        });
        primitives.add(Primitive::RectangularParallelPiped {
            min: Vec3A::new(55.0, -30.0, -30.0),
            max: Vec3A::new(65.0, 30.0, 30.0),
        });
        let world = World {
            primitives,
            cells: vec![
                Cell {
                    csg: FlatCSG {
                        instructions: vec![Instruction::PushPrimitive(0)],
                    },
                    material_id: 1,
                },
                Cell {
                    csg: FlatCSG {
                        instructions: vec![
                            Instruction::PushPrimitive(1),
                            Instruction::PushPrimitive(0),
                            Instruction::Difference,
                        ],
                    },
                    material_id: 0,
                },
                Cell {
                    csg: FlatCSG {
                        instructions: vec![Instruction::PushPrimitive(2)],
                    },
                    material_id: 1,
                },
            ],
        };
        world.validate().unwrap();

        let sources = generate_sphere_source(Vec3A::ZERO, 9.0, 6, 8, 10, 1.0);
        let detector = Vec3A::new(100.0, 5.0, -3.0);
        let cf = vec![1.0, 1.2, 0.8];
        let ibg = vec![0.5, 0.3, 0.2];

        // Case 1: With G-P buildup (finite optical thicknesses)
        let mu_data = vec![0.02, 0.015, 0.01, 0.12, 0.09, 0.07];
        let gp_models = vec![
            BuildupModel::GeometricProgression {
                a: 0.1,
                b: 2.0,
                c: 0.5,
                d: 0.05,
                xk: 14.0,
            },
            BuildupModel::GeometricProgression {
                a: 0.12,
                b: 2.1,
                c: 0.53,
                d: 0.04,
                xk: 14.4,
            },
            BuildupModel::GeometricProgression {
                a: 0.15,
                b: 1.8,
                c: 0.6,
                d: 0.03,
                xk: 14.0,
            },
            BuildupModel::GeometricProgression {
                a: 0.14,
                b: 1.5,
                c: 0.62,
                d: 0.035,
                xk: 13.5,
            },
            BuildupModel::GeometricProgression {
                a: 0.13,
                b: 1.6,
                c: 0.58,
                d: 0.04,
                xk: 13.8,
            },
            BuildupModel::GeometricProgression {
                a: 0.16,
                b: 1.4,
                c: 0.65,
                d: 0.025,
                xk: 13.2,
            },
        ];
        let phys_gp = MaterialPhysicsTable::generate_for_test(mu_data.clone(), gp_models, 2, 3);
        let ref_gp = reference_calculate_dose_rate(&phys_gp, &world, &cf, &ibg, detector, &sources);
        assert!(ref_gp.is_finite() && ref_gp > 0.0, "expected finite positive ref_gp, got {ref_gp}");
        let got_gp_seq = calculate_dose_rate(
            &phys_gp,
            &world,
            &cf,
            &ibg,
            detector,
            &sources,
            &mut FastCollector::default(),
        );
        let got_gp_par = calculate_dose_rate_parallel(
            &phys_gp,
            &world,
            &cf,
            &ibg,
            detector,
            &sources,
            64,
            &mut FastCollector::default(),
        );

        let rel_seq = ((got_gp_seq as f64 - ref_gp) / ref_gp).abs();
        let rel_par = ((got_gp_par as f64 - ref_gp) / ref_gp).abs();
        assert!(
            rel_seq < 1e-5,
            "GP seq mismatch: got {got_gp_seq:e} ref {ref_gp:e} rel {rel_seq:e}"
        );
        assert!(
            rel_par < 1e-5,
            "GP par mismatch: got {got_gp_par:e} ref {ref_gp:e} rel {rel_par:e}"
        );

        // Case 2: No buildup (Constant(1.0) fast path)
        let phys_no = MaterialPhysicsTable::generate_for_test(
            mu_data,
            vec![BuildupModel::Constant(1.0); 6],
            2,
            3,
        );
        let ref_no = reference_calculate_dose_rate(&phys_no, &world, &cf, &ibg, detector, &sources);
        let got_no = calculate_dose_rate(
            &phys_no,
            &world,
            &cf,
            &ibg,
            detector,
            &sources,
            &mut FastCollector::default(),
        );
        let rel_no = ((got_no as f64 - ref_no) / ref_no).abs();
        assert!(
            rel_no < 1e-5,
            "No-buildup mismatch: got {got_no:e} ref {ref_no:e} rel {rel_no:e}"
        );
    }
}
