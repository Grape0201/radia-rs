//! Point-kernel dose-rate evaluation engine (serial & parallel, with or without statistics).
//!
//! Submodules separate responsibilities cleanly (see `radia-core/docs/spec/03_kernel_and_stats.md`):
//! - `buildup_select`: Multi-layer buildup material selection state machine and rule.
//! - `eval`: Batched SIMD optical-thickness computation and dose/stats evaluators.

mod buildup_select;
mod eval;

use glam::Vec3A;
use rayon::prelude::*;

use crate::csg::{CSG_CACHE_LEN, CsgEvaluator, EMPTY_CACHE_SENTINEL, MAX_SWEEP_EVENTS, World};
use crate::physics::MaterialPhysicsTable;
use crate::primitive::{BATCH_SIZE, RayBatch64, RayEventMasks};
use crate::source::PointSource;
use crate::stats::DetectorStats;

use eval::calculate_dose_rate_inner;

/// Reusable per-thread working buffers to eliminate heap allocations inside hot loops.
pub(crate) struct KernelScratch {
    pub(super) batch: RayBatch64,
    pub(super) t_mins: Vec<f32>,
    pub(super) t_maxs: Vec<f32>,
    pub(super) masks: RayEventMasks,
    pub(super) events: [u64; MAX_SWEEP_EVENTS],
    /// Per-material accumulated path lengths stored in `[mat_idx * BATCH_SIZE + ray_idx]` layout.
    pub(super) mat_len: Vec<f32>,
    /// Generation stamp per material to avoid zeroing untouched materials each batch.
    pub(super) mat_gen: Vec<u32>,
    /// Material indices touched during the current batch (invariant: no duplicates).
    pub(super) touched_mats: Vec<usize>,
    /// Monotonic batch generation counter (invariant: `cur_gen >= 1` after `begin_batch`).
    pub(super) cur_gen: u32,
    pub(super) csg_cache: [(u64, u16); CSG_CACHE_LEN],
}

impl KernelScratch {
    pub(crate) fn new(n_prims: usize, num_materials: usize) -> Self {
        Self {
            batch: RayBatch64::new(),
            t_mins: vec![f32::INFINITY; n_prims * BATCH_SIZE],
            t_maxs: vec![f32::NEG_INFINITY; n_prims * BATCH_SIZE],
            masks: RayEventMasks::new(),
            events: [0u64; MAX_SWEEP_EVENTS],
            mat_len: vec![0.0; num_materials * BATCH_SIZE],
            mat_gen: vec![0; num_materials],
            touched_mats: Vec::with_capacity(num_materials),
            cur_gen: 0,
            csg_cache: [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN],
        }
    }

    #[inline]
    pub(super) fn ensure_capacity(&mut self, n_prims: usize, num_materials: usize) {
        let range_len = n_prims * BATCH_SIZE;
        if self.t_mins.len() < range_len {
            self.t_mins.resize(range_len, f32::INFINITY);
            self.t_maxs.resize(range_len, f32::NEG_INFINITY);
        }
        let ml_len = num_materials * BATCH_SIZE;
        if self.mat_len.len() < ml_len {
            self.mat_len.resize(ml_len, 0.0);
        }
        if self.mat_gen.len() < num_materials {
            self.mat_gen.resize(num_materials, 0);
        }
    }

    /// Advances the batch generation counter so only materials touched in the new batch
    /// have their `BATCH_SIZE` lane slice zeroed on first touch.
    ///
    /// On `u32` wraparound (`cur_gen == 0`), all generation stamps are reset to `0` and
    /// `cur_gen` becomes `1`, preserving the invariant that `mat_gen[m] != cur_gen` for all `m`.
    #[inline(always)]
    pub(super) fn begin_batch(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.mat_gen.fill(0);
            self.cur_gen = 1;
        }
        self.touched_mats.clear();
    }

    #[cfg(test)]
    fn accumulate_mat_len(&mut self, m_idx: usize, ray_idx: usize, len: f32) {
        if self.mat_gen[m_idx] != self.cur_gen {
            self.mat_gen[m_idx] = self.cur_gen;
            let base = m_idx * BATCH_SIZE;
            self.mat_len[base..base + BATCH_SIZE].fill(0.0);
            self.touched_mats.push(m_idx);
        }
        self.mat_len[m_idx * BATCH_SIZE + ray_idx] += len;
    }
}

thread_local! {
    static KERNEL_SCRATCH: std::cell::RefCell<KernelScratch> =
        std::cell::RefCell::new(KernelScratch::new(0, 0));
}

#[inline]
fn with_kernel_scratch<R>(
    n_prims: usize,
    num_materials: usize,
    needs_cache: bool,
    f: impl FnOnce(&mut KernelScratch) -> R,
) -> R {
    KERNEL_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            guard.ensure_capacity(n_prims, num_materials);
            if needs_cache {
                guard.csg_cache = [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN];
            }
            f(&mut guard)
        } else {
            let mut local = KernelScratch::new(n_prims, num_materials);
            f(&mut local)
        }
    })
}

#[inline]
fn with_prefactors<R>(
    physics: &MaterialPhysicsTable,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    f: impl FnOnce(&[f32]) -> R,
) -> R {
    let n = conversion_factors.len();
    assert_eq!(
        n,
        intensity_by_group.len(),
        "conversion_factors and intensity_by_group must have equal length"
    );
    assert_eq!(
        n,
        physics.num_groups(),
        "conversion_factors length must match physics.num_groups()"
    );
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

/// Calculates total dose rate at `detector_position` (fast path without statistics).
pub fn calculate_dose_rate(
    physics: &MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
) -> f32 {
    let num_materials = physics.num_materials();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();

    with_prefactors(physics, conversion_factors, intensity_by_group, |prefactors| {
        with_kernel_scratch(n_prims, num_materials, needs_cache, |scratch| {
            calculate_dose_rate_inner::<false>(
                physics,
                world,
                &evaluator,
                prefactors,
                detector_position,
                sources,
                None,
                scratch,
            ) as f32
        })
    })
}

/// Calculates total dose rate in parallel across source chunks (fast path without statistics).
pub fn calculate_dose_rate_parallel(
    physics: &MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    chunk_size: usize,
) -> f32 {
    let num_materials = physics.num_materials();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();
    let chunk_size = chunk_size.max(1);

    with_prefactors(physics, conversion_factors, intensity_by_group, |prefactors| {
        let total_dose: f64 = sources
            .par_chunks(chunk_size)
            .map(|source_chunk| {
                with_kernel_scratch(n_prims, num_materials, needs_cache, |scratch| {
                    calculate_dose_rate_inner::<false>(
                        physics,
                        world,
                        &evaluator,
                        prefactors,
                        detector_position,
                        source_chunk,
                        None,
                        scratch,
                    )
                })
            })
            .sum();
        total_dose as f32
    })
}

/// Calculates total dose rate and aggregated `DetectorStats` at `detector_position`.
pub fn calculate_dose_rate_with_stats(
    physics: &MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
) -> (f32, DetectorStats) {
    let num_materials = physics.num_materials();
    let num_groups = conversion_factors.len();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();
    let mut stats = DetectorStats::new(num_materials, num_groups);

    let total_dose = with_prefactors(physics, conversion_factors, intensity_by_group, |prefactors| {
        with_kernel_scratch(n_prims, num_materials, needs_cache, |scratch| {
            calculate_dose_rate_inner::<true>(
                physics,
                world,
                &evaluator,
                prefactors,
                detector_position,
                sources,
                Some(&mut stats),
                scratch,
            ) as f32
        })
    });

    (total_dose, stats)
}

/// Calculates total dose rate and aggregated `DetectorStats` in parallel across source chunks.
pub fn calculate_dose_rate_with_stats_parallel(
    physics: &MaterialPhysicsTable,
    world: &World,
    conversion_factors: &[f32],
    intensity_by_group: &[f32],
    detector_position: Vec3A,
    sources: &[PointSource],
    chunk_size: usize,
) -> (f32, DetectorStats) {
    let num_materials = physics.num_materials();
    let num_groups = conversion_factors.len();
    let n_prims = world.primitives.len();
    let evaluator = CsgEvaluator::build(world, sources.len());
    let needs_cache = evaluator.needs_cache();
    let chunk_size = chunk_size.max(1);

    with_prefactors(physics, conversion_factors, intensity_by_group, |prefactors| {
        let (total_dose, merged_stats) = sources
            .par_chunks(chunk_size)
            .fold(
                || (0.0f64, DetectorStats::new(num_materials, num_groups)),
                |(mut dose_acc, mut stats), source_chunk| {
                    dose_acc +=
                        with_kernel_scratch(n_prims, num_materials, needs_cache, |scratch| {
                            calculate_dose_rate_inner::<true>(
                                physics,
                                world,
                                &evaluator,
                                prefactors,
                                detector_position,
                                source_chunk,
                                Some(&mut stats),
                                scratch,
                            )
                        });
                    (dose_acc, stats)
                },
            )
            .reduce(
                || (0.0f64, DetectorStats::new(num_materials, num_groups)),
                |(dose_a, mut stats_a), (dose_b, stats_b)| {
                    stats_a.merge_from(&stats_b);
                    (dose_a + dose_b, stats_a)
                },
            );

        (total_dose as f32, merged_stats)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buildup::BuildupModel;
    use crate::csg::{Cell, FlatCSG, Instruction, PrimitiveStorage};
    use crate::mass_attenuation::MaterialIndex;
    use crate::primitive::{Primitive, Ray};
    use crate::source::generate_sphere_source;
    use glam::Vec3;

    fn setup_dummy_physics() -> MaterialPhysicsTable {
        let mu_data = vec![0.0];
        let buildup_models = vec![BuildupModel::Constant(1.0)];
        MaterialPhysicsTable::generate_for_test(mu_data, buildup_models, 1, 1)
    }

    fn select_buildup_reference(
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
        if grouped_segments.len() >= 2 {
            let (prev_mat, prev_len) = grouped_segments[last_idx - 1];
            let last_ot = mus[last_mat * num_groups + ig] * last_len;
            let prev_ot = mus[prev_mat * num_groups + ig] * prev_len;
            if prev_ot > last_ot {
                return Some(prev_mat);
            }
        }
        Some(last_mat)
    }

    fn reference_calculate_with_stats(
        physics: &MaterialPhysicsTable,
        world: &World,
        conversion_factors: &[f32],
        intensity_by_group: &[f32],
        detector_position: Vec3A,
        sources: &[PointSource],
    ) -> (f64, DetectorStats) {
        let num_groups = conversion_factors.len();
        let n_prims = world.primitives.len();
        let mu_data = physics.get_mu_data();
        let mut total_dose = 0.0f64;
        let mut stats = DetectorStats::new(physics.num_materials(), num_groups);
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
                    .get_ranges_batched(std::slice::from_ref(&ray), &mut ranges);
                world.get_ray_segments_from_ranges(&ray, &ranges, &mut segments, &mut buf_ts);
            } else {
                segments.clear();
                segments.push((None, ray.vector.length()));
            }
            grouped.clear();
            let mut total_ots = vec![0.0f32; num_groups];
            for &(mat_id, len) in &segments {
                stats.segs[mat_id.map_or(0, |m| m + 1)].record(len);
                if let Some(m) = mat_id {
                    if let Some(last) = grouped.last_mut()
                        && last.0 == m
                    {
                        last.1 += len;
                    } else {
                        grouped.push((m, len));
                    }
                    let mus = &mu_data[m * num_groups..(m + 1) * num_groups];
                    for (ot_slot, &mu) in total_ots.iter_mut().zip(mus) {
                        *ot_slot += mu * len;
                    }
                }
            }
            let geo_src = src.intensity / (4.0 * std::f32::consts::PI * dist_sq);
            let mut source_dose = 0.0f32;
            for ig in 0..num_groups {
                let bmat = select_buildup_reference(&grouped, mu_data, num_groups, ig);
                stats.buildup_freq[bmat.map_or(0, |m| m + 1)] += 1;
                let ot = total_ots[ig];
                let att = (-ot).exp();
                let buildup = bmat
                    .map(|m| physics.get_buildup_model(m, ig).calculate(ot))
                    .unwrap_or(1.0);
                let ga = att * geo_src;
                let gt = ga * buildup;
                let g = &mut stats.groups[ig];
                g.count += 1;
                g.geo_att_sum += ga as f64;
                g.geo_att_min = g.geo_att_min.min(ga);
                g.geo_att_max = g.geo_att_max.max(ga);
                g.buildup_sum += buildup as f64;
                g.buildup_min = g.buildup_min.min(buildup);
                g.buildup_max = g.buildup_max.max(buildup);
                g.geo_tot_sum += gt as f64;
                g.geo_tot_min = g.geo_tot_min.min(gt);
                g.geo_tot_max = g.geo_tot_max.max(gt);
                source_dose += conversion_factors[ig] * intensity_by_group[ig] * att * buildup;
            }
            total_dose += (geo_src * source_dose) as f64;
        }
        (total_dose, stats)
    }

    fn assert_close(got: f64, expected: f64, label: &str) {
        let diff = (got - expected).abs();
        let tol = 1e-6f64.max(expected.abs() * 1e-5);
        assert!(
            diff <= tol,
            "{label}: got {got:e}, expected {expected:e}, diff {diff:e}, tol {tol:e}"
        );
    }

    fn assert_stats_match(got: &DetectorStats, expected: &DetectorStats, context: &str) {
        assert_eq!(got.buildup_freq, expected.buildup_freq, "{context}: buildup_freq");
        assert_eq!(got.segs.len(), expected.segs.len(), "{context}: segs len");
        for (i, (g, e)) in got.segs.iter().zip(&expected.segs).enumerate() {
            assert_eq!(g.segments, e.segments, "{context}: seg[{i}].segments");
            if e.segments > 0 {
                assert_close(g.phys_sum, e.phys_sum, &format!("{context}: seg[{i}].phys_sum"));
                assert_close(
                    g.phys_min as f64,
                    e.phys_min as f64,
                    &format!("{context}: seg[{i}].phys_min"),
                );
                assert_close(
                    g.phys_max as f64,
                    e.phys_max as f64,
                    &format!("{context}: seg[{i}].phys_max"),
                );
            }
        }
        assert_eq!(got.groups.len(), expected.groups.len(), "{context}: groups len");
        for (ig, (g, e)) in got.groups.iter().zip(&expected.groups).enumerate() {
            assert_eq!(g.count, e.count, "{context}: group[{ig}].count");
            if e.count > 0 {
                assert_close(g.geo_att_sum, e.geo_att_sum, &format!("{context}: g[{ig}].ga_sum"));
                assert_close(
                    g.geo_att_min as f64,
                    e.geo_att_min as f64,
                    &format!("{context}: g[{ig}].ga_min"),
                );
                assert_close(
                    g.geo_att_max as f64,
                    e.geo_att_max as f64,
                    &format!("{context}: g[{ig}].ga_max"),
                );
                assert_close(g.buildup_sum, e.buildup_sum, &format!("{context}: g[{ig}].b_sum"));
                assert_close(
                    g.buildup_min as f64,
                    e.buildup_min as f64,
                    &format!("{context}: g[{ig}].b_min"),
                );
                assert_close(
                    g.buildup_max as f64,
                    e.buildup_max as f64,
                    &format!("{context}: g[{ig}].b_max"),
                );
                assert_close(g.geo_tot_sum, e.geo_tot_sum, &format!("{context}: g[{ig}].gt_sum"));
                assert_close(
                    g.geo_tot_min as f64,
                    e.geo_tot_min as f64,
                    &format!("{context}: g[{ig}].gt_min"),
                );
                assert_close(
                    g.geo_tot_max as f64,
                    e.geo_tot_max as f64,
                    &format!("{context}: g[{ig}].gt_max"),
                );
            }
        }
    }

    #[test]
    fn test_scratch_generation_wraparound_resets_cleanly() {
        let mut scratch = KernelScratch::new(0, 3);
        scratch.cur_gen = u32::MAX - 1;

        // Batch 1 (cur_gen = u32::MAX)
        scratch.begin_batch();
        assert_eq!(scratch.cur_gen, u32::MAX);
        scratch.accumulate_mat_len(1, 3, 5.0);
        scratch.accumulate_mat_len(1, 3, 2.5);
        assert_eq!(scratch.touched_mats, vec![1]);
        assert_eq!(scratch.mat_len[BATCH_SIZE + 3], 7.5);

        // Batch 2 wraps u32::MAX -> 0 -> 1 and clears all mat_gen entries
        scratch.begin_batch();
        assert_eq!(scratch.cur_gen, 1);
        assert!(scratch.mat_gen.iter().all(|&g| g == 0));
        scratch.accumulate_mat_len(1, 3, 1.25);
        assert_eq!(scratch.touched_mats, vec![1]);
        assert_eq!(scratch.mat_len[BATCH_SIZE + 3], 1.25);
        assert_eq!(scratch.mat_len[BATCH_SIZE + 4], 0.0);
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

        let dose = calculate_dose_rate(
            &physics,
            &world,
            &conversion_factors,
            &intensity_by_group,
            detector,
            &[source],
        );

        let expected_geometric = 1.0 / (4.0 * std::f32::consts::PI * 100.0);
        let expected_dose = 100.0 * expected_geometric;
        assert!((dose - expected_dose).abs() < 1e-6);

        let (dose_stats, stats) = calculate_dose_rate_with_stats(
            &physics,
            &world,
            &conversion_factors,
            &intensity_by_group,
            detector,
            &[source],
        );
        assert!((dose_stats - expected_dose).abs() < 1e-6);
        assert_eq!(stats.segs[0].segments, 1);
        assert!((stats.segs[0].phys_sum - 10.0).abs() < 1e-5);
        assert_eq!(stats.buildup_freq[0], 1);
        assert_eq!(stats.groups[0].count, 1);
    }

    #[test]
    fn test_kernel_and_stats_parity_with_scalar_reference() {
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

        let detector = Vec3A::new(100.0, 5.0, -3.0);
        // Mix regular rays, an invalid ray (coincident with detector), and rays that hit/miss the RPP
        // to exercise partial batches (len % 4 != 0, len % 64 != 0), invalid lanes, and mixed bmat lanes.
        let mut sources = generate_sphere_source(Vec3A::ZERO, 9.0, 6, 8, 10, 1.0);
        sources.insert(
            2,
            PointSource {
                position: Vec3::from(detector),
                intensity: 5.0,
            },
        );
        sources.push(PointSource {
            position: Vec3::new(100.0, 40.0, 0.0),
            intensity: 1.0,
        });
        sources.push(PointSource {
            position: Vec3::new(0.0, 35.0, 0.0),
            intensity: 1.0,
        });
        assert_ne!(sources.len() % 4, 0);
        assert_ne!(sources.len() % BATCH_SIZE, 0);

        let cf = vec![1.0, 1.2, 0.8];
        let ibg = vec![0.5, 0.3, 0.2];

        // Case 1: With G-P buildup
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
        let (ref_gp, ref_stats_gp) =
            reference_calculate_with_stats(&phys_gp, &world, &cf, &ibg, detector, &sources);
        assert!(ref_gp.is_finite() && ref_gp > 0.0);

        let fast_seq = calculate_dose_rate(&phys_gp, &world, &cf, &ibg, detector, &sources);
        let fast_par =
            calculate_dose_rate_parallel(&phys_gp, &world, &cf, &ibg, detector, &sources, 64);
        let (stats_seq, got_stats_seq) =
            calculate_dose_rate_with_stats(&phys_gp, &world, &cf, &ibg, detector, &sources);
        let (stats_par, got_stats_par) = calculate_dose_rate_with_stats_parallel(
            &phys_gp, &world, &cf, &ibg, detector, &sources, 64,
        );

        assert_close(fast_seq as f64, ref_gp, "GP fast seq");
        assert_close(fast_par as f64, ref_gp, "GP fast par");
        assert_close(stats_seq as f64, ref_gp, "GP stats seq dose");
        assert_close(stats_par as f64, ref_gp, "GP stats par dose");
        assert_stats_match(&got_stats_seq, &ref_stats_gp, "GP seq stats");
        assert_stats_match(&got_stats_par, &ref_stats_gp, "GP par stats");

        // Case 2: No buildup (Constant(1.0) fast path)
        let phys_no = MaterialPhysicsTable::generate_for_test(
            mu_data,
            vec![BuildupModel::Constant(1.0); 6],
            2,
            3,
        );
        let (ref_no, ref_stats_no) =
            reference_calculate_with_stats(&phys_no, &world, &cf, &ibg, detector, &sources);
        let fast_no = calculate_dose_rate(&phys_no, &world, &cf, &ibg, detector, &sources);
        let (stats_no_seq, got_no_seq) =
            calculate_dose_rate_with_stats(&phys_no, &world, &cf, &ibg, detector, &sources);
        let (stats_no_par, got_no_par) = calculate_dose_rate_with_stats_parallel(
            &phys_no, &world, &cf, &ibg, detector, &sources, 64,
        );

        assert_close(fast_no as f64, ref_no, "No-buildup fast");
        assert_close(stats_no_seq as f64, ref_no, "No-buildup stats seq dose");
        assert_close(stats_no_par as f64, ref_no, "No-buildup stats par dose");
        assert_stats_match(&got_no_seq, &ref_stats_no, "No-buildup seq stats");
        assert_stats_match(&got_no_par, &ref_stats_no, "No-buildup par stats");

        // Case 3: Empty sources
        let (empty_seq, empty_stats_seq) =
            calculate_dose_rate_with_stats(&phys_gp, &world, &cf, &ibg, detector, &[]);
        let (empty_par, empty_stats_par) =
            calculate_dose_rate_with_stats_parallel(&phys_gp, &world, &cf, &ibg, detector, &[], 64);
        assert_eq!(empty_seq, 0.0);
        assert_eq!(empty_par, 0.0);
        assert!(empty_stats_seq.groups.iter().all(|g| g.count == 0));
        assert!(empty_stats_par.groups.iter().all(|g| g.count == 0));
    }
}
