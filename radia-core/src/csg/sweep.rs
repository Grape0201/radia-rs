//! Sweep-line ray segmentation and small sorting networks over primitive intersection intervals.

use crate::constants::{EPSILON, T_EPSILON};
use crate::csg::logic::{CSG_CACHE_LEN, CsgEvaluator, MAX_PRIMITIVES};
use crate::csg::World;
use crate::mass_attenuation::MaterialIndex;
#[cfg(test)]
use crate::primitive::Ray;
use crate::primitive::{BATCH_SIZE, RayEventMasks};

pub const SEGMENT_MIN: f32 = EPSILON;
pub const SEGMENT_MAX: f32 = 1.0 - EPSILON;

/// Maximum number of enter/exit sweep events per ray (`2 * MAX_PRIMITIVES`).
pub(crate) const MAX_SWEEP_EVENTS: usize = MAX_PRIMITIVES * 2;

/// Packs a positive finite ray parameter `t ∈ (SEGMENT_MIN, SEGMENT_MAX)` and primitive index
/// `p < MAX_PRIMITIVES` into a single `u64` such that unsigned integer ordering agrees with
/// `t`'s floating-point ordering (with `p` as tie-breaker).
#[inline(always)]
pub(crate) fn pack_event(t: f32, prim_id: usize) -> u64 {
    debug_assert!(t.is_finite() && t > 0.0 && prim_id < MAX_PRIMITIVES);
    ((t.to_bits() as u64) << 8) | (prim_id as u64)
}

#[inline(always)]
pub(crate) fn unpack_event_t(ev: u64) -> f32 {
    f32::from_bits((ev >> 8) as u32)
}

#[inline(always)]
pub(crate) fn unpack_event_prim(ev: u64) -> u64 {
    ev & 0xFF
}

/// Sorts the first `n_ev` packed sweep events in ascending `u64` order.
///
/// Uses branchless sorting networks for `n_ev <= 4`, insertion sort for `5..=32`,
/// and `sort_unstable` for larger counts.
#[inline(always)]
pub(crate) fn sort_events(events: &mut [u64], n_ev: usize) {
    debug_assert!(n_ev <= events.len());
    match n_ev {
        0 | 1 => {}
        2 => {
            let a = events[0];
            let b = events[1];
            events[0] = a.min(b);
            events[1] = a.max(b);
        }
        3 => {
            let (mut a, mut b, mut c) = (events[0], events[1], events[2]);
            let (lo, hi) = (a.min(b), a.max(b));
            a = lo;
            b = hi;
            let (lo, hi) = (b.min(c), b.max(c));
            b = lo;
            c = hi;
            let (lo, hi) = (a.min(b), a.max(b));
            a = lo;
            b = hi;
            events[0] = a;
            events[1] = b;
            events[2] = c;
        }
        4 => {
            let (mut a, mut b, mut c, mut d) = (events[0], events[1], events[2], events[3]);
            let (lo, hi) = (a.min(b), a.max(b));
            a = lo;
            b = hi;
            let (lo, hi) = (c.min(d), c.max(d));
            c = lo;
            d = hi;
            let (lo, hi) = (a.min(c), a.max(c));
            a = lo;
            c = hi;
            let (lo, hi) = (b.min(d), b.max(d));
            b = lo;
            d = hi;
            let (lo, hi) = (b.min(c), b.max(c));
            b = lo;
            c = hi;
            events[0] = a;
            events[1] = b;
            events[2] = c;
            events[3] = d;
        }
        5..=32 => {
            for i in 1..n_ev {
                let key = events[i];
                let mut j = i;
                while j > 0 && events[j - 1] > key {
                    events[j] = events[j - 1];
                    j -= 1;
                }
                events[j] = key;
            }
        }
        _ => {
            events[..n_ev].sort_unstable();
        }
    }
}

impl World {
    /// Sweep-line ray segmentation over SoA intersection ranges `[prim][ray]` driven by
    /// SIMD-computed per-ray bitmasks (`init`, `enter`, `exit`) and a stack-allocated event array.
    /// Calls `emit(material_id, segment_length)` in order from source (`t=0`) to detector (`t=1`).
    /// When `SCALE_BY_RAY_LEN` is false, `emit` receives dimensionless `dt` instead of `dt * ray_len`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn trace_ray_fast_soa<const SCALE_BY_RAY_LEN: bool>(
        &self,
        ray_idx: usize,
        ray_len: f32,
        t_mins: &[f32],
        t_maxs: &[f32],
        masks: &RayEventMasks,
        evaluator: &CsgEvaluator<'_>,
        events: &mut [u64; MAX_SWEEP_EVENTS],
        cache: &mut [(u64, u16); CSG_CACHE_LEN],
        mut emit: impl FnMut(Option<MaterialIndex>, f32),
    ) {
        if ray_len <= EPSILON {
            return;
        }
        let n_prims = self.primitives.len();
        if n_prims == 0 {
            emit(None, if SCALE_BY_RAY_LEN { ray_len } else { 1.0 });
            return;
        }

        let init_mask = masks.init[ray_idx];
        let mut em = masks.enter[ray_idx];
        let mut xm = masks.exit[ray_idx];

        let mut n_ev = 0usize;

        while em != 0 {
            let p = em.trailing_zeros() as usize;
            em &= em - 1;
            let rt0 = t_mins[p * BATCH_SIZE + ray_idx];
            events[n_ev] = pack_event(rt0, p);
            n_ev += 1;
        }
        while xm != 0 {
            let p = xm.trailing_zeros() as usize;
            xm &= xm - 1;
            let rt1 = t_maxs[p * BATCH_SIZE + ray_idx];
            events[n_ev] = pack_event(rt1, p);
            n_ev += 1;
        }

        sort_events(events, n_ev);

        let mut mask = init_mask;
        let mut prev_t = 0.0f32;
        let mut i = 0;

        while i < n_ev {
            let ev = events[i];
            let ev_t = unpack_event_t(ev);
            if ev_t - prev_t >= T_EPSILON {
                let dt = ev_t - prev_t;
                let length = if SCALE_BY_RAY_LEN { dt * ray_len } else { dt };
                let mat_id = evaluator.eval_mask(mask, cache);
                emit(mat_id, length);
                prev_t = ev_t;
            }
            mask ^= 1u64 << unpack_event_prim(ev);
            i += 1;

            while i < n_ev {
                let next_ev = events[i];
                let next_t = unpack_event_t(next_ev);
                if next_t - ev_t < T_EPSILON {
                    mask ^= 1u64 << unpack_event_prim(next_ev);
                    i += 1;
                } else {
                    break;
                }
            }
        }

        if 1.0 - prev_t >= T_EPSILON {
            let dt = 1.0 - prev_t;
            let length = if SCALE_BY_RAY_LEN { dt * ray_len } else { dt };
            let mat_id = evaluator.eval_mask(mask, cache);
            emit(mat_id, length);
        }
    }

    /// Reference midpoint-based ray segmentation used in tests to cross-check `trace_ray_fast_soa`.
    #[cfg(test)]
    pub(crate) fn get_ray_segments_from_ranges(
        &self,
        ray: &Ray,
        ranges: &[(f32, f32)],
        segments: &mut Vec<(Option<MaterialIndex>, f32)>,
        buf_ts: &mut Vec<f32>,
    ) {
        segments.clear();
        let ray_length = ray.vector.length();
        if ray_length <= EPSILON {
            return;
        }

        buf_ts.clear();
        buf_ts.push(0.0);
        buf_ts.push(1.0);
        for &(t0, t1) in ranges.iter() {
            if t0 > SEGMENT_MIN && t0 < SEGMENT_MAX {
                buf_ts.push(t0);
            }
            if t1 > SEGMENT_MIN && t1 < SEGMENT_MAX {
                buf_ts.push(t1);
            }
        }

        buf_ts.sort_unstable_by(|a, b| a.total_cmp(b));

        // Deduplicate
        if !buf_ts.is_empty() {
            let mut unique_count = 1;
            for i in 1..buf_ts.len() {
                if buf_ts[i] - buf_ts[unique_count - 1] >= T_EPSILON {
                    buf_ts[unique_count] = buf_ts[i];
                    unique_count += 1;
                }
            }
            buf_ts.truncate(unique_count);
        }

        for i in 0..buf_ts.len().saturating_sub(1) {
            let t0 = buf_ts[i];
            let t1 = buf_ts[i + 1];
            let length = (t1 - t0) * ray_length;
            let t_mid = (t0 + t1) * 0.5;

            // Build bitmask for this segment using SIMD
            let mut mask = 0u64;
            let tm = glam::Vec4::splat(t_mid);
            let mut j = 0;
            while j + 4 <= ranges.len() {
                let r0 = ranges[j];
                let r1 = ranges[j + 1];
                let r2 = ranges[j + 2];
                let r3 = ranges[j + 3];

                let mins = glam::Vec4::new(r0.0, r1.0, r2.0, r3.0);
                let maxs = glam::Vec4::new(r0.1, r1.1, r2.1, r3.1);

                let inside = tm.cmpge(mins) & tm.cmple(maxs);
                mask |= (inside.bitmask() as u64) << j;
                j += 4;
            }

            // Remainder
            for (k, &(rt0, rt1)) in ranges.iter().enumerate().skip(j) {
                if t_mid >= rt0 && t_mid <= rt1 {
                    mask |= 1 << k;
                }
            }

            let mut matid = None;
            for cell in &self.cells {
                if cell.csg.evaluate_bitmask(mask) {
                    matid = Some(cell.material_id);
                    break;
                }
            }
            segments.push((matid, length));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csg::Instruction::*;
    use crate::csg::{Cell, EMPTY_CACHE_SENTINEL, FlatCSG, PrimitiveStorage};
    use crate::primitive::{Primitive, RayBatch64};
    use crate::source::PointSource;
    use glam::{Vec3, Vec3A};

    #[test]
    fn test_pack_event_roundtrip_and_order_preservation() {
        let ts = [SEGMENT_MIN + 1e-7, 1e-4, 0.25, 0.5, 0.75, SEGMENT_MAX - 1e-7];
        for (i, &t1) in ts.iter().enumerate() {
            for p1 in [0usize, 7, 63] {
                let ev1 = pack_event(t1, p1);
                assert_eq!(unpack_event_t(ev1).to_bits(), t1.to_bits());
                assert_eq!(unpack_event_prim(ev1), p1 as u64);
                for &t2 in &ts[i + 1..] {
                    for p2 in [0usize, 63] {
                        assert!(pack_event(t1, p1) < pack_event(t2, p2));
                    }
                }
            }
        }
    }

    #[test]
    fn test_sort_events_networks_exhaustive() {
        // Exhaustively check all 4^4 = 256 tuples (covers all orderings and duplicates)
        for a in 0u64..4 {
            for b in 0u64..4 {
                let mut arr2 = [a, b];
                let mut exp2 = arr2;
                exp2.sort();
                sort_events(&mut arr2, 2);
                assert_eq!(arr2, exp2);

                for c in 0u64..4 {
                    let mut arr3 = [a, b, c];
                    let mut exp3 = arr3;
                    exp3.sort();
                    sort_events(&mut arr3, 3);
                    assert_eq!(arr3, exp3);

                    for d in 0u64..4 {
                        let mut arr4 = [a, b, c, d];
                        let mut exp4 = arr4;
                        exp4.sort();
                        sort_events(&mut arr4, 4);
                        assert_eq!(arr4, exp4);
                    }
                }
            }
        }

        // Insertion sort & sort_unstable branches
        for n in [0, 1, 5, 16, 32, 33, 64] {
            let mut arr: Vec<u64> = (0..n as u64).rev().map(|x| x * 7 % 19).collect();
            let mut expected = arr.clone();
            expected.sort();
            sort_events(&mut arr, n);
            assert_eq!(arr, expected);
        }
    }

    #[test]
    fn test_get_ray_segments_empty() {
        let world = World {
            primitives: PrimitiveStorage::new(),
            cells: vec![],
        };
        let ray = Ray {
            origin: Vec3A::ZERO,
            vector: Vec3A::ZERO,
        };
        let mut segments = Vec::new();
        let mut buf_ts = Vec::new();
        world.get_ray_segments_from_ranges(&ray, &[], &mut segments, &mut buf_ts);
        assert!(segments.is_empty());
        assert!(buf_ts.is_empty());
    }

    #[test]
    fn test_get_ray_segments_one_sphere() {
        let mut primitives = PrimitiveStorage::new();
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 1.0,
        });
        let world = World {
            primitives,
            cells: vec![Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(0)],
                },
                material_id: 0,
            }],
        };
        let ray = Ray {
            origin: Vec3A::ZERO,
            vector: Vec3A::from([3.0, 0.0, 0.0]),
        };
        let mut segments = Vec::new();
        let mut buf_ts = Vec::new();
        let mut ranges = vec![(f32::INFINITY, f32::NEG_INFINITY); world.primitives.len()];
        world
            .primitives
            .get_ranges_batched(std::slice::from_ref(&ray), &mut ranges);

        world.get_ray_segments_from_ranges(&ray, &ranges, &mut segments, &mut buf_ts);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].0, Some(0));
        assert!((segments[0].1 - 1.0).abs() < EPSILON);
        assert_eq!(segments[1].0, None);
        assert!((segments[1].1 - 2.0).abs() < EPSILON);
    }

    #[test]
    fn test_sweep_line_lut_and_compiled_match_reference() {
        let mut primitives = PrimitiveStorage::new();
        // 0: inner sphere, 1: outer sphere, 2: box, 3: hole box, 4: cylinder
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 4.0,
        });
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 25.0,
        });
        primitives.add(Primitive::RectangularParallelPiped {
            min: Vec3A::new(6.0, -5.0, -5.0),
            max: Vec3A::new(10.0, 5.0, 5.0),
        });
        primitives.add(Primitive::RectangularParallelPiped {
            min: Vec3A::new(6.0, -1.5, -1.5),
            max: Vec3A::new(10.0, 1.5, 1.5),
        });
        primitives.add(Primitive::FiniteCylinder {
            center: Vec3A::new(-2.0, 0.0, 0.0),
            direction: Vec3A::new(0.0, 0.0, 1.0),
            radius2: 9.0,
            half_height: 6.0,
        });

        let world = World {
            primitives,
            cells: vec![
                Cell {
                    csg: FlatCSG {
                        instructions: vec![PushPrimitive(0)],
                    },
                    material_id: 0,
                },
                Cell {
                    csg: FlatCSG {
                        instructions: vec![PushPrimitive(1), PushPrimitive(0), Difference],
                    },
                    material_id: 1,
                },
                Cell {
                    csg: FlatCSG {
                        instructions: vec![PushPrimitive(2), PushPrimitive(3), Difference],
                    },
                    material_id: 2,
                },
                Cell {
                    csg: FlatCSG {
                        instructions: vec![PushPrimitive(3), PushPrimitive(4), Union],
                    },
                    material_id: 3,
                },
            ],
        };
        world.validate().unwrap();

        let lut_eval = CsgEvaluator::build(&world, 1024);
        assert!(matches!(lut_eval, CsgEvaluator::LutInline { .. }));
        let compiled_eval = CsgEvaluator::build_compiled(&world);
        assert!(matches!(compiled_eval, CsgEvaluator::Compiled { .. }));

        // Deterministic PRNG (xorshift64)
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / ((1u64 << 24) as f32)) * 30.0 - 15.0
        };

        let n_prims = world.primitives.len();
        let mut ref_ranges = vec![(f32::INFINITY, f32::NEG_INFINITY); n_prims];
        let mut ref_segs = Vec::new();
        let mut buf_ts = Vec::new();
        let mut t_mins = vec![f32::INFINITY; n_prims * BATCH_SIZE];
        let mut t_maxs = vec![f32::NEG_INFINITY; n_prims * BATCH_SIZE];
        let mut cache = [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN];
        let mut events = [0u64; MAX_SWEEP_EVENTS];
        let mut batch = RayBatch64::new();

        for _ in 0..5000 {
            let orig = Vec3A::new(next_f32(), next_f32(), next_f32());
            let det = Vec3A::new(next_f32(), next_f32(), next_f32());
            let ray = Ray {
                origin: orig,
                vector: det - orig,
            };
            if ray.vector.length_squared() < 1e-6 {
                continue;
            }

            world
                .primitives
                .get_ranges_batched(std::slice::from_ref(&ray), &mut ref_ranges);
            world.get_ray_segments_from_ranges(&ray, &ref_ranges, &mut ref_segs, &mut buf_ts);

            batch.fill_from_sources(
                &[PointSource {
                    position: Vec3::from(orig),
                    intensity: 1.0,
                }],
                det,
                world.primitives.has_rpps(),
            );
            let mut masks = RayEventMasks::new();
            world
                .primitives
                .get_ranges_and_masks_soa(&batch, &mut t_mins, &mut t_maxs, &mut masks);

            for ev in [&lut_eval, &compiled_eval] {
                let mut got_segs = Vec::new();
                world.trace_ray_fast_soa::<true>(
                    0,
                    batch.ray_len[0],
                    &t_mins,
                    &t_maxs,
                    &masks,
                    ev,
                    &mut events,
                    &mut cache,
                    |m, l| got_segs.push((m, l)),
                );

                // Compare total physical length per material (tolerant to tiny boundary differences)
                let mut ref_by_mat = [0.0f32; 5];
                let mut got_by_mat = [0.0f32; 5];
                for &(m, l) in &ref_segs {
                    ref_by_mat[m.unwrap_or(4)] += l;
                }
                for &(m, l) in &got_segs {
                    got_by_mat[m.unwrap_or(4)] += l;
                }
                for k in 0..5 {
                    assert!(
                        (ref_by_mat[k] - got_by_mat[k]).abs() < 1e-2,
                        "mat {k} mismatch: got {} ref {} for orig={orig:?} det={det:?}",
                        got_by_mat[k],
                        ref_by_mat[k]
                    );
                }
            }
        }
    }
}
