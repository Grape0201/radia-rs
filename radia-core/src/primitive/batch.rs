//! Structure-of-Arrays (SoA) ray batching, bundle AABB helpers, and per-ray event bitmasks.

use crate::constants::{EPSILON, EPSILON2};
use crate::primitive::Ray;
use crate::simd_math::{F32x4, Mask4};
use crate::source::PointSource;
use glam::Vec3A;

pub const BATCH_SIZE: usize = 64;

/// Per-ray primitive event bitmasks produced directly during SIMD primitive intersection.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub(crate) struct RayEventMasks {
    /// Bit `p` is set iff primitive `p` is active and covers `t = SEGMENT_MIN` (`t0 <= SEGMENT_MIN`).
    pub init: [u64; BATCH_SIZE],
    /// Bit `p` is set iff primitive `p` is active and enters inside the ray (`SEGMENT_MIN < t0 < SEGMENT_MAX`).
    pub enter: [u64; BATCH_SIZE],
    /// Bit `p` is set iff primitive `p` is active and exits inside the ray (`SEGMENT_MIN < t1 < SEGMENT_MAX`).
    pub exit: [u64; BATCH_SIZE],
}

impl Default for RayEventMasks {
    fn default() -> Self {
        Self::new()
    }
}

impl RayEventMasks {
    pub fn new() -> Self {
        Self {
            init: [0; BATCH_SIZE],
            enter: [0; BATCH_SIZE],
            exit: [0; BATCH_SIZE],
        }
    }

    #[inline(always)]
    pub fn clear(&mut self, len: usize) {
        self.init[..len].fill(0);
        self.enter[..len].fill(0);
        self.exit[..len].fill(0);
    }
}

/// Classifies 4 SIMD lanes of intersection intervals `[t0, t1]` for primitive bit `prim_bit`
/// into `(init, enter, exit)` masks.
///
/// Invariants for every lane `k ∈ 0..4`:
/// - `init` and `enter` are mutually exclusive (`(init & enter) == 0`).
/// - `exit` implies `init || enter` (`exit ⊆ init ∪ enter`).
/// - `enter` implies `SEGMENT_MIN < t0 < SEGMENT_MAX` (strictly positive finite `f32`).
/// - `exit` implies `SEGMENT_MIN < t1 < SEGMENT_MAX` (strictly positive finite `f32`).
/// - `enter && exit` implies `t1 - t0 >= T_EPSILON > 0`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn record_event_masks_4(
    masks: &mut RayEventMasks,
    i: usize,
    prim_bit: u64,
    hit: Mask4,
    t0: F32x4,
    t1: F32x4,
    t_eps: F32x4,
    seg_min: F32x4,
    seg_max: F32x4,
) {
    let active = hit
        .and(t1.sub(t0).cmp_ge(t_eps))
        .and(t1.cmp_gt(seg_min))
        .and(t0.cmp_lt(seg_max));
    let am = active.bitmask();
    if am == 0 {
        return;
    }
    let im = active.and(t0.cmp_le(seg_min)).bitmask();
    let em = am & !im;
    let xm = active.and(t1.cmp_lt(seg_max)).bitmask();

    if im == 0xF {
        masks.init[i] |= prim_bit;
        masks.init[i + 1] |= prim_bit;
        masks.init[i + 2] |= prim_bit;
        masks.init[i + 3] |= prim_bit;
    } else if im != 0 {
        if (im & 1) != 0 {
            masks.init[i] |= prim_bit;
        }
        if (im & 2) != 0 {
            masks.init[i + 1] |= prim_bit;
        }
        if (im & 4) != 0 {
            masks.init[i + 2] |= prim_bit;
        }
        if (im & 8) != 0 {
            masks.init[i + 3] |= prim_bit;
        }
    }
    if em == 0xF {
        masks.enter[i] |= prim_bit;
        masks.enter[i + 1] |= prim_bit;
        masks.enter[i + 2] |= prim_bit;
        masks.enter[i + 3] |= prim_bit;
    } else if em != 0 {
        if (em & 1) != 0 {
            masks.enter[i] |= prim_bit;
        }
        if (em & 2) != 0 {
            masks.enter[i + 1] |= prim_bit;
        }
        if (em & 4) != 0 {
            masks.enter[i + 2] |= prim_bit;
        }
        if (em & 8) != 0 {
            masks.enter[i + 3] |= prim_bit;
        }
    }
    if xm == 0xF {
        masks.exit[i] |= prim_bit;
        masks.exit[i + 1] |= prim_bit;
        masks.exit[i + 2] |= prim_bit;
        masks.exit[i + 3] |= prim_bit;
    } else if xm != 0 {
        if (xm & 1) != 0 {
            masks.exit[i] |= prim_bit;
        }
        if (xm & 2) != 0 {
            masks.exit[i + 1] |= prim_bit;
        }
        if (xm & 4) != 0 {
            masks.exit[i + 2] |= prim_bit;
        }
        if (xm & 8) != 0 {
            masks.exit[i + 3] |= prim_bit;
        }
    }
}

/// Conservative separating-axis test between a ray-bundle AABB `[bmin, bmax]`
/// and a primitive AABB `[pmin, pmax]` with `EPSILON` margin.
#[inline(always)]
pub(super) fn aabb_disjoint(bmin: Vec3A, bmax: Vec3A, pmin: Vec3A, pmax: Vec3A) -> bool {
    bmax.x < pmin.x - EPSILON
        || bmin.x > pmax.x + EPSILON
        || bmax.y < pmin.y - EPSILON
        || bmin.y > pmax.y + EPSILON
        || bmax.z < pmin.z - EPSILON
        || bmin.z > pmax.z + EPSILON
}

/// Structure-of-Arrays (SoA) batch of up to `BATCH_SIZE` rays for 4-wide SIMD intersection.
#[repr(C, align(64))]
#[derive(Clone, Debug)]
pub struct RayBatch64 {
    pub ox: [f32; BATCH_SIZE],
    pub oy: [f32; BATCH_SIZE],
    pub oz: [f32; BATCH_SIZE],
    pub vx: [f32; BATCH_SIZE],
    pub vy: [f32; BATCH_SIZE],
    pub vz: [f32; BATCH_SIZE],
    pub inv_vx: [f32; BATCH_SIZE],
    pub inv_vy: [f32; BATCH_SIZE],
    pub inv_vz: [f32; BATCH_SIZE],
    pub len_sq: [f32; BATCH_SIZE],
    pub inv_len_sq: [f32; BATCH_SIZE],
    pub ray_len: [f32; BATCH_SIZE],
    pub inv_4pi_dist2: [f32; BATCH_SIZE],
    pub intensities: [f32; BATCH_SIZE],
    pub len: usize,
    pub all_valid: bool,
    pub bundle_min: Vec3A,
    pub bundle_max: Vec3A,
    pub valid: [bool; BATCH_SIZE],
}

impl Default for RayBatch64 {
    fn default() -> Self {
        Self::new()
    }
}

impl RayBatch64 {
    pub fn new() -> Self {
        Self {
            ox: [0.0; BATCH_SIZE],
            oy: [0.0; BATCH_SIZE],
            oz: [0.0; BATCH_SIZE],
            vx: [1.0; BATCH_SIZE],
            vy: [1.0; BATCH_SIZE],
            vz: [1.0; BATCH_SIZE],
            inv_vx: [1.0; BATCH_SIZE],
            inv_vy: [1.0; BATCH_SIZE],
            inv_vz: [1.0; BATCH_SIZE],
            len_sq: [3.0; BATCH_SIZE],
            inv_len_sq: [1.0 / 3.0; BATCH_SIZE],
            ray_len: [3.0f32.sqrt(); BATCH_SIZE],
            inv_4pi_dist2: [0.0; BATCH_SIZE],
            intensities: [0.0; BATCH_SIZE],
            len: 0,
            all_valid: true,
            bundle_min: Vec3A::ZERO,
            bundle_max: Vec3A::ZERO,
            valid: [false; BATCH_SIZE],
        }
    }

    #[inline]
    pub fn fill_from_sources(
        &mut self,
        sources: &[PointSource],
        detector: Vec3A,
        compute_inv_dir: bool,
    ) {
        const {
            assert!(std::mem::size_of::<PointSource>() == 16);
            assert!(std::mem::offset_of!(PointSource, position) == 0);
            assert!(std::mem::offset_of!(PointSource, intensity) == 12);
        }

        let n = sources.len();
        debug_assert!(n <= BATCH_SIZE);
        self.len = n;

        let dx = detector.x;
        let dy = detector.y;
        let dz = detector.z;
        let inv_4pi_s = 1.0 / (4.0 * std::f32::consts::PI);

        let dx4 = F32x4::splat(dx);
        let dy4 = F32x4::splat(dy);
        let dz4 = F32x4::splat(dz);
        let inv_4pi4 = F32x4::splat(inv_4pi_s);
        let eps2_4 = F32x4::splat(EPSILON2);
        let one4 = F32x4::splat(1.0);
        let zero4 = F32x4::splat(0.0);

        let mut min_x = dx4;
        let mut min_y = dy4;
        let mut min_z = dz4;
        let mut max_x = dx4;
        let mut max_y = dy4;
        let mut max_z = dz4;
        let mut all_valid = true;

        let full_quads = n & !3;
        let src_ptr = sources.as_ptr() as *const f32;
        for i in (0..full_quads).step_by(4) {
            let (ox, oy, oz, inten) = unsafe { F32x4::load_deinterleave_4(src_ptr.add(i * 4)) };
            min_x = min_x.min(ox);
            min_y = min_y.min(oy);
            min_z = min_z.min(oz);
            max_x = max_x.max(ox);
            max_y = max_y.max(oy);
            max_z = max_z.max(oz);

            let vx = dx4.sub(ox);
            let vy = dy4.sub(oy);
            let vz = dz4.sub(oz);
            let l2 = vz.mul_add(vz, vy.mul_add(vy, vx.mul(vx)));

            ox.store(&mut self.ox[i..]);
            oy.store(&mut self.oy[i..]);
            oz.store(&mut self.oz[i..]);
            vx.store(&mut self.vx[i..]);
            vy.store(&mut self.vy[i..]);
            vz.store(&mut self.vz[i..]);
            if compute_inv_dir {
                one4.div(vx).store(&mut self.inv_vx[i..]);
                one4.div(vy).store(&mut self.inv_vy[i..]);
                one4.div(vz).store(&mut self.inv_vz[i..]);
            }
            l2.store(&mut self.len_sq[i..]);
            inten.store(&mut self.intensities[i..]);

            let vm = l2.cmp_ge(eps2_4);
            if vm.all() {
                let inv_l2 = one4.div(l2);
                inv_l2.store(&mut self.inv_len_sq[i..]);
                l2.sqrt().store(&mut self.ray_len[i..]);
                inten
                    .mul(inv_4pi4)
                    .mul(inv_l2)
                    .store(&mut self.inv_4pi_dist2[i..]);
                self.valid[i] = true;
                self.valid[i + 1] = true;
                self.valid[i + 2] = true;
                self.valid[i + 3] = true;
            } else {
                all_valid = false;
                let safe_l2 = F32x4::select(vm, l2, one4);
                let inv_l2 = F32x4::select(vm, one4.div(safe_l2), zero4);
                let rlen = F32x4::select(vm, safe_l2.sqrt(), zero4);
                inv_l2.store(&mut self.inv_len_sq[i..]);
                rlen.store(&mut self.ray_len[i..]);
                inten
                    .mul(inv_4pi4)
                    .mul(inv_l2)
                    .store(&mut self.inv_4pi_dist2[i..]);
                let bits = vm.bitmask();
                self.valid[i] = (bits & 1) != 0;
                self.valid[i + 1] = (bits & 2) != 0;
                self.valid[i + 2] = (bits & 4) != 0;
                self.valid[i + 3] = (bits & 8) != 0;
            }
        }

        let mut bmin_x = min_x.horizontal_min();
        let mut bmin_y = min_y.horizontal_min();
        let mut bmin_z = min_z.horizontal_min();
        let mut bmax_x = max_x.horizontal_max();
        let mut bmax_y = max_y.horizontal_max();
        let mut bmax_z = max_z.horizontal_max();

        for (offset, src) in sources[full_quads..n].iter().enumerate() {
            let i = full_quads + offset;
            let ox = src.position.x;
            let oy = src.position.y;
            let oz = src.position.z;
            bmin_x = bmin_x.min(ox);
            bmin_y = bmin_y.min(oy);
            bmin_z = bmin_z.min(oz);
            bmax_x = bmax_x.max(ox);
            bmax_y = bmax_y.max(oy);
            bmax_z = bmax_z.max(oz);

            let vx = dx - ox;
            let vy = dy - oy;
            let vz = dz - oz;
            let l2 = vx * vx + vy * vy + vz * vz;

            self.ox[i] = ox;
            self.oy[i] = oy;
            self.oz[i] = oz;
            self.vx[i] = vx;
            self.vy[i] = vy;
            self.vz[i] = vz;
            if compute_inv_dir {
                self.inv_vx[i] = 1.0 / vx;
                self.inv_vy[i] = 1.0 / vy;
                self.inv_vz[i] = 1.0 / vz;
            }
            self.len_sq[i] = l2;
            self.intensities[i] = src.intensity;

            if l2 >= EPSILON2 {
                let inv_l2 = 1.0 / l2;
                self.inv_len_sq[i] = inv_l2;
                self.ray_len[i] = l2.sqrt();
                self.inv_4pi_dist2[i] = src.intensity * inv_4pi_s * inv_l2;
                self.valid[i] = true;
            } else {
                all_valid = false;
                self.inv_len_sq[i] = 0.0;
                self.ray_len[i] = 0.0;
                self.inv_4pi_dist2[i] = 0.0;
                self.valid[i] = false;
            }
        }

        self.all_valid = all_valid;
        self.bundle_min = Vec3A::new(bmin_x, bmin_y, bmin_z);
        self.bundle_max = Vec3A::new(bmax_x, bmax_y, bmax_z);

        // Pad tail to multiple of 8 so both 4-wide and 8-wide SIMD loops have no scalar tail.
        let padded = (n + 7) & !7;
        for i in n..padded {
            self.ox[i] = 0.0;
            self.oy[i] = 0.0;
            self.oz[i] = 0.0;
            self.vx[i] = 1.0;
            self.vy[i] = 1.0;
            self.vz[i] = 1.0;
            if compute_inv_dir {
                self.inv_vx[i] = 1.0;
                self.inv_vy[i] = 1.0;
                self.inv_vz[i] = 1.0;
            }
            self.len_sq[i] = 3.0;
            self.inv_len_sq[i] = 1.0 / 3.0;
            self.ray_len[i] = 3.0f32.sqrt();
            self.inv_4pi_dist2[i] = 0.0;
            self.intensities[i] = 0.0;
            self.valid[i] = false;
        }
    }

    #[inline(always)]
    pub fn padded_len(&self) -> usize {
        (self.len + 3) & !3
    }

    #[inline(always)]
    pub fn padded_len_8(&self) -> usize {
        (self.len + 7) & !7
    }

    #[inline(always)]
    pub fn ray_at(&self, i: usize) -> Ray {
        Ray {
            origin: Vec3A::new(self.ox[i], self.oy[i], self.oz[i]),
            vector: Vec3A::new(self.vx[i], self.vy[i], self.vz[i]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::T_EPSILON;
    use crate::csg::{SEGMENT_MAX, SEGMENT_MIN};

    #[test]
    fn test_record_event_masks_classification_and_invariants() {
        type EventCase = (bool, f32, f32, (bool, bool, bool));
        let cases: &[EventCase] = &[
            // (hit, t0, t1) -> expected (init, enter, exit)
            (false, 0.2, 0.8, (false, false, false)), // miss
            (true, 0.5, 0.5 + 0.5 * T_EPSILON, (false, false, false)), // too thin
            (true, -0.5, SEGMENT_MIN, (false, false, false)), // ends at/before SEGMENT_MIN
            (true, SEGMENT_MAX, 1.5, (false, false, false)), // starts at/after SEGMENT_MAX
            (true, -1.0, 2.0, (true, false, false)),  // spans entire ray
            (true, f32::NEG_INFINITY, f32::INFINITY, (true, false, false)), // infinite span
            (true, SEGMENT_MIN, 0.6, (true, false, true)), // starts at SEGMENT_MIN, exits inside
            (true, 0.2, 1.2, (false, true, false)),   // enters inside, covers detector
            (true, 0.2, 0.8, (false, true, true)),    // enters and exits inside
            (true, f32::NAN, 0.5, (false, false, false)), // NaN t0
            (true, 0.2, f32::NAN, (false, false, false)), // NaN t1
        ];

        let t_eps = F32x4::splat(T_EPSILON);
        let seg_min = F32x4::splat(SEGMENT_MIN);
        let seg_max = F32x4::splat(SEGMENT_MAX);

        for chunk in cases.chunks(4) {
            let mut masks = RayEventMasks::new();
            let mut t0s = [0.0f32; 4];
            let mut t1s = [0.0f32; 4];
            let mut h = [0.0f32; 4];
            for (k, &(hit, t0, t1, _)) in chunk.iter().enumerate() {
                t0s[k] = t0;
                t1s[k] = t1;
                h[k] = if hit { 1.0 } else { 0.0 };
            }
            let hit_mask = F32x4::from_array(h).cmp_gt(F32x4::splat(0.5));
            let prim_bit = 1u64 << 7;
            record_event_masks_4(
                &mut masks,
                0,
                prim_bit,
                hit_mask,
                F32x4::from_array(t0s),
                F32x4::from_array(t1s),
                t_eps,
                seg_min,
                seg_max,
            );

            for (k, &(_, t0, t1, (exp_init, exp_enter, exp_exit))) in chunk.iter().enumerate() {
                let got_init = (masks.init[k] & prim_bit) != 0;
                let got_enter = (masks.enter[k] & prim_bit) != 0;
                let got_exit = (masks.exit[k] & prim_bit) != 0;
                assert_eq!(
                    (got_init, got_enter, got_exit),
                    (exp_init, exp_enter, exp_exit),
                    "case ({t0}, {t1})"
                );
                // Core invariants (T-SEG-01)
                assert!(!(got_init && got_enter), "init and enter must be disjoint");
                assert!(!got_exit || (got_init || got_enter), "exit implies active");
                if got_enter {
                    assert!(t0.is_finite() && t0 > SEGMENT_MIN && t0 < SEGMENT_MAX);
                }
                if got_exit {
                    assert!(t1.is_finite() && t1 > SEGMENT_MIN && t1 < SEGMENT_MAX);
                }
                if got_enter && got_exit {
                    assert!(t1 - t0 >= T_EPSILON);
                }
            }
        }
    }
}
