//! Batched sphere intersection (SIMD SoA with concentric-sphere caching and bundle culling).

use crate::constants::{EPSILON, T_EPSILON};
use crate::csg::{SEGMENT_MAX, SEGMENT_MIN};
use crate::primitive::batch::{
    BATCH_SIZE, RayBatch64, RayEventMasks, aabb_disjoint, record_event_masks_4,
};
use crate::primitive::Ray;
use crate::simd_math::F32x4;
use glam::Vec3A;

#[derive(Debug, Clone, Default)]
pub struct SphereData {
    pub centers: Vec<Vec3A>,
    pub radius2s: Vec<f32>,
    aabb_mins: Vec<Vec3A>,
    aabb_maxs: Vec<Vec3A>,
}

impl SphereData {
    pub fn push(&mut self, center: Vec3A, radius2: f32) {
        let r = radius2.max(0.0).sqrt();
        let ext = Vec3A::splat(r);
        self.centers.push(center);
        self.radius2s.push(radius2);
        self.aabb_mins.push(center - ext);
        self.aabb_maxs.push(center + ext);
    }

    /// 4-wide SIMD batched sphere intersection writing contiguously in SoA `[prim][ray]` layout.
    pub fn get_ranges_batched_soa(
        &self,
        batch: &RayBatch64,
        global_indices: &[usize],
        t_mins: &mut [f32],
        t_maxs: &mut [f32],
    ) {
        self.get_ranges_batched_soa_inner(batch, global_indices, t_mins, t_maxs, None);
    }

    pub(crate) fn get_ranges_and_masks_soa(
        &self,
        batch: &RayBatch64,
        global_indices: &[usize],
        t_mins: &mut [f32],
        t_maxs: &mut [f32],
        masks: &mut RayEventMasks,
    ) {
        self.get_ranges_batched_soa_inner(batch, global_indices, t_mins, t_maxs, Some(masks));
    }

    fn get_ranges_batched_soa_inner(
        &self,
        batch: &RayBatch64,
        global_indices: &[usize],
        t_mins: &mut [f32],
        t_maxs: &mut [f32],
        mut masks: Option<&mut RayEventMasks>,
    ) {
        let n_spheres = global_indices.len();
        if n_spheres == 0 {
            return;
        }
        let padded = batch.padded_len();
        let zero = F32x4::splat(0.0);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);
        let t_eps = F32x4::splat(T_EPSILON);
        let seg_min = F32x4::splat(SEGMENT_MIN);
        let seg_max = F32x4::splat(SEGMENT_MAX);

        let mut cached_center: Option<Vec3A> = None;
        let mut b_cache = [0.0f32; BATCH_SIZE];
        let mut oc2_cache = [0.0f32; BATCH_SIZE];

        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let center = self.centers[local_idx];
            let radius2 = self.radius2s[local_idx];

            if let Some(m) = masks.as_deref_mut() {
                if aabb_disjoint(
                    batch.bundle_min,
                    batch.bundle_max,
                    self.aabb_mins[local_idx],
                    self.aabb_maxs[local_idx],
                ) {
                    continue;
                }
                // Full-containment check: farthest corner of bundle AABB strictly inside sphere.
                let dx_max = (batch.bundle_min.x - center.x)
                    .abs()
                    .max((batch.bundle_max.x - center.x).abs());
                let dy_max = (batch.bundle_min.y - center.y)
                    .abs()
                    .max((batch.bundle_max.y - center.y).abs());
                let dz_max = (batch.bundle_min.z - center.z)
                    .abs()
                    .max((batch.bundle_max.z - center.z).abs());
                let far_d2 = dx_max * dx_max + dy_max * dy_max + dz_max * dz_max;
                if far_d2 < radius2 * (1.0 - 1e-4) - EPSILON {
                    let bit = 1u64 << global_idx;
                    for slot in &mut m.init[..batch.len] {
                        *slot |= bit;
                    }
                    continue;
                }
            }

            let base = global_idx * BATCH_SIZE;
            let tmin_out: &mut [f32; BATCH_SIZE] =
                (&mut t_mins[base..base + BATCH_SIZE]).try_into().unwrap();
            let tmax_out: &mut [f32; BATCH_SIZE] =
                (&mut t_maxs[base..base + BATCH_SIZE]).try_into().unwrap();
            let r2 = F32x4::splat(radius2);
            let prim_bit = 1u64 << global_idx;

            if cached_center == Some(center) {
                for i in (0..padded).step_by(4) {
                    let a = F32x4::load(&batch.len_sq[i..]);
                    let inv_a = F32x4::load(&batch.inv_len_sq[i..]);
                    let b = F32x4::load(&b_cache[i..]);
                    let c = F32x4::load(&oc2_cache[i..]).sub(r2);
                    let disc = b.mul_add(b, a.mul(c).neg());

                    let hit = disc.cmp_gt(zero);
                    let sqrt_d = disc.max(zero).sqrt();
                    let neg_b = b.neg();
                    let t0 = neg_b.sub(sqrt_d).mul(inv_a);
                    let t1 = neg_b.add(sqrt_d).mul(inv_a);

                    if let Some(m) = masks.as_deref_mut() {
                        record_event_masks_4(m, i, prim_bit, hit, t0, t1, t_eps, seg_min, seg_max);
                        t0.store(&mut tmin_out[i..]);
                        t1.store(&mut tmax_out[i..]);
                    } else {
                        F32x4::select(hit, t0, pos_inf).store(&mut tmin_out[i..]);
                        F32x4::select(hit, t1, neg_inf).store(&mut tmax_out[i..]);
                    }
                }
            } else {
                let save_cache =
                    local_idx + 1 < n_spheres && self.centers[local_idx + 1] == center;
                let cx = F32x4::splat(center.x);
                let cy = F32x4::splat(center.y);
                let cz = F32x4::splat(center.z);

                for i in (0..padded).step_by(4) {
                    let ocx = F32x4::load(&batch.ox[i..]).sub(cx);
                    let ocy = F32x4::load(&batch.oy[i..]).sub(cy);
                    let ocz = F32x4::load(&batch.oz[i..]).sub(cz);

                    let vx = F32x4::load(&batch.vx[i..]);
                    let vy = F32x4::load(&batch.vy[i..]);
                    let vz = F32x4::load(&batch.vz[i..]);

                    let a = F32x4::load(&batch.len_sq[i..]);
                    let inv_a = F32x4::load(&batch.inv_len_sq[i..]);

                    let b = ocz.mul_add(vz, ocy.mul_add(vy, ocx.mul(vx)));
                    let oc2 = ocz.mul_add(ocz, ocy.mul_add(ocy, ocx.mul(ocx)));
                    if save_cache {
                        b.store(&mut b_cache[i..]);
                        oc2.store(&mut oc2_cache[i..]);
                    }
                    let c = oc2.sub(r2);
                    let disc = b.mul_add(b, a.mul(c).neg());

                    let hit = disc.cmp_gt(zero);
                    let sqrt_d = disc.max(zero).sqrt();
                    let neg_b = b.neg();
                    let t0 = neg_b.sub(sqrt_d).mul(inv_a);
                    let t1 = neg_b.add(sqrt_d).mul(inv_a);

                    if let Some(m) = masks.as_deref_mut() {
                        record_event_masks_4(m, i, prim_bit, hit, t0, t1, t_eps, seg_min, seg_max);
                        t0.store(&mut tmin_out[i..]);
                        t1.store(&mut tmax_out[i..]);
                    } else {
                        F32x4::select(hit, t0, pos_inf).store(&mut tmin_out[i..]);
                        F32x4::select(hit, t1, neg_inf).store(&mut tmax_out[i..]);
                    }
                }
                if save_cache {
                    cached_center = Some(center);
                }
            }
        }
    }

    /// Scalar reference batched sphere intersection.
    pub fn get_ranges_batched(
        &self,
        rays: &[Ray],
        global_indices: &[usize],
        total_prims: usize,
        results: &mut [(f32, f32)],
    ) {
        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let center = self.centers[local_idx];
            let radius2 = self.radius2s[local_idx];

            for (ray_idx, ray) in rays.iter().enumerate() {
                let oc = ray.origin - center;
                let a = ray.vector.length_squared();
                let b = oc.dot(ray.vector);
                let c = oc.length_squared() - radius2;
                let discriminant = b * b - a * c;

                if discriminant > 0.0 {
                    let sqrt_d = discriminant.sqrt();
                    results[ray_idx * total_prims + global_idx] =
                        ((-b - sqrt_d) / a, (-b + sqrt_d) / a);
                } else {
                    results[ray_idx * total_prims + global_idx] =
                        (f32::INFINITY, f32::NEG_INFINITY);
                }
            }
        }
    }
}
