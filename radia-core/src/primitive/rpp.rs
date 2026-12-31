//! Batched axis-aligned box (RPP) slab intersection with bundle culling.

use crate::constants::{EPSILON, T_EPSILON};
use crate::csg::{SEGMENT_MAX, SEGMENT_MIN};
use crate::primitive::batch::{
    BATCH_SIZE, RayBatch64, RayEventMasks, aabb_disjoint, record_event_masks_4,
};
use crate::primitive::Ray;
use crate::simd_math::F32x4;
use glam::Vec3A;

#[derive(Debug, Clone, Default)]
pub struct RPPData {
    pub mins: Vec<Vec3A>,
    pub maxs: Vec<Vec3A>,
}

impl RPPData {
    pub fn push(&mut self, min: Vec3A, max: Vec3A) {
        self.mins.push(min);
        self.maxs.push(max);
    }

    /// 4-wide SIMD batched AABB slab intersection using precomputed inverse directions.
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
        if global_indices.is_empty() {
            return;
        }
        let padded = batch.padded_len();
        let eps = F32x4::splat(EPSILON);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);
        let t_eps = F32x4::splat(T_EPSILON);
        let seg_min = F32x4::splat(SEGMENT_MIN);
        let seg_max = F32x4::splat(SEGMENT_MAX);

        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let mn = self.mins[local_idx];
            let mx = self.maxs[local_idx];

            if let Some(m) = masks.as_deref_mut() {
                if aabb_disjoint(batch.bundle_min, batch.bundle_max, mn, mx) {
                    continue;
                }
                if batch.bundle_min.x > mn.x + EPSILON
                    && batch.bundle_max.x < mx.x - EPSILON
                    && batch.bundle_min.y > mn.y + EPSILON
                    && batch.bundle_max.y < mx.y - EPSILON
                    && batch.bundle_min.z > mn.z + EPSILON
                    && batch.bundle_max.z < mx.z - EPSILON
                {
                    let bit = 1u64 << global_idx;
                    for slot in &mut m.init[..batch.len] {
                        *slot |= bit;
                    }
                    continue;
                }
            }

            let minx = F32x4::splat(mn.x);
            let miny = F32x4::splat(mn.y);
            let minz = F32x4::splat(mn.z);
            let maxx = F32x4::splat(mx.x);
            let maxy = F32x4::splat(mx.y);
            let maxz = F32x4::splat(mx.z);
            let base = global_idx * BATCH_SIZE;
            let tmin_out: &mut [f32; BATCH_SIZE] =
                (&mut t_mins[base..base + BATCH_SIZE]).try_into().unwrap();
            let tmax_out: &mut [f32; BATCH_SIZE] =
                (&mut t_maxs[base..base + BATCH_SIZE]).try_into().unwrap();
            let prim_bit = 1u64 << global_idx;

            for i in (0..padded).step_by(4) {
                let ox = F32x4::load(&batch.ox[i..]);
                let oy = F32x4::load(&batch.oy[i..]);
                let oz = F32x4::load(&batch.oz[i..]);
                let ivx = F32x4::load(&batch.inv_vx[i..]);
                let ivy = F32x4::load(&batch.inv_vy[i..]);
                let ivz = F32x4::load(&batch.inv_vz[i..]);

                let tx0 = minx.sub(ox).mul(ivx);
                let tx1 = maxx.sub(ox).mul(ivx);
                let lox = tx0.min(tx1);
                let hix = tx0.max(tx1);

                let ty0 = miny.sub(oy).mul(ivy);
                let ty1 = maxy.sub(oy).mul(ivy);
                let loy = ty0.min(ty1);
                let hiy = ty0.max(ty1);

                let tz0 = minz.sub(oz).mul(ivz);
                let tz1 = maxz.sub(oz).mul(ivz);
                let loz = tz0.min(tz1);
                let hiz = tz0.max(tz1);

                let tmin = lox.max(loy).max(loz);
                let tmax = hix.min(hiy).min(hiz);
                let hit = tmin.cmp_le(tmax.add(eps));

                if let Some(m) = masks.as_deref_mut() {
                    record_event_masks_4(m, i, prim_bit, hit, tmin, tmax, t_eps, seg_min, seg_max);
                    tmin.store(&mut tmin_out[i..]);
                    tmax.store(&mut tmax_out[i..]);
                } else {
                    F32x4::select(hit, tmin, pos_inf).store(&mut tmin_out[i..]);
                    F32x4::select(hit, tmax, neg_inf).store(&mut tmax_out[i..]);
                }
            }
        }
    }

    /// Scalar reference batched RPP slab intersection.
    pub fn get_ranges_batched(
        &self,
        rays: &[Ray],
        global_indices: &[usize],
        total_prims: usize,
        results: &mut [(f32, f32)],
    ) {
        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let min = self.mins[local_idx];
            let max = self.maxs[local_idx];

            for (ray_idx, ray) in rays.iter().enumerate() {
                let inv_dir = 1.0 / ray.vector;
                let t0 = (min - ray.origin) * inv_dir;
                let t1 = (max - ray.origin) * inv_dir;
                let tmin_v = t0.min(t1);
                let tmax_v = t0.max(t1);
                let tmin = tmin_v.max_element();
                let tmax = tmax_v.min_element();
                if tmin <= tmax + EPSILON {
                    results[ray_idx * total_prims + global_idx] = (tmin, tmax);
                } else {
                    results[ray_idx * total_prims + global_idx] =
                        (f32::INFINITY, f32::NEG_INFINITY);
                }
            }
        }
    }
}
