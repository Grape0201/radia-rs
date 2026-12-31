//! Batched finite cylinder intersection via `(infinite cylinder) ∩ (axial slab)`.

use crate::constants::{EPSILON, EPSILON2, T_EPSILON};
use crate::csg::{SEGMENT_MAX, SEGMENT_MIN};
use crate::primitive::batch::{
    BATCH_SIZE, RayBatch64, RayEventMasks, aabb_disjoint, record_event_masks_4,
};
use crate::primitive::Ray;
use crate::simd_math::F32x4;
use glam::Vec3A;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AxisKind {
    X,
    Y,
    Z,
    General,
}

impl AxisKind {
    #[inline]
    fn classify(axis: Vec3A) -> Self {
        const THRESH: f32 = 1.0 - 1e-5;
        if axis.z.abs() >= THRESH {
            Self::Z
        } else if axis.x.abs() >= THRESH {
            Self::X
        } else if axis.y.abs() >= THRESH {
            Self::Y
        } else {
            Self::General
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CylinderData {
    pub centers: Vec<Vec3A>,
    pub directions: Vec<Vec3A>,
    pub radius2s: Vec<f32>,
    pub half_heights: Vec<f32>,
    axis_kinds: Vec<AxisKind>,
    aabb_mins: Vec<Vec3A>,
    aabb_maxs: Vec<Vec3A>,
}

impl CylinderData {
    pub fn push(&mut self, center: Vec3A, direction: Vec3A, radius2: f32, half_height: f32) {
        let r = radius2.max(0.0).sqrt();
        let ax = direction.x.abs();
        let ay = direction.y.abs();
        let az = direction.z.abs();
        let ext = Vec3A::new(
            half_height * ax + r * (1.0 - ax * ax).max(0.0).sqrt(),
            half_height * ay + r * (1.0 - ay * ay).max(0.0).sqrt(),
            half_height * az + r * (1.0 - az * az).max(0.0).sqrt(),
        );
        self.centers.push(center);
        self.directions.push(direction);
        self.radius2s.push(radius2);
        self.half_heights.push(half_height);
        self.axis_kinds.push(AxisKind::classify(direction));
        self.aabb_mins.push(center - ext);
        self.aabb_maxs.push(center + ext);
    }

    /// Branchless 4-wide SIMD finite cylinder intersection via
    /// `(infinite cylinder interval) ∩ (axial slab interval)`.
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
        let n_cyls = self.centers.len();
        if n_cyls == 0 {
            return;
        }
        let padded = batch.padded_len();
        let zero = F32x4::splat(0.0);
        let one = F32x4::splat(1.0);
        let eps = F32x4::splat(EPSILON);
        let eps2 = F32x4::splat(EPSILON2);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);
        let t_eps = F32x4::splat(T_EPSILON);
        let seg_min = F32x4::splat(SEGMENT_MIN);
        let seg_max = F32x4::splat(SEGMENT_MAX);

        // Cached per-batch axis quantities so coaxial/parallel world-axis cylinders share
        // expensive SIMD divisions (`1/vw`, `1/(vu^2 + vv^2)`) and coaxial dot products.
        let mut cached_axis: Option<AxisKind> = None;
        let mut cached_center: Option<Vec3A> = None;
        let mut a_uv_cache = [0.0f32; BATCH_SIZE];
        let mut inv_a_uv_cache = [0.0f32; BATCH_SIZE];
        let mut inv_vw_cache = [0.0f32; BATCH_SIZE];
        let mut b_uv_cache = [0.0f32; BATCH_SIZE];
        let mut wp2_uv_cache = [0.0f32; BATCH_SIZE];
        let mut ww_cache = [0.0f32; BATCH_SIZE];

        for local_idx in 0..n_cyls {
            let center = self.centers[local_idx];
            let axis = self.directions[local_idx];
            let radius2 = self.radius2s[local_idx];
            let half_height = self.half_heights[local_idx];
            let global_idx = global_indices[local_idx];
            let base = global_idx * BATCH_SIZE;
            let prim_bit = 1u64 << global_idx;

            if half_height <= EPSILON {
                if masks.is_none() {
                    let tmin_out: &mut [f32; BATCH_SIZE] =
                        (&mut t_mins[base..base + BATCH_SIZE]).try_into().unwrap();
                    let tmax_out: &mut [f32; BATCH_SIZE] =
                        (&mut t_maxs[base..base + BATCH_SIZE]).try_into().unwrap();
                    for i in (0..padded).step_by(4) {
                        pos_inf.store(&mut tmin_out[i..]);
                        neg_inf.store(&mut tmax_out[i..]);
                    }
                }
                continue;
            }

            if masks.is_some()
                && aabb_disjoint(
                    batch.bundle_min,
                    batch.bundle_max,
                    self.aabb_mins[local_idx],
                    self.aabb_maxs[local_idx],
                )
            {
                continue;
            }

            let tmin_out: &mut [f32; BATCH_SIZE] =
                (&mut t_mins[base..base + BATCH_SIZE]).try_into().unwrap();
            let tmax_out: &mut [f32; BATCH_SIZE] =
                (&mut t_maxs[base..base + BATCH_SIZE]).try_into().unwrap();

            let r2 = F32x4::splat(radius2);
            let hh = F32x4::splat(half_height);
            let neg_hh = F32x4::splat(-half_height);
            let hh_eps = F32x4::splat(half_height + EPSILON);

            let kind = self.axis_kinds[local_idx];
            if kind != AxisKind::General {
                let (ou, ov, ow, vu, vv, vw, cu_s, cv_s, cw_s) = match kind {
                    AxisKind::Z => (
                        &batch.ox, &batch.oy, &batch.oz, &batch.vx, &batch.vy, &batch.vz,
                        center.x, center.y, center.z,
                    ),
                    AxisKind::X => (
                        &batch.oy, &batch.oz, &batch.ox, &batch.vy, &batch.vz, &batch.vx,
                        center.y, center.z, center.x,
                    ),
                    AxisKind::Y => (
                        &batch.oz, &batch.ox, &batch.oy, &batch.vz, &batch.vx, &batch.vy,
                        center.z, center.x, center.y,
                    ),
                    AxisKind::General => unreachable!(),
                };

                if cached_axis != Some(kind) {
                    for i in (0..padded).step_by(4) {
                        let v_u = F32x4::load(&vu[i..]);
                        let v_v = F32x4::load(&vv[i..]);
                        let v_w = F32x4::load(&vw[i..]);
                        let a_uv = v_v.mul_add(v_v, v_u.mul(v_u));
                        let a_nz = a_uv.cmp_gt(eps2);
                        let inv_a =
                            F32x4::select(a_nz, one.div(F32x4::select(a_nz, a_uv, one)), zero);
                        let vd_nz = v_w.abs().cmp_gt(eps);
                        let inv_vw =
                            F32x4::select(vd_nz, one.div(F32x4::select(vd_nz, v_w, one)), zero);
                        a_uv.store(&mut a_uv_cache[i..]);
                        inv_a.store(&mut inv_a_uv_cache[i..]);
                        inv_vw.store(&mut inv_vw_cache[i..]);
                    }
                    cached_axis = Some(kind);
                    cached_center = None;
                }

                if cached_center != Some(center) {
                    let cu = F32x4::splat(cu_s);
                    let cv = F32x4::splat(cv_s);
                    let cw = F32x4::splat(cw_s);
                    for i in (0..padded).step_by(4) {
                        let wu = F32x4::load(&ou[i..]).sub(cu);
                        let wv = F32x4::load(&ov[i..]).sub(cv);
                        let ww = F32x4::load(&ow[i..]).sub(cw);
                        let v_u = F32x4::load(&vu[i..]);
                        let v_v = F32x4::load(&vv[i..]);
                        let b_uv = wv.mul_add(v_v, wu.mul(v_u));
                        let wp2_uv = wv.mul_add(wv, wu.mul(wu));
                        b_uv.store(&mut b_uv_cache[i..]);
                        wp2_uv.store(&mut wp2_uv_cache[i..]);
                        ww.store(&mut ww_cache[i..]);
                    }
                    cached_center = Some(center);
                }

                for i in (0..padded).step_by(4) {
                    let v_w = F32x4::load(&vw[i..]);
                    let ww = F32x4::load(&ww_cache[i..]);
                    let inv_vw = F32x4::load(&inv_vw_cache[i..]);

                    let vd_nz = v_w.abs().cmp_gt(eps);
                    let s0 = neg_hh.sub(ww).mul(inv_vw);
                    let s1 = hh.sub(ww).mul(inv_vw);
                    let inside_slab = ww.abs().cmp_le(hh_eps);
                    let slab_min = F32x4::select(
                        vd_nz,
                        s0.min(s1),
                        F32x4::select(inside_slab, neg_inf, pos_inf),
                    );
                    let slab_max = F32x4::select(
                        vd_nz,
                        s0.max(s1),
                        F32x4::select(inside_slab, pos_inf, neg_inf),
                    );

                    let a = F32x4::load(&a_uv_cache[i..]);
                    let inv_a = F32x4::load(&inv_a_uv_cache[i..]);
                    let b = F32x4::load(&b_uv_cache[i..]);
                    let c = F32x4::load(&wp2_uv_cache[i..]).sub(r2);

                    let a_nz = a.cmp_gt(eps2);
                    let disc = b.mul_add(b, a.mul(c).neg());
                    let cyl_hit = disc.cmp_ge(zero);
                    let sqrt_d = disc.max(zero).sqrt();
                    let neg_b = b.neg();
                    let c0 = neg_b.sub(sqrt_d).mul(inv_a);
                    let c1 = neg_b.add(sqrt_d).mul(inv_a);
                    let inside_cyl = c.cmp_le(eps);

                    let cyl_min = F32x4::select(
                        a_nz,
                        F32x4::select(cyl_hit, c0, pos_inf),
                        F32x4::select(inside_cyl, neg_inf, pos_inf),
                    );
                    let cyl_max = F32x4::select(
                        a_nz,
                        F32x4::select(cyl_hit, c1, neg_inf),
                        F32x4::select(inside_cyl, pos_inf, neg_inf),
                    );

                    let tmin = cyl_min.max(slab_min);
                    let tmax = cyl_max.min(slab_max);
                    let hit = tmin.cmp_le(tmax);

                    if let Some(m) = masks.as_deref_mut() {
                        record_event_masks_4(
                            m, i, prim_bit, hit, tmin, tmax, t_eps, seg_min, seg_max,
                        );
                        tmin.store(&mut tmin_out[i..]);
                        tmax.store(&mut tmax_out[i..]);
                    } else {
                        F32x4::select(hit, tmin, pos_inf).store(&mut tmin_out[i..]);
                        F32x4::select(hit, tmax, neg_inf).store(&mut tmax_out[i..]);
                    }
                }
                continue;
            }

            let cx = F32x4::splat(center.x);
            let cy = F32x4::splat(center.y);
            let cz = F32x4::splat(center.z);
            let ax = F32x4::splat(axis.x);
            let ay = F32x4::splat(axis.y);
            let az = F32x4::splat(axis.z);

            for i in (0..padded).step_by(4) {
                let wx = F32x4::load(&batch.ox[i..]).sub(cx);
                let wy = F32x4::load(&batch.oy[i..]).sub(cy);
                let wz = F32x4::load(&batch.oz[i..]).sub(cz);

                let vx = F32x4::load(&batch.vx[i..]);
                let vy = F32x4::load(&batch.vy[i..]);
                let vz = F32x4::load(&batch.vz[i..]);

                let w_dot = wz.mul_add(az, wy.mul_add(ay, wx.mul(ax)));
                let v_dot = vz.mul_add(az, vy.mul_add(ay, vx.mul(ax)));

                // Axial slab interval
                let vd_nz = v_dot.abs().cmp_gt(eps);
                let inv_vd = F32x4::select(vd_nz, one.div(F32x4::select(vd_nz, v_dot, one)), zero);
                let s0 = neg_hh.sub(w_dot).mul(inv_vd);
                let s1 = hh.sub(w_dot).mul(inv_vd);
                let inside_slab = w_dot.abs().cmp_le(hh_eps);
                let slab_min = F32x4::select(
                    vd_nz,
                    s0.min(s1),
                    F32x4::select(inside_slab, neg_inf, pos_inf),
                );
                let slab_max = F32x4::select(
                    vd_nz,
                    s0.max(s1),
                    F32x4::select(inside_slab, pos_inf, neg_inf),
                );

                // Infinite cylinder interval: project w and v perpendicular to axis
                let neg_wd = w_dot.neg();
                let wpx = ax.mul_add(neg_wd, wx);
                let wpy = ay.mul_add(neg_wd, wy);
                let wpz = az.mul_add(neg_wd, wz);

                let neg_vdot = v_dot.neg();
                let vpx = ax.mul_add(neg_vdot, vx);
                let vpy = ay.mul_add(neg_vdot, vy);
                let vpz = az.mul_add(neg_vdot, vz);

                let a = vpz.mul_add(vpz, vpy.mul_add(vpy, vpx.mul(vpx)));
                let b = wpz.mul_add(vpz, wpy.mul_add(vpy, wpx.mul(vpx)));
                let wp2 = wpz.mul_add(wpz, wpy.mul_add(wpy, wpx.mul(wpx)));
                let c = wp2.sub(r2);

                let a_nz = a.cmp_gt(eps2);
                let disc = b.mul_add(b, a.mul(c).neg());
                let cyl_hit = disc.cmp_ge(zero);
                let sqrt_d = disc.max(zero).sqrt();
                let inv_a = F32x4::select(a_nz, one.div(F32x4::select(a_nz, a, one)), zero);
                let neg_b = b.neg();
                let c0 = neg_b.sub(sqrt_d).mul(inv_a);
                let c1 = neg_b.add(sqrt_d).mul(inv_a);
                let inside_cyl = c.cmp_le(eps);

                let cyl_min = F32x4::select(
                    a_nz,
                    F32x4::select(cyl_hit, c0, pos_inf),
                    F32x4::select(inside_cyl, neg_inf, pos_inf),
                );
                let cyl_max = F32x4::select(
                    a_nz,
                    F32x4::select(cyl_hit, c1, neg_inf),
                    F32x4::select(inside_cyl, pos_inf, neg_inf),
                );

                let tmin = cyl_min.max(slab_min);
                let tmax = cyl_max.min(slab_max);
                let hit = tmin.cmp_le(tmax);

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

    /// Scalar reference batched finite cylinder intersection.
    pub fn get_ranges_batched(
        &self,
        rays: &[Ray],
        global_indices: &[usize],
        total_prims: usize,
        results: &mut [(f32, f32)],
    ) {
        for (i, (&center, &direction)) in self.centers.iter().zip(&self.directions).enumerate() {
            let radius2 = self.radius2s[i];
            let half_height = self.half_heights[i];
            let global_idx = global_indices[i];

            if half_height <= EPSILON {
                for ray_idx in 0..rays.len() {
                    results[ray_idx * total_prims + global_idx] =
                        (f32::INFINITY, f32::NEG_INFINITY);
                }
                continue;
            }
            let axis = direction;

            for (ray_idx, ray) in rays.iter().enumerate() {
                let v = ray.vector;
                let w = ray.origin - center;

                let v_cross_axis = v.cross(axis);
                let w_cross_axis = w.cross(axis);

                let a = v_cross_axis.length_squared();
                let b = w_cross_axis.dot(v_cross_axis);
                let c = w_cross_axis.length_squared() - radius2;

                let mut t_min = f32::INFINITY;
                let mut t_max = f32::NEG_INFINITY;

                if a.abs() > EPSILON {
                    let discriminant = b * b - a * c;
                    if discriminant > 0.0 {
                        let sqrt_d = discriminant.sqrt();
                        for &t in &[(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                            let point = ray.origin + v * t;
                            let axial = (point - center).dot(axis);
                            if axial.abs() <= half_height + EPSILON {
                                if t < t_min {
                                    t_min = t;
                                }
                                if t > t_max {
                                    t_max = t;
                                }
                            }
                        }
                    }
                }

                let axis_dot_dir = v.dot(axis);
                if axis_dot_dir.abs() > EPSILON {
                    for &sign in &[1.0f32, -1.0f32] {
                        let cap_center = center + axis * (sign * half_height);
                        let t = (cap_center - ray.origin).dot(axis) / axis_dot_dir;
                        let point = ray.origin + v * t;
                        if (point - cap_center).length_squared() <= radius2 + EPSILON {
                            if t < t_min {
                                t_min = t;
                            }
                            if t > t_max {
                                t_max = t;
                            }
                        }
                    }
                }

                if t_min <= t_max {
                    results[ray_idx * total_prims + global_idx] = (t_min, t_max);
                } else {
                    results[ray_idx * total_prims + global_idx] =
                        (f32::INFINITY, f32::NEG_INFINITY);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::{RPPData, SphereData};
    use crate::source::PointSource;
    use glam::Vec3;

    #[test]
    fn test_cylinder_soa_matches_scalar_reference() {
        let mut cyl = CylinderData::default();
        let center = Vec3A::new(1.0, -2.0, 3.0);
        let dir = Vec3A::new(0.2, 0.3, 0.9).normalize();
        let radius2 = 4.0 * 4.0;
        let half_height = 10.0;
        cyl.push(center, dir, radius2, half_height);

        let u = dir.any_orthogonal_vector().normalize();
        let v = dir.cross(u);

        let test_cases: Vec<(Vec3A, Vec3A)> = vec![
            // Through side horizontally
            (center + u * 20.0, -u * 40.0),
            // Through both caps along axis
            (center - dir * 20.0, dir * 40.0),
            // Parallel to axis, inside cylinder (starts inside, exits top cap)
            (center + u * 2.0, dir * 20.0),
            // Parallel to axis, outside cylinder (miss)
            (center + u * 6.0 - dir * 20.0, dir * 40.0),
            // Oblique: enters side, exits top cap
            (center + u * 10.0 - dir * 2.0, -u * 12.0 + dir * 20.0),
            // Oblique: enters bottom cap, exits top cap
            (center - dir * 15.0 - u * 1.0, dir * 30.0 + u * 2.0),
            // Origin strictly inside cylinder, detector outside
            (center + u * 1.0 + v * 0.5, u * 10.0 + dir * 3.0),
            // Miss completely above top cap
            (center + dir * 15.0 + u * 10.0, -u * 20.0),
            // Miss completely off to side
            (center + u * 10.0 + v * 10.0, -u * 20.0),
            // Oblique grazing across corner
            (center + u * 8.0 + dir * 8.0, -u * 16.0 + dir * 4.0),
        ];

        let mut sources = Vec::new();
        let mut rays = Vec::new();
        let mut old_results = vec![(f32::INFINITY, f32::NEG_INFINITY); test_cases.len()];
        let mut t_mins = vec![f32::INFINITY; BATCH_SIZE];
        let mut t_maxs = vec![f32::NEG_INFINITY; BATCH_SIZE];

        for &(orig, vec) in &test_cases {
            rays.push(Ray {
                origin: orig,
                vector: vec,
            });
            sources.push(PointSource {
                position: orig.into(),
                intensity: 1.0,
            });
        }

        // Scalar reference for each ray individually
        cyl.get_ranges_batched(&rays, &[0], 1, &mut old_results);

        for (idx, &(orig, vec)) in test_cases.iter().enumerate() {
            let mut batch = RayBatch64::new();
            batch.fill_from_sources(
                &[PointSource {
                    position: Vec3::from(orig),
                    intensity: 1.0,
                }],
                orig + vec,
                false,
            );
            cyl.get_ranges_batched_soa(&batch, &[0], &mut t_mins, &mut t_maxs);
            let new_t0 = t_mins[0];
            let new_t1 = t_maxs[0];
            let (old_t0, old_t1) = old_results[idx];
            if old_t0 <= old_t1 {
                assert!(
                    (new_t0 - old_t0).abs() < 1e-4 && (new_t1 - old_t1).abs() < 1e-4,
                    "case {idx}: new=({new_t0}, {new_t1}) vs old=({old_t0}, {old_t1})"
                );
            } else {
                assert!(
                    new_t0 > new_t1,
                    "case {idx}: expected miss, got ({new_t0}, {new_t1}) (old=({old_t0}, {old_t1}))"
                );
            }
        }
    }

    #[test]
    fn test_sphere_and_rpp_soa_match_scalar_reference() {
        let mut spheres = SphereData::default();
        spheres.push(Vec3A::new(1.0, 2.0, 3.0), 25.0);
        let mut rpps = RPPData::default();
        rpps.push(Vec3A::new(-5.0, -4.0, -3.0), Vec3A::new(6.0, 7.0, 8.0));

        let detector = Vec3A::new(20.0, 15.0, -10.0);
        let mut sources = Vec::new();
        for i in 0..17 {
            let a = i as f32 * 0.7;
            sources.push(PointSource {
                position: Vec3::new(a.cos() * 12.0, a.sin() * 12.0, (i as f32 - 8.0) * 1.5),
                intensity: 1.0,
            });
        }
        // Include axis-aligned ray where one component of vector is 0
        sources.push(PointSource {
            position: Vec3::new(-10.0, detector.y, detector.z),
            intensity: 1.0,
        });
        sources.push(PointSource {
            position: Vec3::new(0.0, -4.0, detector.z), // lies on RPP y-min face
            intensity: 1.0,
        });

        let rays: Vec<Ray> = sources
            .iter()
            .map(|s| Ray {
                origin: Vec3A::from(s.position),
                vector: detector - Vec3A::from(s.position),
            })
            .collect();

        let mut old_res = vec![(f32::INFINITY, f32::NEG_INFINITY); rays.len() * 2];
        spheres.get_ranges_batched(&rays, &[0], 2, &mut old_res);
        rpps.get_ranges_batched(&rays, &[1], 2, &mut old_res);

        let mut batch = RayBatch64::new();
        batch.fill_from_sources(&sources, detector, true);
        let mut t_mins = vec![f32::INFINITY; 2 * BATCH_SIZE];
        let mut t_maxs = vec![f32::NEG_INFINITY; 2 * BATCH_SIZE];
        spheres.get_ranges_batched_soa(&batch, &[0], &mut t_mins, &mut t_maxs);
        rpps.get_ranges_batched_soa(&batch, &[1], &mut t_mins, &mut t_maxs);

        for i in 0..rays.len() {
            for p in 0..2 {
                let (ot0, ot1) = old_res[i * 2 + p];
                let nt0 = t_mins[p * BATCH_SIZE + i];
                let nt1 = t_maxs[p * BATCH_SIZE + i];
                if ot0 <= ot1 {
                    assert!(
                        (nt0 - ot0).abs() < 1e-4 && (nt1 - ot1).abs() < 1e-4,
                        "ray {i} prim {p}: new=({nt0}, {nt1}) old=({ot0}, {ot1})"
                    );
                } else {
                    assert!(
                        nt0 > nt1,
                        "ray {i} prim {p}: expected miss, got ({nt0}, {nt1})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_coaxial_xyz_cylinders_and_concentric_spheres_and_culling() {
        let detector = Vec3A::new(40.0, 12.0, -8.0);
        let mut sources = Vec::new();
        for i in 0..21 {
            let a = i as f32 * 0.45;
            sources.push(PointSource {
                position: Vec3::new(a.cos() * 3.0, a.sin() * 3.0, (i as f32 - 10.0) * 0.3),
                intensity: 1.0,
            });
        }
        let rays: Vec<Ray> = sources
            .iter()
            .map(|s| Ray {
                origin: Vec3A::from(s.position),
                vector: detector - Vec3A::from(s.position),
            })
            .collect();

        // 1. Coaxial cylinders along Z, X, Y + disjoint cylinder
        let mut cyls = CylinderData::default();
        cyls.push(Vec3A::ZERO, Vec3A::Z, 25.0, 20.0);
        cyls.push(Vec3A::ZERO, Vec3A::Z, 100.0, 30.0);
        cyls.push(Vec3A::new(10.0, 0.0, 0.0), Vec3A::X, 64.0, 15.0);
        cyls.push(Vec3A::new(10.0, 0.0, 0.0), Vec3A::X, 144.0, 25.0);
        cyls.push(Vec3A::new(5.0, 2.0, -1.0), Vec3A::Y, 36.0, 20.0);
        cyls.push(Vec3A::new(500.0, 500.0, 500.0), Vec3A::Z, 10.0, 10.0); // disjoint

        let mut old_cyl = vec![(f32::INFINITY, f32::NEG_INFINITY); rays.len() * 6];
        cyls.get_ranges_batched(&rays, &[0, 1, 2, 3, 4, 5], 6, &mut old_cyl);

        let mut batch = RayBatch64::new();
        batch.fill_from_sources(&sources, detector, true);
        let mut t_mins = vec![f32::INFINITY; 6 * BATCH_SIZE];
        let mut t_maxs = vec![f32::NEG_INFINITY; 6 * BATCH_SIZE];
        let mut masks = RayEventMasks::new();
        cyls.get_ranges_and_masks_soa(
            &batch,
            &[0, 1, 2, 3, 4, 5],
            &mut t_mins,
            &mut t_maxs,
            &mut masks,
        );

        for i in 0..rays.len() {
            // Disjoint cylinder (index 5) must have zero bits set.
            assert_eq!(
                (masks.init[i] | masks.enter[i] | masks.exit[i]) & (1 << 5),
                0
            );
            for p in 0..5 {
                let (ot0, ot1) = old_cyl[i * 6 + p];
                let expected_active = ot0 <= ot1
                    && ot1 - ot0 >= T_EPSILON
                    && ot1 > SEGMENT_MIN
                    && ot0 < SEGMENT_MAX;
                let got_init = ((masks.init[i] >> p) & 1) != 0;
                let got_enter = ((masks.enter[i] >> p) & 1) != 0;
                let got_exit = ((masks.exit[i] >> p) & 1) != 0;
                assert_eq!(got_init || got_enter, expected_active, "cyl ray {i} p {p}");
                if got_enter {
                    assert!((t_mins[p * BATCH_SIZE + i] - ot0).abs() < 1e-4);
                }
                if got_exit {
                    assert!((t_maxs[p * BATCH_SIZE + i] - ot1).abs() < 1e-4);
                }
            }
        }

        // 2. Concentric spheres + full-containment sphere + disjoint sphere + full-containment RPP
        let mut spheres = SphereData::default();
        spheres.push(Vec3A::ZERO, 25.0);
        spheres.push(Vec3A::ZERO, 225.0);
        spheres.push(Vec3A::ZERO, 10000.0); // fully contains bundle + detector
        spheres.push(Vec3A::new(-200.0, 0.0, 0.0), 16.0); // disjoint

        let mut rpps = RPPData::default();
        rpps.push(Vec3A::splat(-200.0), Vec3A::splat(200.0)); // fully contains bundle + detector
        rpps.push(Vec3A::splat(300.0), Vec3A::splat(400.0)); // disjoint

        let mut t_mins2 = vec![f32::INFINITY; 6 * BATCH_SIZE];
        let mut t_maxs2 = vec![f32::NEG_INFINITY; 6 * BATCH_SIZE];
        let mut masks2 = RayEventMasks::new();
        spheres.get_ranges_and_masks_soa(
            &batch,
            &[0, 1, 2, 3],
            &mut t_mins2,
            &mut t_maxs2,
            &mut masks2,
        );
        rpps.get_ranges_and_masks_soa(&batch, &[4, 5], &mut t_mins2, &mut t_maxs2, &mut masks2);

        for i in 0..rays.len() {
            // Full-containment sphere (2) and RPP (4) must set init only, no enter/exit
            assert_ne!(masks2.init[i] & (1 << 2), 0);
            assert_eq!((masks2.enter[i] | masks2.exit[i]) & (1 << 2), 0);
            assert_ne!(masks2.init[i] & (1 << 4), 0);
            assert_eq!((masks2.enter[i] | masks2.exit[i]) & (1 << 4), 0);
            // Disjoint sphere (3) and RPP (5) must have zero bits
            assert_eq!(
                (masks2.init[i] | masks2.enter[i] | masks2.exit[i]) & ((1 << 3) | (1 << 5)),
                0
            );
        }
    }
}
