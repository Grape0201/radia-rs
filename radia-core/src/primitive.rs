use crate::constants::{EPSILON, EPSILON2};
use crate::simd_math::F32x4;
use crate::source::PointSource;
use glam::Vec3A;

pub const BATCH_SIZE: usize = 64;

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
        let n = sources.len();
        debug_assert!(n <= BATCH_SIZE);
        self.len = n;

        let dx = detector.x;
        let dy = detector.y;
        let dz = detector.z;
        let inv_4pi = 1.0 / (4.0 * std::f32::consts::PI);

        for (i, src) in sources.iter().enumerate() {
            let ox = src.position.x;
            let oy = src.position.y;
            let oz = src.position.z;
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
                self.inv_4pi_dist2[i] = src.intensity * inv_4pi * inv_l2;
                self.valid[i] = true;
            } else {
                self.inv_len_sq[i] = 0.0;
                self.ray_len[i] = 0.0;
                self.inv_4pi_dist2[i] = 0.0;
                self.valid[i] = false;
            }
        }

        // Pad tail to multiple of 4 so SIMD loops have no scalar tail.
        let padded = (n + 3) & !3;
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
    pub fn ray_at(&self, i: usize) -> Ray {
        Ray {
            origin: Vec3A::new(self.ox[i], self.oy[i], self.oz[i]),
            vector: Vec3A::new(self.vx[i], self.vy[i], self.vz[i]),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SphereData {
    pub centers: Vec<Vec3A>,
    pub radius2s: Vec<f32>,
}

impl SphereData {
    pub fn push(&mut self, center: Vec3A, radius2: f32) {
        self.centers.push(center);
        self.radius2s.push(radius2);
    }

    /// 4-wide SIMD batched sphere intersection writing contiguously in SoA `[prim][ray]` layout.
    pub fn get_ranges_batched_soa(
        &self,
        batch: &RayBatch64,
        global_indices: &[usize],
        t_mins: &mut [f32],
        t_maxs: &mut [f32],
    ) {
        let padded = batch.padded_len();
        let zero = F32x4::splat(0.0);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);

        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let center = self.centers[local_idx];
            let cx = F32x4::splat(center.x);
            let cy = F32x4::splat(center.y);
            let cz = F32x4::splat(center.z);
            let r2 = F32x4::splat(self.radius2s[local_idx]);
            let base = global_idx * BATCH_SIZE;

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
                let c = oc2.sub(r2);
                let disc = b.mul_add(b, a.mul(c).neg());

                let hit = disc.cmp_gt(zero);
                let sqrt_d = disc.max(zero).sqrt();
                let neg_b = b.neg();
                let t0 = neg_b.sub(sqrt_d).mul(inv_a);
                let t1 = neg_b.add(sqrt_d).mul(inv_a);

                F32x4::select(hit, t0, pos_inf).store(&mut t_mins[base + i..]);
                F32x4::select(hit, t1, neg_inf).store(&mut t_maxs[base + i..]);
            }
        }
    }

    /// Batched version of get_ranges to optimize for many rays.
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
        let padded = batch.padded_len();
        let eps = F32x4::splat(EPSILON);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);

        for (local_idx, &global_idx) in global_indices.iter().enumerate() {
            let mn = self.mins[local_idx];
            let mx = self.maxs[local_idx];
            let minx = F32x4::splat(mn.x);
            let miny = F32x4::splat(mn.y);
            let minz = F32x4::splat(mn.z);
            let maxx = F32x4::splat(mx.x);
            let maxy = F32x4::splat(mx.y);
            let maxz = F32x4::splat(mx.z);
            let base = global_idx * BATCH_SIZE;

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

                F32x4::select(hit, tmin, pos_inf).store(&mut t_mins[base + i..]);
                F32x4::select(hit, tmax, neg_inf).store(&mut t_maxs[base + i..]);
            }
        }
    }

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

#[derive(Debug, Clone, Default)]
pub struct CylinderData {
    pub centers: Vec<Vec3A>,
    pub directions: Vec<Vec3A>,
    pub radius2s: Vec<f32>,
    pub half_heights: Vec<f32>,
}

impl CylinderData {
    pub fn push(&mut self, center: Vec3A, direction: Vec3A, radius2: f32, half_height: f32) {
        self.centers.push(center);
        self.directions.push(direction);
        self.radius2s.push(radius2);
        self.half_heights.push(half_height);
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
        let padded = batch.padded_len();
        let zero = F32x4::splat(0.0);
        let one = F32x4::splat(1.0);
        let eps = F32x4::splat(EPSILON);
        let eps2 = F32x4::splat(EPSILON2);
        let pos_inf = F32x4::splat(f32::INFINITY);
        let neg_inf = F32x4::splat(f32::NEG_INFINITY);

        for (local_idx, (&center, &axis)) in self.centers.iter().zip(&self.directions).enumerate() {
            let radius2 = self.radius2s[local_idx];
            let half_height = self.half_heights[local_idx];
            let global_idx = global_indices[local_idx];
            let base = global_idx * BATCH_SIZE;

            if half_height <= EPSILON {
                for i in (0..padded).step_by(4) {
                    pos_inf.store(&mut t_mins[base + i..]);
                    neg_inf.store(&mut t_maxs[base + i..]);
                }
                continue;
            }

            let cx = F32x4::splat(center.x);
            let cy = F32x4::splat(center.y);
            let cz = F32x4::splat(center.z);
            let ax = F32x4::splat(axis.x);
            let ay = F32x4::splat(axis.y);
            let az = F32x4::splat(axis.z);
            let r2 = F32x4::splat(radius2);
            let hh = F32x4::splat(half_height);
            let neg_hh = F32x4::splat(-half_height);
            let hh_eps = F32x4::splat(half_height + EPSILON);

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

                F32x4::select(hit, tmin, pos_inf).store(&mut t_mins[base + i..]);
                F32x4::select(hit, tmax, neg_inf).store(&mut t_maxs[base + i..]);
            }
        }
    }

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

#[derive(Debug, Clone, Copy)]
pub enum PrimitiveTag {
    Sphere(usize),
    RPP(usize),
    Cylinder(usize),
}

/// Only convex primitives are supported.
#[derive(Debug, Clone)]
pub enum Primitive {
    Sphere {
        center: Vec3A,
        /// radius^2
        radius2: f32,
    },
    RectangularParallelPiped {
        min: Vec3A,
        max: Vec3A,
    },
    FiniteCylinder {
        center: Vec3A,
        /// unit vector
        direction: Vec3A,
        /// radius^2
        radius2: f32,
        half_height: f32,
    },
}

impl std::fmt::Display for Primitive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Primitive::Sphere { center, radius2 } => {
                write!(f, "Sphere {{ center: {:?}, radius2: {} }}", center, radius2)
            }
            Primitive::RectangularParallelPiped { min, max } => write!(
                f,
                "RectangularParallelPiped {{ min: {:?}, max: {:?} }}",
                min, max
            ),
            Primitive::FiniteCylinder {
                center,
                direction,
                radius2,
                half_height,
            } => write!(
                f,
                "FiniteCylinder {{ center: {:?}, direction: {:?}, radius2: {}, half_height: {} }}",
                center, direction, radius2, half_height
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Ray {
    pub origin: Vec3A,
    /// from origin to the detector point
    pub vector: Vec3A,
}

#[cfg(test)]
mod tests {
    use super::*;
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
}
