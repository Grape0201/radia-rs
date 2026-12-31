use crate::constants::EPSILON;
use glam::{Vec3, Vec3A};

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct PointSource {
    pub position: Vec3,
    pub intensity: f32, // photons/sec or similar
}

pub fn generate_cylinder_source(
    start: Vec3A,
    axis: Vec3A, // vector from start to end
    radius: f32,
    nd_c: usize, // circumference division
    nd_h: usize, // height division
    nd_r: usize, // radius division
    total_intensity: f32,
) -> Vec<PointSource> {
    let mut sources = Vec::with_capacity(nd_c * nd_h * nd_r);

    let height = axis.length();
    let w = axis / height;

    // Create an orthogonal basis (u, v, w)
    let mut u = Vec3A::new(w.y - w.z, w.z - w.x, w.x - w.y);
    let u_norm = u.length();
    if u_norm < EPSILON {
        // w is parallel to (1,1,1), pick another vector
        u = Vec3A::new(1.0, -1.0, 0.0);
    }
    let u = u.normalize();
    let v = w.cross(u);

    let dr = radius / nd_r as f32;
    let dtheta = 2.0 * std::f32::consts::PI / nd_c as f32;
    let dz = height / nd_h as f32;

    let cos_sin_theta: Vec<(f32, f32)> = (0..nd_c)
        .map(|j| {
            let theta = (j as f32 + 0.5) * dtheta;
            (theta.cos(), theta.sin())
        })
        .collect();

    let mut total_weight = 0.0f64;

    for i in 0..nd_r {
        let r = (i as f32 + 0.5) * dr;
        let weight = r; // proportional to volume element r dr dtheta dz
        for &(cos_t, sin_t) in &cos_sin_theta {
            let radial = r * cos_t * u + r * sin_t * v;
            let base = start + radial;
            for k in 0..nd_h {
                let z = (k as f32 + 0.5) * dz;
                let p = base + w * z;

                sources.push(PointSource {
                    position: p.into(),
                    intensity: weight,
                });
                total_weight += weight as f64;
            }
        }
    }

    // Normalize intensities
    let scale = (total_intensity as f64 / total_weight) as f32;
    for src in &mut sources {
        src.intensity *= scale;
    }

    sources
}

#[allow(clippy::too_many_arguments)]
pub fn generate_cuboid_source(
    xmin: f32,
    xmax: f32,
    ymin: f32,
    ymax: f32,
    zmin: f32,
    zmax: f32,
    nd_x: usize,
    nd_y: usize,
    nd_z: usize,
    total_intensity: f32,
) -> Vec<PointSource> {
    let mut sources = Vec::with_capacity(nd_x * nd_y * nd_z);

    let dx = (xmax - xmin) / nd_x as f32;
    let dy = (ymax - ymin) / nd_y as f32;
    let dz = (zmax - zmin) / nd_z as f32;

    let intensity_per_point = total_intensity / (nd_x * nd_y * nd_z) as f32;

    for i in 0..nd_x {
        let x = xmin + (i as f32 + 0.5) * dx;
        for j in 0..nd_y {
            let y = ymin + (j as f32 + 0.5) * dy;
            for k in 0..nd_z {
                let z = zmin + (k as f32 + 0.5) * dz;

                sources.push(PointSource {
                    position: Vec3::new(x, y, z),
                    intensity: intensity_per_point,
                });
            }
        }
    }

    sources
}

pub fn generate_sphere_source(
    center: Vec3A,
    radius: f32,
    nd_r: usize,
    nd_theta: usize, // polar angle
    nd_phi: usize,   // azimuthal angle
    total_intensity: f32,
) -> Vec<PointSource> {
    let mut sources = Vec::with_capacity(nd_r * nd_theta * nd_phi);

    let dr = radius / nd_r as f32;
    let dtheta = std::f32::consts::PI / nd_theta as f32;
    let dphi = 2.0 * std::f32::consts::PI / nd_phi as f32;

    let sin_cos_theta: Vec<(f32, f32)> = (0..nd_theta)
        .map(|j| {
            let theta = (j as f32 + 0.5) * dtheta;
            (theta.sin(), theta.cos())
        })
        .collect();
    let cos_sin_phi: Vec<(f32, f32)> = (0..nd_phi)
        .map(|k| {
            let phi = (k as f32 + 0.5) * dphi;
            (phi.cos(), phi.sin())
        })
        .collect();

    let mut total_weight = 0.0f64;

    for i in 0..nd_r {
        let r = (i as f32 + 0.5) * dr;
        let r2 = r * r;
        for &(sin_t, cos_t) in &sin_cos_theta {
            let weight = r2 * sin_t; // proportional to volume element r^2 sin(theta) dr dtheta dphi
            let r_sin_t = r * sin_t;
            let pz = center.z + r * cos_t;
            for &(cos_p, sin_p) in &cos_sin_phi {
                let px = center.x + r_sin_t * cos_p;
                let py = center.y + r_sin_t * sin_p;

                sources.push(PointSource {
                    position: Vec3::new(px, py, pz),
                    intensity: weight,
                });
                total_weight += weight as f64;
            }
        }
    }

    // Normalize intensities
    let scale = (total_intensity as f64 / total_weight) as f32;
    for src in &mut sources {
        src.intensity *= scale;
    }

    sources
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_cuboid_source_count_bounds_and_intensity() {
        let total = 123.5f32;
        let srcs = generate_cuboid_source(-2.0, 4.0, 1.0, 5.0, -3.0, 3.0, 3, 4, 5, total);
        assert_eq!(srcs.len(), 3 * 4 * 5);
        let sum: f64 = srcs.iter().map(|s| s.intensity as f64).sum();
        assert!((sum - total as f64).abs() < 1e-4);
        for s in &srcs {
            assert!(s.position.x > -2.0 && s.position.x < 4.0);
            assert!(s.position.y > 1.0 && s.position.y < 5.0);
            assert!(s.position.z > -3.0 && s.position.z < 3.0);
            assert!(s.intensity > 0.0);
        }
    }

    #[test]
    fn test_generate_sphere_source_count_bounds_and_intensity() {
        let center = Vec3A::new(1.0, -2.0, 3.0);
        let radius = 5.0f32;
        let total = 42.0f32;
        let srcs = generate_sphere_source(center, radius, 4, 6, 8, total);
        assert_eq!(srcs.len(), 4 * 6 * 8);
        let sum: f64 = srcs.iter().map(|s| s.intensity as f64).sum();
        assert!((sum - total as f64).abs() < 1e-4);
        for s in &srcs {
            let d = (Vec3A::from(s.position) - center).length();
            assert!(d > 0.0 && d < radius);
            assert!(s.intensity > 0.0);
        }
    }

    #[test]
    fn test_generate_cylinder_source_general_and_diagonal_axis() {
        let start = Vec3A::new(1.0, 2.0, -1.0);
        let radius = 3.0f32;
        let total = 100.0f32;

        // Test both a regular axis and the (1,1,1) fallback axis branch
        for axis in [Vec3A::new(0.0, 0.0, 10.0), Vec3A::new(6.0, 6.0, 6.0)] {
            let height = axis.length();
            let w = axis / height;
            let srcs = generate_cylinder_source(start, axis, radius, 8, 5, 4, total);
            assert_eq!(srcs.len(), 8 * 5 * 4);
            let sum: f64 = srcs.iter().map(|s| s.intensity as f64).sum();
            assert!((sum - total as f64).abs() < 1e-4);
            for s in &srcs {
                let rel = Vec3A::from(s.position) - start;
                let z = rel.dot(w);
                let radial = (rel - w * z).length();
                assert!(z > 0.0 && z < height, "z={z} out of (0, {height})");
                assert!(radial > 0.0 && radial < radius, "r={radial} out of (0, {radius})");
                assert!(s.intensity > 0.0);
            }
        }
    }
}
