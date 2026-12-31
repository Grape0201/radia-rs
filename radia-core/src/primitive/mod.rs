//! Convex geometric primitives, SoA ray batches, and SIMD intersection kernels.
//!
//! Submodules separate responsibilities cleanly (see `radia-core/docs/spec/02_ray_segmentation.md`):
//! - `batch`: `RayBatch64`, `RayEventMasks`, event mask classification, and AABB disjoint check.
//! - `sphere`: Batched sphere intersection with concentric-sphere caching and bundle culling.
//! - `rpp`: Batched axis-aligned box (RPP) slab intersection with bundle culling.
//! - `cylinder`: Batched finite cylinder intersection with axis-aligned fast paths and coaxial caching.

mod batch;
mod cylinder;
mod rpp;
mod sphere;

use glam::Vec3A;

pub use batch::{BATCH_SIZE, RayBatch64};
pub(crate) use batch::RayEventMasks;
pub use cylinder::CylinderData;
pub use rpp::RPPData;
pub use sphere::SphereData;

#[derive(Debug, Clone, Copy)]
pub enum PrimitiveTag {
    Sphere(usize),
    RPP(usize),
    Cylinder(usize),
}

/// Convex geometric primitives supported by `radia-core`.
///
/// Convexity guarantees that any ray intersects each primitive in at most one contiguous
/// parameter interval `[t0, t1]`.
#[derive(Debug, Clone)]
pub enum Primitive {
    Sphere {
        center: Vec3A,
        /// `radius^2` (`>= 0`)
        radius2: f32,
    },
    RectangularParallelPiped {
        /// Minimum corner `(min.x <= max.x, min.y <= max.y, min.z <= max.z)`
        min: Vec3A,
        max: Vec3A,
    },
    FiniteCylinder {
        center: Vec3A,
        /// Unit axis direction vector (`||direction|| == 1`)
        direction: Vec3A,
        /// `radius^2` (`>= 0`)
        radius2: f32,
        /// Half-height along `direction` (`>= 0`)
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
    /// Vector from `origin` (source, `t = 0`) to the detector point (`t = 1`).
    pub vector: Vec3A,
}
