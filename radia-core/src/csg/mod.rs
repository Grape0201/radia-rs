//! Constructive Solid Geometry (CSG) world model, logic evaluator, and ray sweep-line segmentation.
//!
//! Submodules separate responsibilities cleanly for maintainability and formal verification:
//! - `logic`: Pure discrete RPN validation, evaluation, compilation, and multi-backend lookup.
//! - `sweep`: Event sorting networks and sweep-line ray segmentation over primitive intervals.

mod logic;
mod sweep;

use crate::primitive::{
    CylinderData, Primitive, PrimitiveTag, RPPData, Ray, RayBatch64, RayEventMasks, SphereData,
};

pub use logic::{
    CSGInstructionValidationError, Cell, FlatCSG, Instruction, MAX_PRIMITIVES, MAX_RPN_STACK_DEPTH,
    validate_csg_instructions,
};
pub(crate) use logic::{CSG_CACHE_LEN, CsgEvaluator, EMPTY_CACHE_SENTINEL};
pub use sweep::{SEGMENT_MAX, SEGMENT_MIN};
pub(crate) use sweep::MAX_SWEEP_EVENTS;

impl<'a> CsgEvaluator<'a> {
    pub(crate) fn build(world: &'a World, num_sources: usize) -> Self {
        Self::build_from_parts(&world.cells, world.primitives.len(), num_sources)
    }

    #[cfg(test)]
    pub(crate) fn build_compiled(world: &'a World) -> Self {
        Self::build_compiled_from_cells(&world.cells)
    }
}

/// Structure-of-Arrays (SoA) container for convex geometric primitives indexed by global primitive ID.
#[derive(Default, Debug, Clone)]
pub struct PrimitiveStorage {
    spheres: SphereData,
    rpps: RPPData,
    cylinders: CylinderData,
    tags: Vec<PrimitiveTag>,
    sphere_indices: Vec<usize>,
    rpp_indices: Vec<usize>,
    cylinder_indices: Vec<usize>,
}

impl PrimitiveStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, primitive: Primitive) -> usize {
        let id = self.tags.len();
        match primitive {
            Primitive::Sphere { center, radius2 } => {
                let local_idx = self.spheres.centers.len();
                self.tags.push(PrimitiveTag::Sphere(local_idx));
                self.sphere_indices.push(id);
                self.spheres.push(center, radius2);
            }
            Primitive::RectangularParallelPiped { min, max } => {
                let local_idx = self.rpps.mins.len();
                self.tags.push(PrimitiveTag::RPP(local_idx));
                self.rpp_indices.push(id);
                self.rpps.push(min, max);
            }
            Primitive::FiniteCylinder {
                center,
                direction,
                radius2,
                half_height,
            } => {
                let local_idx = self.cylinders.centers.len();
                self.tags.push(PrimitiveTag::Cylinder(local_idx));
                self.cylinder_indices.push(id);
                self.cylinders
                    .push(center, direction, radius2, half_height);
            }
        }
        id
    }

    #[inline]
    pub(crate) fn get_ranges_and_masks_soa(
        &self,
        batch: &RayBatch64,
        t_mins: &mut [f32],
        t_maxs: &mut [f32],
        masks: &mut RayEventMasks,
    ) {
        masks.clear(batch.len);
        self.spheres
            .get_ranges_and_masks_soa(batch, &self.sphere_indices, t_mins, t_maxs, masks);
        self.rpps
            .get_ranges_and_masks_soa(batch, &self.rpp_indices, t_mins, t_maxs, masks);
        self.cylinders
            .get_ranges_and_masks_soa(batch, &self.cylinder_indices, t_mins, t_maxs, masks);
    }

    #[allow(dead_code)]
    pub(crate) fn get_ranges_batched(&self, rays: &[Ray], results: &mut [(f32, f32)]) {
        let n_prims = self.len();
        self.spheres
            .get_ranges_batched(rays, &self.sphere_indices, n_prims, results);
        self.rpps
            .get_ranges_batched(rays, &self.rpp_indices, n_prims, results);
        self.cylinders
            .get_ranges_batched(rays, &self.cylinder_indices, n_prims, results);
    }

    pub fn len(&self) -> usize {
        self.tags.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    #[inline(always)]
    pub(crate) fn has_rpps(&self) -> bool {
        !self.rpps.mins.is_empty()
    }

    pub fn get_primitives(&self) -> Vec<Primitive> {
        self.tags
            .iter()
            .map(|&tag| match tag {
                PrimitiveTag::Sphere(i) => Primitive::Sphere {
                    center: self.spheres.centers[i],
                    radius2: self.spheres.radius2s[i],
                },
                PrimitiveTag::RPP(i) => Primitive::RectangularParallelPiped {
                    min: self.rpps.mins[i],
                    max: self.rpps.maxs[i],
                },
                PrimitiveTag::Cylinder(i) => Primitive::FiniteCylinder {
                    center: self.cylinders.centers[i],
                    direction: self.cylinders.directions[i],
                    radius2: self.cylinders.radius2s[i],
                    half_height: self.cylinders.half_heights[i],
                },
            })
            .collect()
    }
}

/// Complete CSG geometry consisting of convex primitives and ordered material cells.
pub struct World {
    pub primitives: PrimitiveStorage,
    pub cells: Vec<Cell>,
}

impl World {
    /// Validates world invariants:
    /// - Total primitive count does not exceed [`MAX_PRIMITIVES`] (64).
    /// - Every cell's primitive indices are in bounds.
    /// - Every cell's RPN instruction sequence is well-formed and within [`MAX_RPN_STACK_DEPTH`].
    pub fn validate(&self) -> Result<(), CSGInstructionValidationError> {
        let primitive_len = self.primitives.len();
        if primitive_len > MAX_PRIMITIVES {
            return Err(CSGInstructionValidationError::TooManyPrimitives {
                count: primitive_len,
                max: MAX_PRIMITIVES,
            });
        }
        for cell in &self.cells {
            cell.csg.check_primitive_indices(primitive_len)?;
            validate_csg_instructions(&cell.csg.instructions)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Instruction::*;
    use super::*;
    use glam::Vec3A;

    #[test]
    fn test_world_validate_primitive_bounds_and_limit() {
        let world = World {
            primitives: PrimitiveStorage::new(),
            cells: vec![],
        };
        assert!(world.validate().is_ok());

        let world = World {
            primitives: PrimitiveStorage::new(),
            cells: vec![Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(0)],
                },
                material_id: 0,
            }],
        };
        assert!(matches!(
            world.validate(),
            Err(CSGInstructionValidationError::PrimitiveIndexOutOfBounds { index: 0 })
        ));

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
        assert!(world.validate().is_ok());

        let mut primitives = PrimitiveStorage::new();
        primitives.add(Primitive::Sphere {
            center: Vec3A::ZERO,
            radius2: 1.0,
        });
        let world = World {
            primitives,
            cells: vec![Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(0), PushPrimitive(1), Union],
                },
                material_id: 0,
            }],
        };
        assert!(matches!(
            world.validate(),
            Err(CSGInstructionValidationError::PrimitiveIndexOutOfBounds { index: 1 })
        ));

        // More than MAX_PRIMITIVES primitives must be rejected even if unreferenced by cells.
        let mut too_many = PrimitiveStorage::new();
        for _ in 0..=MAX_PRIMITIVES {
            too_many.add(Primitive::Sphere {
                center: Vec3A::ZERO,
                radius2: 1.0,
            });
        }
        let world_too_many = World {
            primitives: too_many,
            cells: vec![],
        };
        assert_eq!(
            world_too_many.validate(),
            Err(CSGInstructionValidationError::TooManyPrimitives {
                count: MAX_PRIMITIVES + 1,
                max: MAX_PRIMITIVES,
            })
        );
    }
}
