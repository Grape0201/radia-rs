use crate::constants::{EPSILON, T_EPSILON};
use crate::mass_attenuation::MaterialIndex;
use crate::primitive::{
    BATCH_SIZE, CylinderData, Primitive, PrimitiveTag, RPPData, Ray, RayBatch64, RayEventMasks,
    SphereData,
};

pub const SEGMENT_MIN: f32 = EPSILON;
pub const SEGMENT_MAX: f32 = 1.0 - EPSILON;

pub(crate) const CSG_CACHE_LEN: usize = 256;

/// Flatten `CSGNode` into a list of instructions (Reverse Polish Notation)
#[derive(PartialEq, Debug, Clone, Copy)]
pub enum Instruction {
    Union,
    Intersection,
    Difference,
    Complement,
    PushPrimitive(usize),
}

pub struct FlatCSG {
    pub instructions: Vec<Instruction>,
}

impl FlatCSG {
    #[cfg(test)]
    #[inline(always)]
    fn evaluate_bitmask(&self, mask: u64) -> bool {
        let mut stack = 0u64;
        let mut top = 0;

        for op in &self.instructions {
            match op {
                Instruction::PushPrimitive(id) => {
                    let bit = (mask >> id) & 1;
                    stack |= bit << top;
                    top += 1;
                }
                Instruction::Union => {
                    let b = (stack >> (top - 1)) & 1;
                    let a = (stack >> (top - 2)) & 1;
                    stack &= !(1 << (top - 1));
                    stack &= !(1 << (top - 2));
                    stack |= (a | b) << (top - 2);
                    top -= 1;
                }
                Instruction::Intersection => {
                    let b = (stack >> (top - 1)) & 1;
                    let a = (stack >> (top - 2)) & 1;
                    stack &= !(1 << (top - 1));
                    stack &= !(1 << (top - 2));
                    stack |= (a & b) << (top - 2);
                    top -= 1;
                }
                Instruction::Difference => {
                    let b = (stack >> (top - 1)) & 1;
                    let a = (stack >> (top - 2)) & 1;
                    stack &= !(1 << (top - 1));
                    stack &= !(1 << (top - 2));
                    stack |= (a & !b) << (top - 2);
                    top -= 1;
                }
                Instruction::Complement => {
                    let a = (stack >> (top - 1)) & 1;
                    stack &= !(1 << (top - 1));
                    stack |= (!a & 1) << (top - 1);
                }
            }
        }
        (stack & 1) != 0
    }

    fn check_primitive_indices(
        &self,
        primitive_len: usize,
    ) -> Result<(), CSGInstructionValidationError> {
        for op in &self.instructions {
            if let Instruction::PushPrimitive(id) = op {
                if *id >= primitive_len {
                    return Err(CSGInstructionValidationError::PrimitiveIndexOutOfBounds {
                        index: *id,
                    });
                }
                if *id >= 64 {
                    return Err(CSGInstructionValidationError::Other(
                        "Only up to 64 primitives are supported for bitmask evaluation".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum CompiledCell<'a> {
    /// Matches iff `(mask & care_mask) == expected_mask`.
    Conjunction {
        care_mask: u64,
        expected_mask: u64,
        material_id: MaterialIndex,
    },
    /// General RPN fallback.
    Rpn {
        instructions: &'a [Instruction],
        material_id: MaterialIndex,
    },
}

enum AbstractExpr {
    Conjunction { care: u64, expected: u64 },
    AlwaysFalse,
    General,
}

fn try_compile_cell<'a>(cell: &'a Cell) -> Option<CompiledCell<'a>> {
    let mut stack: Vec<AbstractExpr> = Vec::with_capacity(cell.csg.instructions.len());
    for &op in &cell.csg.instructions {
        match op {
            Instruction::PushPrimitive(id) => {
                if id >= 64 {
                    return Some(CompiledCell::Rpn {
                        instructions: &cell.csg.instructions,
                        material_id: cell.material_id,
                    });
                }
                let bit = 1u64 << id;
                stack.push(AbstractExpr::Conjunction {
                    care: bit,
                    expected: bit,
                });
            }
            Instruction::Complement => {
                let top = stack.pop()?;
                match top {
                    AbstractExpr::Conjunction { care, expected } if care.count_ones() == 1 => {
                        stack.push(AbstractExpr::Conjunction {
                            care,
                            expected: expected ^ care,
                        });
                    }
                    _ => stack.push(AbstractExpr::General),
                }
            }
            Instruction::Intersection => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                match (a, b) {
                    (AbstractExpr::AlwaysFalse, _) | (_, AbstractExpr::AlwaysFalse) => {
                        stack.push(AbstractExpr::AlwaysFalse);
                    }
                    (
                        AbstractExpr::Conjunction {
                            care: ca,
                            expected: ea,
                        },
                        AbstractExpr::Conjunction {
                            care: cb,
                            expected: eb,
                        },
                    ) => {
                        let common = ca & cb;
                        if (ea & common) != (eb & common) {
                            stack.push(AbstractExpr::AlwaysFalse);
                        } else {
                            stack.push(AbstractExpr::Conjunction {
                                care: ca | cb,
                                expected: ea | eb,
                            });
                        }
                    }
                    _ => stack.push(AbstractExpr::General),
                }
            }
            Instruction::Difference => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                match (a, b) {
                    (AbstractExpr::AlwaysFalse, _) => stack.push(AbstractExpr::AlwaysFalse),
                    (a, AbstractExpr::AlwaysFalse) => stack.push(a),
                    (
                        AbstractExpr::Conjunction {
                            care: ca,
                            expected: ea,
                        },
                        AbstractExpr::Conjunction {
                            care: cb,
                            expected: eb,
                        },
                    ) if cb.count_ones() == 1 => {
                        let neg_eb = eb ^ cb;
                        let common = ca & cb;
                        if (ea & common) != (neg_eb & common) {
                            stack.push(AbstractExpr::AlwaysFalse);
                        } else {
                            stack.push(AbstractExpr::Conjunction {
                                care: ca | cb,
                                expected: ea | neg_eb,
                            });
                        }
                    }
                    _ => stack.push(AbstractExpr::General),
                }
            }
            Instruction::Union => {
                let _b = stack.pop()?;
                let _a = stack.pop()?;
                stack.push(AbstractExpr::General);
            }
        }
    }

    if stack.len() != 1 {
        return Some(CompiledCell::Rpn {
            instructions: &cell.csg.instructions,
            material_id: cell.material_id,
        });
    }

    match stack.pop().unwrap() {
        AbstractExpr::AlwaysFalse => None,
        AbstractExpr::Conjunction { care, expected } => Some(CompiledCell::Conjunction {
            care_mask: care,
            expected_mask: expected,
            material_id: cell.material_id,
        }),
        AbstractExpr::General => Some(CompiledCell::Rpn {
            instructions: &cell.csg.instructions,
            material_id: cell.material_id,
        }),
    }
}

#[inline(always)]
fn eval_rpn(instructions: &[Instruction], mask: u64) -> bool {
    let mut stack = 0u64;
    let mut top = 0u32;

    for op in instructions {
        match *op {
            Instruction::PushPrimitive(id) => {
                let bit = (mask >> id) & 1;
                stack |= bit << top;
                top += 1;
            }
            Instruction::Union => {
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a | b) << (top - 2);
                top -= 1;
            }
            Instruction::Intersection => {
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a & b) << (top - 2);
                top -= 1;
            }
            Instruction::Difference => {
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a & !b) << (top - 2);
                top -= 1;
            }
            Instruction::Complement => {
                let a = (stack >> (top - 1)) & 1;
                stack &= !(1 << (top - 1));
                stack |= (!a & 1) << (top - 1);
            }
        }
    }
    (stack & 1) != 0
}

pub(crate) enum CsgEvaluator<'a> {
    Empty,
    /// Inline truth-table lookup for `n_prims <= 6` (zero heap allocation, `u16::MAX` means `None`).
    LutInline { table: [u16; 64] },
    /// Full truth-table lookup for `7 <= n_prims <= 12` (`u16::MAX` means `None`).
    Lut { table: Vec<u16> },
    /// Branchless flat conjunction-only cells (`(care_mask, expected_mask, material_id)`).
    CompiledConjunction { cells: Vec<(u64, u64, u16)> },
    /// General compiled cell predicates with direct-mapped mask cache in `KernelScratch`.
    Compiled { cells: Vec<CompiledCell<'a>> },
}

impl<'a> CsgEvaluator<'a> {
    fn fill_lut(world: &'a World, table: &mut [u16]) {
        let compiled: Vec<CompiledCell<'a>> = world
            .cells
            .iter()
            .filter_map(try_compile_cell)
            .collect();
        for (mask, slot) in table.iter_mut().enumerate() {
            let m = mask as u64;
            for cell in &compiled {
                let hit = match *cell {
                    CompiledCell::Conjunction {
                        care_mask,
                        expected_mask,
                        material_id,
                    } => {
                        if (m & care_mask) == expected_mask {
                            Some(material_id)
                        } else {
                            None
                        }
                    }
                    CompiledCell::Rpn {
                        instructions,
                        material_id,
                    } => {
                        if eval_rpn(instructions, m) {
                            Some(material_id)
                        } else {
                            None
                        }
                    }
                };
                if let Some(mat_id) = hit {
                    *slot = mat_id as u16;
                    break;
                }
            }
        }
    }

    fn build_compiled_inner(cells: Vec<CompiledCell<'a>>) -> Self {
        if cells.is_empty() {
            return Self::Empty;
        }
        let all_conj_u16 = cells.iter().all(|c| {
            matches!(
                c,
                CompiledCell::Conjunction { material_id, .. }
                    if *material_id < EMPTY_CACHE_SENTINEL as usize
            )
        });
        if all_conj_u16 {
            let flat = cells
                .into_iter()
                .map(|c| match c {
                    CompiledCell::Conjunction {
                        care_mask,
                        expected_mask,
                        material_id,
                    } => (care_mask, expected_mask, material_id as u16),
                    CompiledCell::Rpn { .. } => unreachable!(),
                })
                .collect();
            Self::CompiledConjunction { cells: flat }
        } else {
            Self::Compiled { cells }
        }
    }

    #[cfg(test)]
    pub(crate) fn build_compiled(world: &'a World) -> Self {
        let cells: Vec<CompiledCell<'a>> = world
            .cells
            .iter()
            .filter_map(try_compile_cell)
            .collect();
        Self::build_compiled_inner(cells)
    }

    pub(crate) fn build(world: &'a World, num_sources: usize) -> Self {
        if world.cells.is_empty() {
            return Self::Empty;
        }
        let n_prims = world.primitives.len();
        let ids_fit_u16 = world.cells.iter().all(|c| c.material_id < u16::MAX as usize);

        if n_prims <= 6 && ids_fit_u16 {
            let size = 1usize << n_prims;
            let mut table = [u16::MAX; 64];
            Self::fill_lut(world, &mut table[..size]);
            return Self::LutInline { table };
        }

        if n_prims <= 12 && num_sources >= (1usize << n_prims) && ids_fit_u16 {
            let size = 1usize << n_prims;
            let mut table = vec![u16::MAX; size];
            Self::fill_lut(world, &mut table);
            return Self::Lut { table };
        }

        let cells: Vec<CompiledCell<'a>> = world
            .cells
            .iter()
            .filter_map(try_compile_cell)
            .collect();
        Self::build_compiled_inner(cells)
    }

    #[inline(always)]
    pub(crate) fn needs_cache(&self) -> bool {
        matches!(self, Self::Compiled { .. } | Self::CompiledConjunction { .. })
    }

    #[inline(always)]
    pub(crate) fn eval_mask(
        &self,
        mask: u64,
        cache: &mut [(u64, u16); CSG_CACHE_LEN],
    ) -> Option<MaterialIndex> {
        match self {
            Self::Empty => None,
            Self::LutInline { table } => {
                let v = table[(mask as usize) & 63];
                if v == u16::MAX {
                    None
                } else {
                    Some(v as MaterialIndex)
                }
            }
            Self::Lut { table } => {
                let v = table[mask as usize];
                if v == u16::MAX {
                    None
                } else {
                    Some(v as MaterialIndex)
                }
            }
            Self::CompiledConjunction { cells } => {
                let slot_idx = ((mask.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize;
                let (cached_mask, cached_val) = cache[slot_idx];
                if cached_val != EMPTY_CACHE_SENTINEL && cached_mask == mask {
                    return if cached_val == u16::MAX {
                        None
                    } else {
                        Some(cached_val as MaterialIndex)
                    };
                }

                let mut packed = u16::MAX;
                for &(care_mask, expected_mask, material_id) in cells {
                    if (mask & care_mask) == expected_mask {
                        packed = material_id;
                        break;
                    }
                }
                cache[slot_idx] = (mask, packed);
                if packed == u16::MAX {
                    None
                } else {
                    Some(packed as MaterialIndex)
                }
            }
            Self::Compiled { cells } => {
                let slot_idx = ((mask.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 56) as usize;
                let (cached_mask, cached_val) = cache[slot_idx];
                if cached_val != EMPTY_CACHE_SENTINEL && cached_mask == mask {
                    return if cached_val == u16::MAX {
                        None
                    } else {
                        Some(cached_val as MaterialIndex)
                    };
                }

                let mut result = None;
                for cell in cells {
                    match *cell {
                        CompiledCell::Conjunction {
                            care_mask,
                            expected_mask,
                            material_id,
                        } => {
                            if (mask & care_mask) == expected_mask {
                                result = Some(material_id);
                                break;
                            }
                        }
                        CompiledCell::Rpn {
                            instructions,
                            material_id,
                        } => {
                            if eval_rpn(instructions, mask) {
                                result = Some(material_id);
                                break;
                            }
                        }
                    }
                }

                let packed = match result {
                    Some(m) if m < EMPTY_CACHE_SENTINEL as usize => m as u16,
                    None => u16::MAX,
                    Some(_) => return result,
                };
                cache[slot_idx] = (mask, packed);
                result
            }
        }
    }
}

pub(crate) const EMPTY_CACHE_SENTINEL: u16 = u16::MAX - 1;

pub struct Cell {
    pub csg: FlatCSG,
    pub material_id: MaterialIndex,
}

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

pub struct World {
    pub primitives: PrimitiveStorage,
    pub cells: Vec<Cell>,
}

impl World {
    /// Sweep-line ray segmentation over SoA intersection ranges `[prim][ray]` driven by
    /// SIMD-computed per-ray bitmasks (`init`, `enter`, `exit`) and a stack-allocated event array.
    /// Calls `emit(material_id, segment_length)` in order from source (`t=0`) to detector (`t=1`).
    /// When `SCALE_BY_RAY_LEN` is false, `emit` receives dimensionless `dt` instead of `dt * ray_len`.
    #[inline(always)]
    pub(crate) fn trace_ray_fast_soa<const SCALE_BY_RAY_LEN: bool>(
        &self,
        ray_idx: usize,
        ray_len: f32,
        t_mins: &[f32],
        t_maxs: &[f32],
        masks: &RayEventMasks,
        evaluator: &CsgEvaluator<'_>,
        events: &mut [u64; 128],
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
            events[n_ev] = ((rt0.to_bits() as u64) << 8) | (p as u64);
            n_ev += 1;
        }
        while xm != 0 {
            let p = xm.trailing_zeros() as usize;
            xm &= xm - 1;
            let rt1 = t_maxs[p * BATCH_SIZE + ray_idx];
            events[n_ev] = ((rt1.to_bits() as u64) << 8) | (p as u64);
            n_ev += 1;
        }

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

        let mut mask = init_mask;
        let mut prev_t = 0.0f32;
        let mut i = 0;

        while i < n_ev {
            let ev = events[i];
            let ev_t = f32::from_bits((ev >> 8) as u32);
            if ev_t - prev_t >= T_EPSILON {
                let dt = ev_t - prev_t;
                let length = if SCALE_BY_RAY_LEN { dt * ray_len } else { dt };
                let mat_id = evaluator.eval_mask(mask, cache);
                emit(mat_id, length);
                prev_t = ev_t;
            }
            mask ^= 1u64 << (ev & 0xFF);
            i += 1;

            while i < n_ev {
                let next_ev = events[i];
                let next_t = f32::from_bits((next_ev >> 8) as u32);
                if next_t - ev_t < T_EPSILON {
                    mask ^= 1u64 << (next_ev & 0xFF);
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
            for k in j..ranges.len() {
                let (rt0, rt1) = ranges[k];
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

    /// - Primitive indices are valid ?
    /// - CSG instructions are valid ?
    pub fn validate(&self) -> Result<(), CSGInstructionValidationError> {
        let primitive_len = self.primitives.len();
        for cell in &self.cells {
            cell.csg.check_primitive_indices(primitive_len)?;
            validate_csg_instructions(&cell.csg.instructions)?;
        }
        Ok(())
    }
}

#[derive(thiserror::Error, Debug, PartialEq)]
pub enum CSGInstructionValidationError {
    #[error("Primitive index out of bounds: {index}")]
    PrimitiveIndexOutOfBounds { index: usize },
    #[error("Empty instructions")]
    EmptyInstructions,
    #[error("Stack underflow at index {index}: {instruction}")]
    StackUnderflow { index: usize, instruction: String },
    #[error("Stack not exhausted: {remaining} items left")]
    StackNotExhausted { remaining: usize },
    #[error("{0}")]
    Other(String),
}

pub fn validate_csg_instructions(
    instructions: &[Instruction],
) -> Result<(), CSGInstructionValidationError> {
    if instructions.is_empty() {
        return Err(CSGInstructionValidationError::EmptyInstructions);
    }

    let mut depth: isize = 0;

    for (i, inst) in instructions.iter().enumerate() {
        match inst {
            Instruction::PushPrimitive(_) => depth += 1,
            // 2 pop -> 1 push = net -1
            Instruction::Union | Instruction::Intersection | Instruction::Difference => {
                if depth < 2 {
                    return Err(CSGInstructionValidationError::StackUnderflow {
                        index: i,
                        instruction: format!("{:?}", inst),
                    });
                }
                depth -= 1;
            }
            // net 0
            Instruction::Complement => {
                if depth < 1 {
                    return Err(CSGInstructionValidationError::StackUnderflow {
                        index: i,
                        instruction: format!("{:?}", inst),
                    });
                }
            }
        }
    }

    if depth != 1 {
        return Err(CSGInstructionValidationError::StackNotExhausted {
            remaining: depth as usize,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Instruction::*;
    use super::*;
    use crate::source::PointSource;
    use glam::{Vec3, Vec3A};

    #[test]
    fn test_check_primitive_indices() {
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
        assert!(world.validate().is_err());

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
        assert!(world.validate().is_err());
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
            .get_ranges_batched(&[ray.clone()], &mut ranges);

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
        let mut events = [0u64; 128];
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

            world.primitives.get_ranges_batched(&[ray.clone()], &mut ref_ranges);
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
                    ref_by_mat[m.map_or(4, |id| id)] += l;
                }
                for &(m, l) in &got_segs {
                    got_by_mat[m.map_or(4, |id| id)] += l;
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

    #[test]
    fn test_validate_single_primitive() {
        let instructions = vec![PushPrimitive(0)];
        assert_eq!(validate_csg_instructions(&instructions), Ok(()));
    }

    #[test]
    fn test_validate_two_primitives_no_op() {
        let instructions = vec![PushPrimitive(0), PushPrimitive(1)];
        assert!(matches!(
            validate_csg_instructions(&instructions),
            Err(CSGInstructionValidationError::StackNotExhausted { remaining: 2 })
        ));
    }

    #[test]
    fn test_validate_union() {
        let instructions = vec![PushPrimitive(0), PushPrimitive(1), Union];
        assert_eq!(validate_csg_instructions(&instructions), Ok(()));
    }

    #[test]
    fn test_validate_complement() {
        let instructions = vec![PushPrimitive(0), Complement];
        assert_eq!(validate_csg_instructions(&instructions), Ok(()));
    }

    #[test]
    fn test_validate_underflow() {
        let instructions = vec![PushPrimitive(0), Union];
        assert!(matches!(
            validate_csg_instructions(&instructions),
            Err(CSGInstructionValidationError::StackUnderflow { .. })
        ));
    }

    #[test]
    fn test_validate_complex() {
        // (A union B) difference (complement C)
        let instructions = vec![
            PushPrimitive(0),
            PushPrimitive(1),
            Union,
            PushPrimitive(2),
            Complement,
            Difference,
        ];
        assert_eq!(validate_csg_instructions(&instructions), Ok(()));
    }
}
