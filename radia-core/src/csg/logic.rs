//! Pure discrete CSG logic: RPN validation, reference evaluation, abstract-interpretation
//! compiler, and multi-backend bitmask evaluator.
//!
//! This module is intentionally free of floating-point arithmetic, 3D geometry, and SIMD
//! intrinsics so that its semantics and invariants map cleanly to formal verification
//! (see `radia-core/docs/spec/01_csg.md`).

use crate::mass_attenuation::MaterialIndex;

/// Maximum number of primitives supported by the 64-bit bitmask representation.
pub const MAX_PRIMITIVES: usize = 64;

/// Maximum intermediate stack depth supported by the 64-bit bit-packed RPN stack in [`eval_rpn`].
pub const MAX_RPN_STACK_DEPTH: usize = 64;

/// Direct-mapped cache length (must be a power of two matching the 8-bit hash shift `>> 56`).
pub(crate) const CSG_CACHE_LEN: usize = 256;

/// Packed `u16` sentinel representing vacuum (`None`).
pub(crate) const NONE_MATERIAL_U16: u16 = u16::MAX;

/// Packed `u16` sentinel representing an unpopulated cache slot.
///
/// Any `MaterialIndex < EMPTY_CACHE_SENTINEL as usize` can be stored directly in the cache.
pub(crate) const EMPTY_CACHE_SENTINEL: u16 = u16::MAX - 1;

/// Fibonacci hashing constant for 64-bit mask -> 8-bit cache slot index.
const CACHE_HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Flatten `CSGNode` into a list of instructions (Reverse Polish Notation).
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum Instruction {
    Union,
    Intersection,
    Difference,
    Complement,
    PushPrimitive(usize),
}

/// RPN-encoded CSG expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatCSG {
    pub instructions: Vec<Instruction>,
}

/// A material cell defined by a CSG expression and its assigned material index.
#[derive(Debug, Clone)]
pub struct Cell {
    pub csg: FlatCSG,
    pub material_id: MaterialIndex,
}

/// Errors returned when validating CSG instructions or a [`crate::csg::World`].
#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum CSGInstructionValidationError {
    #[error("Too many primitives: {count} (maximum {max} supported for 64-bit bitmask evaluation)")]
    TooManyPrimitives { count: usize, max: usize },
    #[error("Primitive index out of bounds: {index}")]
    PrimitiveIndexOutOfBounds { index: usize },
    #[error("Empty instructions")]
    EmptyInstructions,
    #[error("Stack underflow at index {index}: {instruction}")]
    StackUnderflow { index: usize, instruction: String },
    #[error("Stack overflow at index {index}: exceeded maximum depth {max_depth}")]
    StackOverflow { index: usize, max_depth: usize },
    #[error("Stack not exhausted: {remaining} items left")]
    StackNotExhausted { remaining: usize },
    #[error("{0}")]
    Other(String),
}

impl FlatCSG {
    /// Checks that all primitive indices referenced in `self.instructions` are within
    /// `0..primitive_len` and `< MAX_PRIMITIVES`.
    pub(crate) fn check_primitive_indices(
        &self,
        primitive_len: usize,
    ) -> Result<(), CSGInstructionValidationError> {
        for op in &self.instructions {
            if let Instruction::PushPrimitive(id) = *op {
                if id >= primitive_len {
                    return Err(CSGInstructionValidationError::PrimitiveIndexOutOfBounds {
                        index: id,
                    });
                }
                if id >= MAX_PRIMITIVES {
                    return Err(CSGInstructionValidationError::TooManyPrimitives {
                        count: id + 1,
                        max: MAX_PRIMITIVES,
                    });
                }
            }
        }
        Ok(())
    }

    /// Reference bitmask evaluation for this CSG expression (delegates to [`eval_rpn`]).
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn evaluate_bitmask(&self, mask: u64) -> bool {
        eval_rpn(&self.instructions, mask)
    }
}

/// Validates that `instructions` forms a well-formed RPN boolean expression whose
/// intermediate stack depth always stays in `1..=MAX_RPN_STACK_DEPTH` and terminates at depth `1`.
pub fn validate_csg_instructions(
    instructions: &[Instruction],
) -> Result<(), CSGInstructionValidationError> {
    if instructions.is_empty() {
        return Err(CSGInstructionValidationError::EmptyInstructions);
    }

    let mut depth: usize = 0;

    for (i, inst) in instructions.iter().enumerate() {
        match inst {
            Instruction::PushPrimitive(_) => {
                depth += 1;
                if depth > MAX_RPN_STACK_DEPTH {
                    return Err(CSGInstructionValidationError::StackOverflow {
                        index: i,
                        max_depth: MAX_RPN_STACK_DEPTH,
                    });
                }
            }
            // 2 pop -> 1 push (net -1)
            Instruction::Union | Instruction::Intersection | Instruction::Difference => {
                if depth < 2 {
                    return Err(CSGInstructionValidationError::StackUnderflow {
                        index: i,
                        instruction: format!("{:?}", inst),
                    });
                }
                depth -= 1;
            }
            // 1 pop -> 1 push (net 0)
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
        return Err(CSGInstructionValidationError::StackNotExhausted { remaining: depth });
    }

    Ok(())
}

/// Reference RPN evaluator over a 64-bit primitive membership bitmask.
///
/// # Preconditions
/// - `validate_csg_instructions(instructions)` returns `Ok(())`.
/// - Every `Instruction::PushPrimitive(id)` satisfies `id < MAX_PRIMITIVES`.
#[inline(always)]
pub(crate) fn eval_rpn(instructions: &[Instruction], mask: u64) -> bool {
    let mut stack = 0u64;
    let mut top = 0u32;

    for &op in instructions {
        match op {
            Instruction::PushPrimitive(id) => {
                debug_assert!(id < MAX_PRIMITIVES);
                debug_assert!((top as usize) < MAX_RPN_STACK_DEPTH);
                let bit = (mask >> id) & 1;
                stack |= bit << top;
                top += 1;
            }
            Instruction::Union => {
                debug_assert!(top >= 2);
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a | b) << (top - 2);
                top -= 1;
            }
            Instruction::Intersection => {
                debug_assert!(top >= 2);
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a & b) << (top - 2);
                top -= 1;
            }
            Instruction::Difference => {
                debug_assert!(top >= 2);
                let b = (stack >> (top - 1)) & 1;
                let a = (stack >> (top - 2)) & 1;
                stack &= !(1 << (top - 1));
                stack &= !(1 << (top - 2));
                stack |= (a & !b) << (top - 2);
                top -= 1;
            }
            Instruction::Complement => {
                debug_assert!(top >= 1);
                let a = (stack >> (top - 1)) & 1;
                stack &= !(1 << (top - 1));
                stack |= (!a & 1) << (top - 1);
            }
        }
    }
    debug_assert_eq!(top, 1);
    (stack & 1) != 0
}

/// Abstract domain for compiling a CSG RPN program into a single masked bitmask check.
///
/// Representation invariant for `Conjunction { care, expected }`:
/// `(expected & !care) == 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbstractExpr {
    Conjunction { care: u64, expected: u64 },
    AlwaysFalse,
    General,
}

/// Result of compiling a single CSG RPN predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompiledPredicate<'a> {
    /// Unsatisfiable predicate: evaluates to `false` for all 64-bit masks.
    AlwaysFalse,
    /// Matches iff `(mask & care_mask) == expected_mask` (with `expected_mask & !care_mask == 0`).
    Conjunction { care_mask: u64, expected_mask: u64 },
    /// General RPN fallback.
    Rpn(&'a [Instruction]),
}

/// Compiles a CSG RPN instruction slice via abstract interpretation into a [`CompiledPredicate`].
///
/// Soundness: for every validated `instructions` and every `mask: u64`,
/// evaluating the returned predicate produces the same boolean as `eval_rpn(instructions, mask)`.
pub(crate) fn compile_csg(instructions: &[Instruction]) -> CompiledPredicate<'_> {
    let mut stack: Vec<AbstractExpr> = Vec::with_capacity(instructions.len());
    for &op in instructions {
        match op {
            Instruction::PushPrimitive(id) => {
                if id >= MAX_PRIMITIVES {
                    return CompiledPredicate::Rpn(instructions);
                }
                let bit = 1u64 << id;
                stack.push(AbstractExpr::Conjunction {
                    care: bit,
                    expected: bit,
                });
            }
            Instruction::Complement => {
                let Some(top) = stack.pop() else {
                    return CompiledPredicate::Rpn(instructions);
                };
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
                let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                    return CompiledPredicate::Rpn(instructions);
                };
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
                let (Some(b), Some(a)) = (stack.pop(), stack.pop()) else {
                    return CompiledPredicate::Rpn(instructions);
                };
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
                let (Some(_b), Some(_a)) = (stack.pop(), stack.pop()) else {
                    return CompiledPredicate::Rpn(instructions);
                };
                stack.push(AbstractExpr::General);
            }
        }
    }

    if stack.len() != 1 {
        return CompiledPredicate::Rpn(instructions);
    }

    match stack.pop().unwrap() {
        AbstractExpr::AlwaysFalse => CompiledPredicate::AlwaysFalse,
        AbstractExpr::Conjunction { care, expected } => CompiledPredicate::Conjunction {
            care_mask: care,
            expected_mask: expected,
        },
        AbstractExpr::General => CompiledPredicate::Rpn(instructions),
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

impl<'a> CompiledCell<'a> {
    #[inline(always)]
    fn matches(&self, mask: u64) -> Option<MaterialIndex> {
        match *self {
            Self::Conjunction {
                care_mask,
                expected_mask,
                material_id,
            } => ((mask & care_mask) == expected_mask).then_some(material_id),
            Self::Rpn {
                instructions,
                material_id,
            } => eval_rpn(instructions, mask).then_some(material_id),
        }
    }
}

fn try_compile_cell<'a>(cell: &'a Cell) -> Option<CompiledCell<'a>> {
    match compile_csg(&cell.csg.instructions) {
        CompiledPredicate::AlwaysFalse => None,
        CompiledPredicate::Conjunction {
            care_mask,
            expected_mask,
        } => Some(CompiledCell::Conjunction {
            care_mask,
            expected_mask,
            material_id: cell.material_id,
        }),
        CompiledPredicate::Rpn(instructions) => Some(CompiledCell::Rpn {
            instructions,
            material_id: cell.material_id,
        }),
    }
}

#[inline(always)]
fn cache_slot_index(mask: u64) -> usize {
    ((mask.wrapping_mul(CACHE_HASH_MULT)) >> 56) as usize
}

#[inline(always)]
fn decode_u16_material(v: u16) -> Option<MaterialIndex> {
    if v == NONE_MATERIAL_U16 {
        None
    } else {
        Some(v as MaterialIndex)
    }
}

/// Multi-backend evaluator mapping a 64-bit primitive membership bitmask to the first matching
/// cell's `MaterialIndex` (or `None` for vacuum).
pub(crate) enum CsgEvaluator<'a> {
    Empty,
    /// Inline truth-table lookup for `n_prims <= 6` (zero heap allocation, `NONE_MATERIAL_U16` = `None`).
    LutInline { table: [u16; 64] },
    /// Full truth-table lookup for `7 <= n_prims <= 12` (`NONE_MATERIAL_U16` = `None`).
    Lut { table: Vec<u16> },
    /// Flat conjunction-only cells (`(care_mask, expected_mask, material_id)`).
    CompiledConjunction { cells: Vec<(u64, u64, u16)> },
    /// General compiled cell predicates with direct-mapped mask cache in `KernelScratch`.
    Compiled { cells: Vec<CompiledCell<'a>> },
}

impl<'a> CsgEvaluator<'a> {
    fn fill_lut(cells: &'a [Cell], table: &mut [u16]) {
        let compiled: Vec<CompiledCell<'a>> = cells.iter().filter_map(try_compile_cell).collect();
        for (mask, slot) in table.iter_mut().enumerate() {
            let m = mask as u64;
            for cell in &compiled {
                if let Some(mat_id) = cell.matches(m) {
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

    /// Builds a compiled evaluator without truth-table precomputation (used in tests).
    #[cfg(test)]
    pub(crate) fn build_compiled_from_cells(cells: &'a [Cell]) -> Self {
        let compiled: Vec<CompiledCell<'a>> = cells.iter().filter_map(try_compile_cell).collect();
        Self::build_compiled_inner(compiled)
    }

    /// Builds the optimal backend for `cells`, `n_prims`, and `num_sources`.
    pub(crate) fn build_from_parts(cells: &'a [Cell], n_prims: usize, num_sources: usize) -> Self {
        if cells.is_empty() {
            return Self::Empty;
        }
        let ids_fit_u16 = cells.iter().all(|c| c.material_id < NONE_MATERIAL_U16 as usize);

        if n_prims <= 6 && ids_fit_u16 {
            let size = 1usize << n_prims;
            let mut table = [NONE_MATERIAL_U16; 64];
            Self::fill_lut(cells, &mut table[..size]);
            return Self::LutInline { table };
        }

        if n_prims <= 12 && num_sources >= (1usize << n_prims) && ids_fit_u16 {
            let size = 1usize << n_prims;
            let mut table = vec![NONE_MATERIAL_U16; size];
            Self::fill_lut(cells, &mut table);
            return Self::Lut { table };
        }

        let compiled: Vec<CompiledCell<'a>> = cells.iter().filter_map(try_compile_cell).collect();
        Self::build_compiled_inner(compiled)
    }

    #[inline(always)]
    pub(crate) fn needs_cache(&self) -> bool {
        matches!(
            self,
            Self::Compiled { .. } | Self::CompiledConjunction { .. }
        )
    }

    /// Evaluates the first matching cell's material for `mask`.
    ///
    /// # Preconditions
    /// - For `LutInline` / `Lut` built with `n_prims` primitives, `mask < (1u64 << n_prims)`
    ///   (i.e. all bits at index `>= n_prims` are zero).
    /// - `cache` satisfies the cache invariant: every slot `(k, v)` either has
    ///   `v == EMPTY_CACHE_SENTINEL` or encodes the exact evaluation result for `k`.
    #[inline(always)]
    pub(crate) fn eval_mask(
        &self,
        mask: u64,
        cache: &mut [(u64, u16); CSG_CACHE_LEN],
    ) -> Option<MaterialIndex> {
        match self {
            Self::Empty => None,
            Self::LutInline { table } => {
                debug_assert!((mask as usize) < 64);
                decode_u16_material(table[(mask as usize) & 63])
            }
            Self::Lut { table } => {
                debug_assert!((mask as usize) < table.len());
                decode_u16_material(table[mask as usize])
            }
            Self::CompiledConjunction { cells } => {
                let slot_idx = cache_slot_index(mask);
                let (cached_mask, cached_val) = cache[slot_idx];
                if cached_val != EMPTY_CACHE_SENTINEL && cached_mask == mask {
                    return decode_u16_material(cached_val);
                }

                let mut packed = NONE_MATERIAL_U16;
                for &(care_mask, expected_mask, material_id) in cells {
                    if (mask & care_mask) == expected_mask {
                        packed = material_id;
                        break;
                    }
                }
                cache[slot_idx] = (mask, packed);
                decode_u16_material(packed)
            }
            Self::Compiled { cells } => {
                let slot_idx = cache_slot_index(mask);
                let (cached_mask, cached_val) = cache[slot_idx];
                if cached_val != EMPTY_CACHE_SENTINEL && cached_mask == mask {
                    return decode_u16_material(cached_val);
                }

                let mut result = None;
                for cell in cells {
                    if let Some(mat_id) = cell.matches(mask) {
                        result = Some(mat_id);
                        break;
                    }
                }

                let packed = match result {
                    Some(m) if m < EMPTY_CACHE_SENTINEL as usize => m as u16,
                    None => NONE_MATERIAL_U16,
                    Some(_) => return result,
                };
                cache[slot_idx] = (mask, packed);
                result
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Instruction::*;
    use super::*;

    fn eval_cells_reference(cells: &[Cell], mask: u64) -> Option<MaterialIndex> {
        for cell in cells {
            if eval_rpn(&cell.csg.instructions, mask) {
                return Some(cell.material_id);
            }
        }
        None
    }

    fn eval_compiled_predicate(pred: &CompiledPredicate<'_>, mask: u64) -> bool {
        match *pred {
            CompiledPredicate::AlwaysFalse => false,
            CompiledPredicate::Conjunction {
                care_mask,
                expected_mask,
            } => (mask & care_mask) == expected_mask,
            CompiledPredicate::Rpn(instructions) => eval_rpn(instructions, mask),
        }
    }

    #[test]
    fn test_validate_single_primitive() {
        let instructions = vec![PushPrimitive(0)];
        assert_eq!(validate_csg_instructions(&instructions), Ok(()));
    }

    #[test]
    fn test_validate_empty() {
        assert_eq!(
            validate_csg_instructions(&[]),
            Err(CSGInstructionValidationError::EmptyInstructions)
        );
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
        let comp_underflow = vec![Complement];
        assert!(matches!(
            validate_csg_instructions(&comp_underflow),
            Err(CSGInstructionValidationError::StackUnderflow { index: 0, .. })
        ));
    }

    #[test]
    fn test_validate_stack_depth_limit() {
        // Depth 64 (right-nested union of 64 primitives): valid
        let mut ok_insts = vec![PushPrimitive(0); MAX_RPN_STACK_DEPTH];
        ok_insts.extend(std::iter::repeat_n(Union, MAX_RPN_STACK_DEPTH - 1));
        assert_eq!(validate_csg_instructions(&ok_insts), Ok(()));
        assert!(eval_rpn(&ok_insts, 1));
        assert!(!eval_rpn(&ok_insts, 0));

        // Depth 65: rejected with StackOverflow
        let mut bad_insts = vec![PushPrimitive(0); MAX_RPN_STACK_DEPTH + 1];
        bad_insts.extend(std::iter::repeat_n(Union, MAX_RPN_STACK_DEPTH));
        assert_eq!(
            validate_csg_instructions(&bad_insts),
            Err(CSGInstructionValidationError::StackOverflow {
                index: MAX_RPN_STACK_DEPTH,
                max_depth: MAX_RPN_STACK_DEPTH,
            })
        );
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

    #[test]
    fn test_compile_csg_soundness_exhaustive_4vars() {
        let exprs: Vec<Vec<Instruction>> = vec![
            // Single primitive & complement
            vec![PushPrimitive(0)],
            vec![PushPrimitive(0), Complement],
            vec![PushPrimitive(0), Complement, Complement],
            // Conjunctions & differences
            vec![PushPrimitive(0), PushPrimitive(1), Intersection],
            vec![PushPrimitive(0), PushPrimitive(1), Difference],
            vec![PushPrimitive(0), PushPrimitive(1), Complement, Difference],
            vec![
                PushPrimitive(0),
                PushPrimitive(1),
                Intersection,
                PushPrimitive(2),
                Difference,
                PushPrimitive(3),
                Complement,
                Intersection,
            ],
            // Contradictions (AlwaysFalse) and propagation through Intersection / Difference
            vec![
                PushPrimitive(0),
                PushPrimitive(0),
                Complement,
                Intersection,
            ],
            vec![PushPrimitive(0), PushPrimitive(0), Difference],
            vec![
                PushPrimitive(0),
                PushPrimitive(0),
                Difference,
                PushPrimitive(1),
                Intersection,
            ],
            vec![
                PushPrimitive(1),
                PushPrimitive(0),
                PushPrimitive(0),
                Difference,
                Difference,
            ],
            // Difference with multi-literal RHS -> falls back to Rpn
            vec![
                PushPrimitive(0),
                PushPrimitive(1),
                PushPrimitive(2),
                Intersection,
                Difference,
            ],
            // Complement of conjunction -> falls back to Rpn
            vec![
                PushPrimitive(0),
                PushPrimitive(1),
                Intersection,
                Complement,
            ],
            // Union -> falls back to Rpn
            vec![PushPrimitive(0), PushPrimitive(1), Union],
            vec![
                PushPrimitive(0),
                PushPrimitive(1),
                Union,
                PushPrimitive(2),
                Complement,
                Difference,
            ],
        ];

        for insts in &exprs {
            assert_eq!(validate_csg_instructions(insts), Ok(()));
            let compiled = compile_csg(insts);
            if let CompiledPredicate::Conjunction {
                care_mask,
                expected_mask,
            } = compiled
            {
                assert_eq!(expected_mask & !care_mask, 0, "invariant violated");
            }
            for mask in 0u64..16 {
                assert_eq!(
                    eval_compiled_predicate(&compiled, mask),
                    eval_rpn(insts, mask),
                    "mismatch for insts={insts:?}, mask={mask:#b}, compiled={compiled:?}"
                );
            }
        }

        // Verify contradiction compiles specifically to AlwaysFalse
        assert_eq!(
            compile_csg(&[PushPrimitive(0), PushPrimitive(0), Difference]),
            CompiledPredicate::AlwaysFalse
        );
    }

    #[test]
    fn test_evaluator_backends_and_cache_match_reference() {
        // 1. Conjunction-only cells (exercises LutInline, Lut, and CompiledConjunction)
        let conj_cells = vec![
            Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(0), PushPrimitive(0), Difference],
                },
                material_id: 99, // AlwaysFalse -> dropped
            },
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
                    instructions: vec![
                        PushPrimitive(2),
                        PushPrimitive(3),
                        Intersection,
                        PushPrimitive(4),
                        Difference,
                    ],
                },
                material_id: 2,
            },
        ];

        let lut_inline = CsgEvaluator::build_from_parts(&conj_cells, 5, 100);
        assert!(matches!(lut_inline, CsgEvaluator::LutInline { .. }));
        let lut_heap = CsgEvaluator::build_from_parts(&conj_cells, 7, 1000);
        assert!(matches!(lut_heap, CsgEvaluator::Lut { .. }));
        let compiled_conj = CsgEvaluator::build_compiled_from_cells(&conj_cells);
        assert!(matches!(
            compiled_conj,
            CsgEvaluator::CompiledConjunction { .. }
        ));

        let mut cache = [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN];
        for mask in 0u64..32 {
            let expected = eval_cells_reference(&conj_cells, mask);
            assert_eq!(lut_inline.eval_mask(mask, &mut cache), expected);
            assert_eq!(lut_heap.eval_mask(mask, &mut cache), expected);
            // Evaluate twice to exercise cache miss then cache hit
            assert_eq!(compiled_conj.eval_mask(mask, &mut cache), expected);
            assert_eq!(compiled_conj.eval_mask(mask, &mut cache), expected);
        }

        // 2. General cells including high material_id >= EMPTY_CACHE_SENTINEL (cache bypass)
        let mixed_cells = vec![
            Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(0), PushPrimitive(1), Union],
                },
                material_id: EMPTY_CACHE_SENTINEL as usize,
            },
            Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(2)],
                },
                material_id: NONE_MATERIAL_U16 as usize + 5,
            },
            Cell {
                csg: FlatCSG {
                    instructions: vec![PushPrimitive(3)],
                },
                material_id: 3,
            },
        ];

        let compiled_general = CsgEvaluator::build_from_parts(&mixed_cells, 4, 1000);
        assert!(matches!(compiled_general, CsgEvaluator::Compiled { .. }));

        let mut cache2 = [(0u64, EMPTY_CACHE_SENTINEL); CSG_CACHE_LEN];
        for mask in 0u64..16 {
            let expected = eval_cells_reference(&mixed_cells, mask);
            assert_eq!(compiled_general.eval_mask(mask, &mut cache2), expected);
            assert_eq!(compiled_general.eval_mask(mask, &mut cache2), expected);
        }
    }
}
