//! Multi-layer buildup material selection state machine and optical-thickness comparator.
//!
//! Pure logic isolated from SIMD/threading for clarity and formal verification
//! (see `radia-core/docs/spec/03_kernel_and_stats.md`).

/// Sentinel `u32` representing vacuum (`None`) in packed buildup-material arrays.
pub(crate) const NONE_MAT: u32 = u32::MAX;

/// Streaming state machine that extracts the last two distinct contiguous material blocks
/// along a ray from source (`t = 0`) to detector (`t = 1`), ignoring vacuum (`None`) gaps.
///
/// Invariant:
/// - `last_mat == NONE_MAT` implies `prev_mat == NONE_MAT`.
/// - `prev_mat != NONE_MAT` implies `prev_mat != last_mat`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LastTwoBlocks {
    pub last_mat: u32,
    pub last_len: f32,
    pub prev_mat: u32,
    pub prev_len: f32,
}

impl Default for LastTwoBlocks {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl LastTwoBlocks {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            last_mat: NONE_MAT,
            last_len: 0.0,
            prev_mat: NONE_MAT,
            prev_len: 0.0,
        }
    }

    /// Feeds one non-vacuum material segment `(mat_id, seg_len)` in ray order.
    ///
    /// Consecutive segments with the same `mat_id` (even across ignored vacuum gaps)
    /// are merged into the current trailing block.
    #[inline(always)]
    pub(crate) fn push_material(&mut self, mat_id: u32, seg_len: f32) {
        debug_assert!(mat_id != NONE_MAT);
        if self.last_mat == mat_id {
            self.last_len += seg_len;
        } else {
            self.prev_mat = self.last_mat;
            self.prev_len = self.last_len;
            self.last_mat = mat_id;
            self.last_len = seg_len;
        }
    }
}

/// Selects the buildup material for energy group `ig` from the last two distinct contiguous
/// material blocks along a ray.
///
/// Rule:
/// 1. If the ray traversed no material (`last_mat == NONE_MAT`), return `NONE_MAT` (vacuum).
/// 2. Otherwise compare the optical thickness of the last block (`mu[last, ig] * last_len`)
///    with the preceding distinct block (`mu[prev, ig] * prev_len`).
/// 3. If `prev_ot > last_ot` (strictly greater), adopt `prev_mat`; otherwise adopt `last_mat`.
///
/// Note: Because both `last_len` and `prev_len` may be scaled by the same positive factor
/// (e.g. dimensionless `dt = length / ray_len` with `ray_len > 0`), the strict inequality
/// `prev_ot > last_ot` is scale-invariant.
#[inline(always)]
pub(crate) fn select_buildup_u32(
    last_mat: u32,
    last_len: f32,
    prev_mat: u32,
    prev_len: f32,
    mu_data: &[f32],
    num_groups: usize,
    ig: usize,
) -> u32 {
    if last_mat == NONE_MAT {
        return NONE_MAT;
    }
    if prev_mat != NONE_MAT {
        let last_ot = mu_data[last_mat as usize * num_groups + ig] * last_len;
        let prev_ot = mu_data[prev_mat as usize * num_groups + ig] * prev_len;
        if prev_ot > last_ot {
            return prev_mat;
        }
    }
    last_mat
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation: filter out vacuum, compress consecutive identical materials,
    /// and compare the last two blocks.
    fn reference_select_from_segments(
        segments: &[(Option<usize>, f32)],
        mu_data: &[f32],
        num_groups: usize,
        ig: usize,
    ) -> Option<usize> {
        let mut grouped: Vec<(usize, f32)> = Vec::new();
        for &(m_opt, len) in segments {
            if let Some(m) = m_opt {
                if let Some(last) = grouped.last_mut()
                    && last.0 == m
                {
                    last.1 += len;
                } else {
                    grouped.push((m, len));
                }
            }
        }
        let &(last_mat, last_len) = grouped.last()?;
        if grouped.len() >= 2 {
            let (prev_mat, prev_len) = grouped[grouped.len() - 2];
            let last_ot = mu_data[last_mat * num_groups + ig] * last_len;
            let prev_ot = mu_data[prev_mat * num_groups + ig] * prev_len;
            if prev_ot > last_ot {
                return Some(prev_mat);
            }
        }
        Some(last_mat)
    }

    #[test]
    fn test_select_buildup_basic_rules() {
        let mu_data = vec![1.0, 2.0];

        assert_eq!(select_buildup_u32(0, 10.0, NONE_MAT, 0.0, &mu_data, 1, 0), 0);
        assert_eq!(select_buildup_u32(1, 10.0, 0, 1.0, &mu_data, 1, 0), 1);
        assert_eq!(select_buildup_u32(1, 1.0, 0, 10.0, &mu_data, 1, 0), 0);
        // Tie breaks in favor of last_mat (strict `prev_ot > last_ot`)
        assert_eq!(select_buildup_u32(1, 5.0, 0, 10.0, &mu_data, 1, 0), 1);
        assert_eq!(
            select_buildup_u32(NONE_MAT, 0.0, NONE_MAT, 0.0, &mu_data, 1, 0),
            NONE_MAT
        );
    }

    #[test]
    fn test_last_two_blocks_matches_reference_and_scale_invariance() {
        let mu_data = vec![0.1, 0.5, 0.8, 0.2, 0.3, 0.3]; // 3 materials x 2 groups
        let sequences: &[&[(Option<usize>, f32)]] = &[
            &[],
            &[(None, 10.0)],
            &[(Some(0), 2.0), (None, 5.0), (Some(0), 3.0)],
            &[(Some(0), 5.0), (Some(1), 1.0)],
            &[(Some(0), 1.0), (Some(1), 4.0), (None, 2.0), (Some(2), 1.5)],
            &[
                (Some(0), 2.0),
                (Some(1), 1.0),
                (Some(0), 3.0),
                (None, 4.0),
                (Some(0), 2.0),
            ],
        ];

        let ray_len = 37.5f32;
        for &segs in sequences {
            let mut state_phys = LastTwoBlocks::new();
            let mut state_dt = LastTwoBlocks::new();
            for &(m_opt, len) in segs {
                if let Some(m) = m_opt {
                    state_phys.push_material(m as u32, len);
                    state_dt.push_material(m as u32, len / ray_len);
                }
            }

            // State invariants
            if state_phys.last_mat == NONE_MAT {
                assert_eq!(state_phys.prev_mat, NONE_MAT);
            } else if state_phys.prev_mat != NONE_MAT {
                assert_ne!(state_phys.prev_mat, state_phys.last_mat);
            }

            for ig in 0..2 {
                let expected = reference_select_from_segments(segs, &mu_data, 2, ig);
                let got_phys = select_buildup_u32(
                    state_phys.last_mat,
                    state_phys.last_len,
                    state_phys.prev_mat,
                    state_phys.prev_len,
                    &mu_data,
                    2,
                    ig,
                );
                let got_dt = select_buildup_u32(
                    state_dt.last_mat,
                    state_dt.last_len,
                    state_dt.prev_mat,
                    state_dt.prev_len,
                    &mu_data,
                    2,
                    ig,
                );
                let expected_u32 = expected.map_or(NONE_MAT, |m| m as u32);
                assert_eq!(got_phys, expected_u32);
                assert_eq!(got_dt, expected_u32);
            }
        }
    }
}
