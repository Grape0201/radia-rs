//! Compact, flat statistics accumulators for hot-path SIMD dose-rate kernels.

/// Aggregated physical path-length statistics for a single material slot (or Vacuum).
#[derive(Clone, Copy, Debug)]
pub struct SegStats {
    pub segments: usize,
    pub phys_sum: f64,
    pub phys_min: f32,
    pub phys_max: f32,
}

impl Default for SegStats {
    #[inline]
    fn default() -> Self {
        Self {
            segments: 0,
            phys_sum: 0.0,
            phys_min: f32::INFINITY,
            phys_max: f32::NEG_INFINITY,
        }
    }
}

impl SegStats {
    #[inline(always)]
    pub fn record(&mut self, physical_thickness: f32) {
        self.segments += 1;
        self.phys_sum += physical_thickness as f64;
        self.phys_min = self.phys_min.min(physical_thickness);
        self.phys_max = self.phys_max.max(physical_thickness);
    }

    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        if other.segments == 0 {
            return;
        }
        self.segments += other.segments;
        self.phys_sum += other.phys_sum;
        self.phys_min = self.phys_min.min(other.phys_min);
        self.phys_max = self.phys_max.max(other.phys_max);
    }
}

/// Aggregated factor-free per-energy-group statistics.
///
/// Constant per-group factors (`intensity_by_group[ig]` and `conversion_factors[ig]`)
/// are factored out of the hot loop and applied once at report materialization time:
/// - `uncollided_flux = intensity_by_group[ig] * geo_att`
/// - `uncollided_dose = conversion_factors[ig] * intensity_by_group[ig] * geo_att`
/// - `total_dose      = conversion_factors[ig] * intensity_by_group[ig] * geo_tot`
#[derive(Clone, Copy, Debug)]
pub struct EnergyGroupStats {
    pub count: usize,
    pub geo_att_sum: f64,
    pub geo_att_min: f32,
    pub geo_att_max: f32,
    pub buildup_sum: f64,
    pub buildup_min: f32,
    pub buildup_max: f32,
    pub geo_tot_sum: f64,
    pub geo_tot_min: f32,
    pub geo_tot_max: f32,
}

impl Default for EnergyGroupStats {
    #[inline]
    fn default() -> Self {
        Self {
            count: 0,
            geo_att_sum: 0.0,
            geo_att_min: f32::INFINITY,
            geo_att_max: f32::NEG_INFINITY,
            buildup_sum: 0.0,
            buildup_min: f32::INFINITY,
            buildup_max: f32::NEG_INFINITY,
            geo_tot_sum: 0.0,
            geo_tot_min: f32::INFINITY,
            geo_tot_max: f32::NEG_INFINITY,
        }
    }
}

impl EnergyGroupStats {
    #[inline]
    pub fn merge_from(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        self.count += other.count;
        self.geo_att_sum += other.geo_att_sum;
        self.geo_att_min = self.geo_att_min.min(other.geo_att_min);
        self.geo_att_max = self.geo_att_max.max(other.geo_att_max);
        self.buildup_sum += other.buildup_sum;
        self.buildup_min = self.buildup_min.min(other.buildup_min);
        self.buildup_max = self.buildup_max.max(other.buildup_max);
        self.geo_tot_sum += other.geo_tot_sum;
        self.geo_tot_min = self.geo_tot_min.min(other.geo_tot_min);
        self.geo_tot_max = self.geo_tot_max.max(other.geo_tot_max);
    }
}

/// Pre-sized flat statistics accumulator for a single detector evaluation.
#[derive(Clone, Debug, Default)]
pub struct DetectorStats {
    /// Segment statistics indexed by material slot: `0` = Vacuum (`None`), `id + 1` = `Some(id)`.
    pub segs: Vec<SegStats>,
    /// Buildup material selection counts indexed by material slot: `0` = Vacuum, `id + 1` = `Some(id)`.
    pub buildup_freq: Vec<usize>,
    /// Per-energy-group statistics indexed by `group_index`.
    pub groups: Vec<EnergyGroupStats>,
}

impl DetectorStats {
    /// Creates a new accumulator pre-sized for `num_materials` materials and `num_groups` energy groups.
    pub fn new(num_materials: usize, num_groups: usize) -> Self {
        let mat_slots = num_materials + 1;
        Self {
            segs: vec![SegStats::default(); mat_slots],
            buildup_freq: vec![0; mat_slots],
            groups: vec![EnergyGroupStats::default(); num_groups],
        }
    }

    /// Resizes (if needed) and clears all accumulators without reallocating when capacity suffices.
    pub fn prepare(&mut self, num_materials: usize, num_groups: usize) {
        let mat_slots = num_materials + 1;
        self.segs.clear();
        self.segs.resize(mat_slots, SegStats::default());
        self.buildup_freq.clear();
        self.buildup_freq.resize(mat_slots, 0);
        self.groups.clear();
        self.groups.resize(num_groups, EnergyGroupStats::default());
    }

    /// Merges another `DetectorStats` into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        if self.segs.len() < other.segs.len() {
            self.segs.resize(other.segs.len(), SegStats::default());
        }
        for (dst, src) in self.segs.iter_mut().zip(&other.segs) {
            dst.merge_from(src);
        }

        if self.buildup_freq.len() < other.buildup_freq.len() {
            self.buildup_freq.resize(other.buildup_freq.len(), 0);
        }
        for (dst, &src) in self.buildup_freq.iter_mut().zip(&other.buildup_freq) {
            *dst += src;
        }

        if self.groups.len() < other.groups.len() {
            self.groups
                .resize(other.groups.len(), EnergyGroupStats::default());
        }
        for (dst, src) in self.groups.iter_mut().zip(&other.groups) {
            dst.merge_from(src);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detector_stats_merge_and_prepare() {
        let mut a = DetectorStats::new(2, 2);
        a.segs[0].record(5.0);
        a.segs[1].record(2.0);
        a.buildup_freq[1] += 3;
        a.groups[0] = EnergyGroupStats {
            count: 2,
            geo_att_sum: 3.0,
            geo_att_min: 1.0,
            geo_att_max: 2.0,
            buildup_sum: 4.0,
            buildup_min: 1.5,
            buildup_max: 2.5,
            geo_tot_sum: 6.5,
            geo_tot_min: 1.5,
            geo_tot_max: 5.0,
        };

        let mut b = DetectorStats::new(2, 2);
        b.segs[1].record(4.0);
        b.segs[2].record(1.0);
        b.buildup_freq[1] += 2;
        b.buildup_freq[2] += 1;
        b.groups[0] = EnergyGroupStats {
            count: 1,
            geo_att_sum: 0.5,
            geo_att_min: 0.5,
            geo_att_max: 0.5,
            buildup_sum: 3.0,
            buildup_min: 3.0,
            buildup_max: 3.0,
            geo_tot_sum: 1.5,
            geo_tot_min: 1.5,
            geo_tot_max: 1.5,
        };

        a.merge_from(&b);
        assert_eq!(a.segs[0].segments, 1);
        assert_eq!(a.segs[1].segments, 2);
        assert!((a.segs[1].phys_sum - 6.0).abs() < 1e-12);
        assert_eq!(a.segs[1].phys_min, 2.0);
        assert_eq!(a.segs[1].phys_max, 4.0);
        assert_eq!(a.segs[2].segments, 1);
        assert_eq!(a.buildup_freq, vec![0, 5, 1]);

        let g0 = &a.groups[0];
        assert_eq!(g0.count, 3);
        assert!((g0.geo_att_sum - 3.5).abs() < 1e-12);
        assert_eq!(g0.geo_att_min, 0.5);
        assert_eq!(g0.geo_att_max, 2.0);
        assert_eq!(g0.buildup_min, 1.5);
        assert_eq!(g0.buildup_max, 3.0);
        assert_eq!(g0.geo_tot_min, 1.5);
        assert_eq!(g0.geo_tot_max, 5.0);
        assert_eq!(a.groups[1].count, 0);

        a.prepare(1, 3);
        assert_eq!(a.segs.len(), 2);
        assert_eq!(a.segs[0].segments, 0);
        assert_eq!(a.segs[0].phys_min, f32::INFINITY);
        assert_eq!(a.buildup_freq, vec![0, 0]);
        assert_eq!(a.groups.len(), 3);
        assert_eq!(a.groups[0].count, 0);
    }

    #[test]
    fn test_stats_monoid_laws() {
        let mut a = SegStats::default();
        a.record(2.0);
        a.record(5.0);
        let mut b = SegStats::default();
        b.record(1.0);
        let mut c = SegStats::default();
        c.record(8.0);
        c.record(3.0);

        // Left & right identity
        let mut left_id = SegStats::default();
        left_id.merge_from(&a);
        assert_eq!(left_id.segments, a.segments);
        assert_eq!(left_id.phys_sum, a.phys_sum);
        assert_eq!(left_id.phys_min, a.phys_min);
        assert_eq!(left_id.phys_max, a.phys_max);

        let mut right_id = a;
        right_id.merge_from(&SegStats::default());
        assert_eq!(right_id.segments, a.segments);
        assert_eq!(right_id.phys_sum, a.phys_sum);
        assert_eq!(right_id.phys_min, a.phys_min);
        assert_eq!(right_id.phys_max, a.phys_max);

        // Associativity: (a ⊕ b) ⊕ c == a ⊕ (b ⊕ c)
        let mut ab_c = a;
        ab_c.merge_from(&b);
        ab_c.merge_from(&c);

        let mut bc = b;
        bc.merge_from(&c);
        let mut a_bc = a;
        a_bc.merge_from(&bc);

        assert_eq!(ab_c.segments, a_bc.segments);
        assert!((ab_c.phys_sum - a_bc.phys_sum).abs() < 1e-12);
        assert_eq!(ab_c.phys_min, a_bc.phys_min);
        assert_eq!(ab_c.phys_max, a_bc.phys_max);
    }
}
