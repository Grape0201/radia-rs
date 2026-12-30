use crate::buildup::{BuildupModel, BuildupProvider, BuildupProviderError};
use crate::constants::{O_EPSILON, T_EPSILON};
use crate::mass_attenuation::{
    GroupIndex, MassAttenuationProvider, MassAttenuationProviderError, MaterialIndex,
    MaterialRegistry,
};
use crate::simd_math::{
    F32x4, F32x8, exp_f32x4, exp_f32x8, exp_neg_and_pos_f32x4, exp_neg_f32x4, exp_neg_f32x8,
    pow_f32x4,
};

use std::collections::HashMap;

const LUT_BINS: usize = 256;
const LUT_MAX_U: f32 = 8.0; // covers ot in [0, 64.0]
const LUT_SCALE: f32 = (LUT_BINS as f32) / LUT_MAX_U; // 32.0
const LUT_DU: f32 = LUT_MAX_U / (LUT_BINS as f32); // 1.0 / 32.0
const LUT_MAX_REL_ERR: f32 = 2.5e-6;

/// Verified piecewise-cubic lookup table for `ln(B(ot))` over `u = sqrt(ot)`.
///
/// Tabulating `ln(B(ot))` keeps the curve smooth even when `B(ot)` grows rapidly,
/// guarantees uniform relative accuracy (`|ΔB/B| ≈ |Δln(B)| < 2e-6`), and allows
/// the fast path to fuse attenuation and buildup into a single `exp(ln(B(ot)) - ot)`.
#[derive(Clone, Debug)]
pub(crate) struct BuildupCubicLut {
    coeffs: Box<[[f32; 4]; LUT_BINS]>,
    ln_b_at_zero: f32,
    b_at_zero: f32,
    min_valid_ot: f32,
    max_valid_ot: f32,
}

fn eval_model_f64(model: &BuildupModel, x: f64) -> Option<f64> {
    let val = match model {
        BuildupModel::Constant(v) => *v as f64,
        BuildupModel::Taylor { a, alpha1, alpha2 } => {
            let a = *a as f64;
            let a1 = *alpha1 as f64;
            let a2 = *alpha2 as f64;
            a * (-a1 * x).exp() + (1.0 - a) * (-a2 * x).exp()
        }
        BuildupModel::Berger { c, d } => 1.0 + (*c as f64) * x * ((*d as f64) * x).exp(),
        BuildupModel::GeometricProgression { a, b, c, d, xk } => {
            if x <= O_EPSILON as f64 {
                return Some(1.0);
            }
            let a = *a as f64;
            let b = *b as f64;
            let c = *c as f64;
            let d = *d as f64;
            let xk = *xk as f64;
            let k_x = if (xk - 1.0).abs() < T_EPSILON as f64 {
                c * x.powf(a) + d * x.exp() + b
            } else {
                c * x.powf(a) + d * (((x / xk).tanh() - 1.0) / (1.0 - xk)) * x.exp()
            };
            if !k_x.is_finite() || k_x <= 0.0 {
                return None;
            }
            if (k_x - 1.0).abs() < 1e-9 {
                1.0 + (b - 1.0) * x
            } else {
                1.0 + (b - 1.0) * (k_x.powf(x) - 1.0) / (k_x - 1.0)
            }
        }
        BuildupModel::Table { .. } => model.calculate(x as f32) as f64,
    };
    if val.is_finite() && val > 0.0 {
        Some(val)
    } else {
        None
    }
}

impl BuildupCubicLut {
    fn build(model: &BuildupModel) -> Option<Self> {
        // Constants are handled directly without a table.
        if matches!(model, BuildupModel::Constant(_)) {
            return None;
        }
        let b_at_zero = model.calculate(0.0);
        if !b_at_zero.is_finite() || b_at_zero <= 0.0 {
            return None;
        }
        let ln_b_at_zero = b_at_zero.ln();

        // 4 Chebyshev nodes on [-1, 1] mapped to [0, 1].
        let mut nodes_t = [0.0f64; 4];
        let mut cos_table = [[0.0f64; 4]; 4];
        for k in 0..4 {
            let theta = (2 * k + 1) as f64 * std::f64::consts::FRAC_PI_8;
            let z = theta.cos();
            nodes_t[k] = 0.5 * (1.0 + z);
            for j in 0..4 {
                cos_table[j][k] = (j as f64 * theta).cos();
            }
        }

        let mut coeffs = Box::new([[0.0f32; 4]; LUT_BINS]);
        let mut valid = [false; LUT_BINS];
        let du = LUT_DU as f64;

        for i in 0..LUT_BINS {
            let u0 = i as f64 * du;
            let mut y = [0.0f64; 4];
            let mut ok = true;
            for k in 0..4 {
                let u = u0 + nodes_t[k] * du;
                let ot = u * u;
                let Some(val) = eval_model_f64(model, ot) else {
                    ok = false;
                    break;
                };
                if !model.calculate(ot as f32).is_finite() {
                    ok = false;
                    break;
                }
                y[k] = val.ln();
            }
            if !ok {
                continue;
            }

            // Chebyshev coefficients a_j on s in [-1, 1]
            let mut a = [0.0f64; 4];
            for j in 0..4 {
                let mut sum = 0.0f64;
                for k in 0..4 {
                    sum += y[k] * cos_table[j][k];
                }
                a[j] = if j == 0 { 0.25 * sum } else { 0.5 * sum };
            }

            // Convert a0*T0(s) + a1*T1(s) + a2*T2(s) + a3*T3(s) -> p0 + p1*s + p2*s^2 + p3*s^3
            let p0 = a[0] - a[2];
            let p1 = a[1] - 3.0 * a[3];
            let p2 = 2.0 * a[2];
            let p3 = 4.0 * a[3];

            // Substitute s = 2t - 1 -> c0 + c1*t + c2*t^2 + c3*t^3
            let c0 = (p0 - p1 + p2 - p3) as f32;
            let c1 = (2.0 * p1 - 4.0 * p2 + 6.0 * p3) as f32;
            let c2 = (4.0 * p2 - 12.0 * p3) as f32;
            let c3 = (8.0 * p3) as f32;
            if !(c0.is_finite() && c1.is_finite() && c2.is_finite() && c3.is_finite()) {
                continue;
            }

            // Verify accuracy across 7 interior/boundary sample points in this bin.
            // Because we tabulate ln(B), |Δln(B)| <= 2e-6 implies |ΔB/B| <= 2e-6.
            const SAMPLES: [f64; 7] = [0.0, 0.08, 0.25, 0.5, 0.75, 0.92, 1.0];
            for &ts in &SAMPLES {
                let u = u0 + ts * du;
                let ot = u * u;
                if ot <= O_EPSILON as f64 {
                    continue;
                }
                let Some(exact_b) = eval_model_f64(model, ot) else {
                    ok = false;
                    break;
                };
                if !model.calculate(ot as f32).is_finite() {
                    ok = false;
                    break;
                }
                let exact_ln = exact_b.ln();
                let tf = ts as f32;
                let pred_ln = (((c3 * tf + c2) * tf + c1) * tf + c0) as f64;
                if !pred_ln.is_finite() || (pred_ln - exact_ln).abs() > LUT_MAX_REL_ERR as f64 {
                    ok = false;
                    break;
                }
            }

            if ok {
                coeffs[i] = [c0, c1, c2, c3];
                valid[i] = true;
            }
        }

        // Find the largest contiguous valid range starting from bin 0 or bin 1.
        let start = if valid[0] {
            0
        } else if valid[1] {
            1
        } else {
            return None;
        };
        let mut end = start;
        while end < LUT_BINS && valid[end] {
            end += 1;
        }
        // Require at least 8 bins to be worthwhile.
        if end - start < 8 {
            return None;
        }

        let min_valid_ot = if start == 0 {
            0.0
        } else {
            let u_min = start as f32 * LUT_DU;
            u_min * u_min
        };
        let u_max = (end as f32 * LUT_DU - 1e-5).max(0.0);
        let max_valid_ot = u_max * u_max;

        Some(Self {
            coeffs,
            ln_b_at_zero,
            b_at_zero,
            min_valid_ot,
            max_valid_ot,
        })
    }

    /// Evaluates `ln(B(ot))` across 4 lanes if all lanes lie within the verified LUT range.
    #[inline(always)]
    fn eval_ln_x4(&self, ot: F32x4) -> Option<F32x4> {
        let o_eps = F32x4::splat(O_EPSILON);
        let is_zero = ot.cmp_le(o_eps);
        let in_range = ot
            .cmp_ge(F32x4::splat(self.min_valid_ot))
            .and(ot.cmp_lt(F32x4::splat(self.max_valid_ot)));
        if !is_zero.or(in_range).all() {
            return None;
        }

        let ot_safe = ot.max(F32x4::splat(0.0));
        let scaled = ot_safe.sqrt().mul(F32x4::splat(LUT_SCALE));
        let (idx, idx_f) = scaled.floor_u32_and_f32();
        let t = scaled.sub(idx_f);

        let r0 = F32x4::from_array(self.coeffs[(idx[0] as usize) & (LUT_BINS - 1)]);
        let r1 = F32x4::from_array(self.coeffs[(idx[1] as usize) & (LUT_BINS - 1)]);
        let r2 = F32x4::from_array(self.coeffs[(idx[2] as usize) & (LUT_BINS - 1)]);
        let r3 = F32x4::from_array(self.coeffs[(idx[3] as usize) & (LUT_BINS - 1)]);
        let (c0, c1, c2, c3) = F32x4::transpose4(r0, r1, r2, r3);

        let t2 = t.mul(t);
        let lo = c1.mul_add(t, c0);
        let hi = c3.mul_add(t, c2);
        let ln_b = hi.mul_add(t2, lo);
        Some(F32x4::select(
            is_zero,
            F32x4::splat(self.ln_b_at_zero),
            ln_b,
        ))
    }
}

/// Error type for MaterialPhysicsTable operations
#[derive(thiserror::Error, Debug)]
pub enum MaterialPhysicsError {
    #[error("Material '{0}' not found in registry")]
    MaterialDataNotInRegistry(String),

    #[error(transparent)]
    MassAttenuation(#[from] MassAttenuationProviderError),

    #[error(transparent)]
    Buildup(#[from] BuildupProviderError),
}

/// Compact, precomputed buildup representation for fast scalar/SIMD evaluation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PreparedBuildup {
    Constant(f32),
    Taylor {
        a: f32,
        one_minus_a: f32,
        neg_alpha1: f32,
        neg_alpha2: f32,
    },
    Berger {
        c: f32,
        d: f32,
    },
    Gp {
        a: f32,
        b: f32,
        b_minus_1: f32,
        c: f32,
        d: f32,
        inv_xk: f32,
        d_over_one_minus_xk: f32,
        neg2_inv_xk: f32,
        neg2_d_over_one_minus_xk: f32,
        xk_near_one: bool,
        use_exp_tanh_identity: bool,
    },
    Table(usize),
}

impl PreparedBuildup {
    fn from_model(model: &BuildupModel, index: usize) -> Self {
        match *model {
            BuildupModel::Constant(v) => Self::Constant(v),
            BuildupModel::Taylor { a, alpha1, alpha2 } => Self::Taylor {
                a,
                one_minus_a: 1.0 - a,
                neg_alpha1: -alpha1,
                neg_alpha2: -alpha2,
            },
            BuildupModel::Berger { c, d } => Self::Berger { c, d },
            BuildupModel::GeometricProgression { a, b, c, d, xk } => {
                let xk_near_one = (xk - 1.0).abs() < T_EPSILON;
                let inv_xk = if xk_near_one || xk == 0.0 {
                    0.0
                } else {
                    1.0 / xk
                };
                let d_over_one_minus_xk = if xk_near_one { 0.0 } else { d / (1.0 - xk) };
                let use_exp_tanh_identity = !xk_near_one && xk > 0.0;
                Self::Gp {
                    a,
                    b,
                    b_minus_1: b - 1.0,
                    c,
                    d,
                    inv_xk,
                    d_over_one_minus_xk,
                    neg2_inv_xk: if use_exp_tanh_identity {
                        -2.0 * inv_xk
                    } else {
                        0.0
                    },
                    neg2_d_over_one_minus_xk: if use_exp_tanh_identity {
                        -2.0 * d_over_one_minus_xk
                    } else {
                        0.0
                    },
                    xk_near_one,
                    use_exp_tanh_identity,
                }
            }
            BuildupModel::Table { .. } => Self::Table(index),
        }
    }
}

/// A unified table for looking up both macroscopic cross sections (mu) and buildup factor models.
/// This ensures consistent indexing for both physical properties.
#[derive(Clone, Debug)]
pub struct MaterialPhysicsTable {
    /// Macroscopic cross sections [cm^-1] stored in (material_index, group_index) order.
    mu_data: Vec<f32>,
    /// Buildup factor models stored in (material_index, group_index) order.
    buildup_models: Vec<BuildupModel>,
    /// Compact precomputed buildup models for hot-path SIMD/scalar evaluation.
    prepared_buildup: Vec<PreparedBuildup>,
    /// Verified piecewise-cubic LUTs indexed by `(material_index * num_groups + group_index)`.
    buildup_luts: Vec<Option<BuildupCubicLut>>,
    /// True iff every buildup entry is `Constant(1.0)`.
    all_buildup_constant_one: bool,
    num_materials: usize,
    num_groups: usize,
}

impl MaterialPhysicsTable {
    fn build_prepared(
        buildup_models: &[BuildupModel],
    ) -> (Vec<PreparedBuildup>, Vec<Option<BuildupCubicLut>>, bool) {
        let mut prepared = Vec::with_capacity(buildup_models.len());
        let mut luts = Vec::with_capacity(buildup_models.len());
        let mut all_one = true;
        for (i, m) in buildup_models.iter().enumerate() {
            if !matches!(m, BuildupModel::Constant(v) if *v == 1.0) {
                all_one = false;
            }
            prepared.push(PreparedBuildup::from_model(m, i));
            luts.push(BuildupCubicLut::build(m));
        }
        (prepared, luts, all_one)
    }

    /// Generates a physics table by pre-calculating linear attenuation coefficients
    /// and buildup models for the given materials and energy groups.
    pub fn generate(
        material_names: &[String],
        buildup_alias_map: &HashMap<String, String>,
        registry: &MaterialRegistry,
        energy_groups: &[f32],
        mu_provider: &impl MassAttenuationProvider,
        buildup_provider: &impl BuildupProvider<BuildupModel>,
    ) -> Result<Self, MaterialPhysicsError> {
        let num_materials = material_names.len();
        let num_groups = energy_groups.len();

        let mut mu_data = Vec::with_capacity(num_materials * num_groups);
        let mut buildup_models = Vec::with_capacity(num_materials * num_groups);

        for name in material_names {
            let buildup_source = buildup_alias_map
                .get(name)
                .ok_or_else(|| BuildupProviderError::MaterialNotFound(name.clone()))?;

            let mat = registry
                .get_material(name)
                .ok_or_else(|| MaterialPhysicsError::MaterialDataNotInRegistry(name.into()))?;

            // 1. Calculate macroscopic cross sections (mu)
            for &energy in energy_groups {
                let mut mu = 0.0;
                for (&z, &fraction) in &mat.composition {
                    let mass_att = mu_provider.get_mass_attenuation(z, energy)?;
                    mu += mass_att * fraction * mat.density;
                }
                mu_data.push(mu);
            }

            // 2. Interpolate buildup models
            for &energy in energy_groups {
                let model = if buildup_source.eq_ignore_ascii_case("none") {
                    BuildupModel::Constant(1.0)
                } else {
                    buildup_provider.get_model(buildup_source, energy)?
                };
                buildup_models.push(model);
            }
        }

        let (prepared_buildup, buildup_luts, all_buildup_constant_one) =
            Self::build_prepared(&buildup_models);

        Ok(Self {
            mu_data,
            buildup_models,
            prepared_buildup,
            buildup_luts,
            all_buildup_constant_one,
            num_materials,
            num_groups,
        })
    }

    #[inline(always)]
    pub fn num_materials(&self) -> usize {
        self.num_materials
    }

    #[inline(always)]
    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    #[inline(always)]
    pub(crate) fn all_buildup_constant_one(&self) -> bool {
        self.all_buildup_constant_one
    }

    /// Calculates the buildup factor in O(1) time.
    #[inline(always)]
    pub fn get_buildup(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        optical_thickness: f32,
    ) -> f32 {
        debug_assert!(material_index < self.num_materials);
        debug_assert!(group_index < self.num_groups);
        let idx = material_index * self.num_groups + group_index;
        match self.prepared_buildup[idx] {
            PreparedBuildup::Constant(v) => v,
            PreparedBuildup::Taylor {
                a,
                one_minus_a,
                neg_alpha1,
                neg_alpha2,
            } => {
                let x = optical_thickness;
                a * (neg_alpha1 * x).exp() + one_minus_a * (neg_alpha2 * x).exp()
            }
            PreparedBuildup::Berger { c, d } => {
                let x = optical_thickness;
                1.0 + c * x * (d * x).exp()
            }
            PreparedBuildup::Gp {
                a,
                b,
                b_minus_1,
                c,
                d,
                inv_xk,
                d_over_one_minus_xk,
                xk_near_one,
                ..
            } => {
                let x = optical_thickness;
                if x <= O_EPSILON {
                    return 1.0;
                }
                let k_x = if xk_near_one {
                    c * x.powf(a) + d * x.exp() + b
                } else {
                    c * x.powf(a) + d_over_one_minus_xk * ((x * inv_xk).tanh() - 1.0) * x.exp()
                };
                if (k_x - 1.0).abs() < T_EPSILON {
                    1.0 + b_minus_1 * x
                } else {
                    1.0 + b_minus_1 * (k_x.powf(x) - 1.0) / (k_x - 1.0)
                }
            }
            PreparedBuildup::Table(i) => self.buildup_models[i].calculate(optical_thickness),
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_att_and_buildup_x4_fallback(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x4,
    ) -> (F32x4, F32x4) {
        let ots = ot.to_array();
        let mut att = [0.0f32; 4];
        let mut b = [0.0f32; 4];
        for k in 0..4 {
            att[k] = (-ots[k]).exp();
            b[k] = self.get_buildup(material_index, group_index, ots[k]);
        }
        (F32x4::from_array(att), F32x4::from_array(b))
    }

    /// Evaluates `(exp(-ot), B(ot))` across 4 lanes in a single pass.
    /// Uses the verified piecewise-cubic LUT on the hot path, falling back to exact SIMD/scalar evaluation
    /// for out-of-range optical thicknesses or models without a LUT.
    #[inline(always)]
    pub(crate) fn eval_att_and_buildup_x4(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x4,
    ) -> (F32x4, F32x4) {
        debug_assert!(material_index < self.num_materials);
        debug_assert!(group_index < self.num_groups);
        let idx = material_index * self.num_groups + group_index;

        if let Some(lut) = &self.buildup_luts[idx]
            && let Some(ln_b) = lut.eval_ln_x4(ot)
        {
            let is_zero = ot.cmp_le(F32x4::splat(O_EPSILON));
            let b = F32x4::select(is_zero, F32x4::splat(lut.b_at_zero), exp_f32x4(ln_b));
            return (exp_neg_f32x4(ot), b);
        }
        if let PreparedBuildup::Constant(v) = self.prepared_buildup[idx] {
            return (exp_neg_f32x4(ot), F32x4::splat(v));
        }

        self.eval_att_and_buildup_x4_exact(material_index, group_index, idx, ot)
    }

    /// Evaluates `(exp(-ot), B(ot))` across 8 lanes in lockstep for high SIMD ILP.
    #[inline(always)]
    pub(crate) fn eval_att_and_buildup_x8(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x8,
    ) -> (F32x8, F32x8) {
        debug_assert!(material_index < self.num_materials);
        debug_assert!(group_index < self.num_groups);
        let idx = material_index * self.num_groups + group_index;

        if let Some(lut) = &self.buildup_luts[idx]
            && let (Some(ln_b0), Some(ln_b1)) = (lut.eval_ln_x4(ot.0), lut.eval_ln_x4(ot.1))
        {
            let o_eps = F32x4::splat(O_EPSILON);
            let b_zero = F32x4::splat(lut.b_at_zero);
            let att = exp_neg_f32x8(ot);
            let eb = exp_f32x8(F32x8(ln_b0, ln_b1));
            let b0 = F32x4::select(ot.0.cmp_le(o_eps), b_zero, eb.0);
            let b1 = F32x4::select(ot.1.cmp_le(o_eps), b_zero, eb.1);
            return (att, F32x8(b0, b1));
        }
        if let PreparedBuildup::Constant(v) = self.prepared_buildup[idx] {
            return (exp_neg_f32x8(ot), F32x8::splat(v));
        }
        let (a0, b0) = self.eval_att_and_buildup_x4(material_index, group_index, ot.0);
        let (a1, b1) = self.eval_att_and_buildup_x4(material_index, group_index, ot.1);
        (F32x8(a0, a1), F32x8(b0, b1))
    }

    #[cold]
    #[inline(never)]
    fn eval_att_and_buildup_x4_exact(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        idx: usize,
        ot: F32x4,
    ) -> (F32x4, F32x4) {
        match self.prepared_buildup[idx] {
            PreparedBuildup::Constant(v) => (exp_f32x4(ot.neg()), F32x4::splat(v)),
            PreparedBuildup::Taylor {
                a,
                one_minus_a,
                neg_alpha1,
                neg_alpha2,
            } => {
                let exp_neg_ot = exp_f32x4(ot.neg());
                let t1 = exp_f32x4(ot.mul(F32x4::splat(neg_alpha1)));
                let t2 = exp_f32x4(ot.mul(F32x4::splat(neg_alpha2)));
                let b = t1.mul_add(F32x4::splat(a), t2.mul(F32x4::splat(one_minus_a)));
                (exp_neg_ot, b)
            }
            PreparedBuildup::Berger { c, d } => {
                let exp_neg_ot = exp_f32x4(ot.neg());
                let e = exp_f32x4(ot.mul(F32x4::splat(d)));
                let b = ot.mul(F32x4::splat(c)).mul_add(e, F32x4::splat(1.0));
                (exp_neg_ot, b)
            }
            PreparedBuildup::Gp {
                a,
                b,
                b_minus_1,
                c,
                d,
                inv_xk,
                d_over_one_minus_xk,
                neg2_inv_xk,
                neg2_d_over_one_minus_xk,
                xk_near_one,
                use_exp_tanh_identity,
            } => {
                let zero = F32x4::splat(0.0);
                let one = F32x4::splat(1.0);
                let o_eps = F32x4::splat(O_EPSILON);
                let t_eps = F32x4::splat(T_EPSILON);

                if ot.cmp_gt(F32x4::splat(80.0)).any() || ot.cmp_lt(zero).any() {
                    return self.eval_att_and_buildup_x4_fallback(material_index, group_index, ot);
                }

                let ot_safe = ot.max(o_eps);
                let x_pow_a = pow_f32x4(ot_safe, F32x4::splat(a));
                let (exp_neg_ot, exp_pos_ot) = exp_neg_and_pos_f32x4(ot);

                let k_x = if xk_near_one {
                    F32x4::splat(c)
                        .mul_add(x_pow_a, F32x4::splat(d).mul_add(exp_pos_ot, F32x4::splat(b)))
                } else if use_exp_tanh_identity {
                    let e2 = exp_f32x4(ot.mul(F32x4::splat(neg2_inv_xk)));
                    let term = e2
                        .mul(F32x4::splat(neg2_d_over_one_minus_xk))
                        .div(one.add(e2));
                    term.mul_add(exp_pos_ot, F32x4::splat(c).mul(x_pow_a))
                } else {
                    let e2 = exp_f32x4(ot.mul(F32x4::splat(-2.0 * inv_xk)));
                    let th = e2.sub(one).div(e2.add(one));
                    let term = th.sub(one).mul(F32x4::splat(d_over_one_minus_xk));
                    term.mul_add(exp_pos_ot, F32x4::splat(c).mul(x_pow_a))
                };

                if k_x.cmp_le(zero).any() {
                    return self.eval_att_and_buildup_x4_fallback(material_index, group_index, ot);
                }

                let km1 = k_x.sub(one);
                let k_near_1 = km1.abs().cmp_lt(t_eps);
                let bm1 = F32x4::splat(b_minus_1);
                let b_linear = bm1.mul_add(ot, one);
                let denom = F32x4::select(k_near_1, one, km1);
                let k_pow_x = pow_f32x4(k_x, ot);
                let b_gp = bm1.mul(k_pow_x.sub(one)).div(denom).add(one);
                let buildup = F32x4::select(
                    ot.cmp_le(o_eps),
                    one,
                    F32x4::select(k_near_1, b_linear, b_gp),
                );
                (exp_neg_ot, buildup)
            }
            PreparedBuildup::Table(_) => {
                self.eval_att_and_buildup_x4_fallback(material_index, group_index, ot)
            }
        }
    }

    /// Evaluates `exp(-ot) * B(ot)` across 4 lanes using the verified `ln(B)` cubic LUT
    /// fused into a single `exp(ln(B(ot)) - ot)` call on the hot path.
    #[inline(always)]
    pub(crate) fn eval_attenuated_buildup_x4(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x4,
    ) -> F32x4 {
        let idx = material_index * self.num_groups + group_index;
        if let Some(lut) = &self.buildup_luts[idx]
            && let Some(ln_b) = lut.eval_ln_x4(ot)
        {
            return exp_f32x4(ln_b.sub(ot));
        }
        if let PreparedBuildup::Constant(v) = self.prepared_buildup[idx] {
            let exp_neg_ot = exp_neg_f32x4(ot);
            return if v == 1.0 {
                exp_neg_ot
            } else {
                exp_neg_ot.mul(F32x4::splat(v))
            };
        }
        let (att, b) = self.eval_att_and_buildup_x4_exact(material_index, group_index, idx, ot);
        att.mul(b)
    }

    /// Evaluates `exp(-ot) * B(ot)` across 8 lanes in lockstep for high SIMD ILP.
    #[inline(always)]
    pub(crate) fn eval_attenuated_buildup_x8(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x8,
    ) -> F32x8 {
        let idx = material_index * self.num_groups + group_index;
        if let Some(lut) = &self.buildup_luts[idx]
            && let (Some(ln_b0), Some(ln_b1)) = (lut.eval_ln_x4(ot.0), lut.eval_ln_x4(ot.1))
        {
            return exp_f32x8(F32x8(ln_b0, ln_b1).sub(ot));
        }
        if let PreparedBuildup::Constant(v) = self.prepared_buildup[idx] {
            let exp_neg_ot = exp_neg_f32x8(ot);
            return if v == 1.0 {
                exp_neg_ot
            } else {
                exp_neg_ot.mul(F32x8::splat(v))
            };
        }
        F32x8(
            self.eval_attenuated_buildup_x4(material_index, group_index, ot.0),
            self.eval_attenuated_buildup_x4(material_index, group_index, ot.1),
        )
    }

    /// Returns the raw linear attenuation coefficient data.
    #[inline(always)]
    pub fn get_mu_data(&self) -> &[f32] {
        &self.mu_data
    }

    /// Access the buildup model directly for a specific material and energy group.
    pub fn get_buildup_model(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
    ) -> &BuildupModel {
        debug_assert!(material_index < self.num_materials);
        debug_assert!(group_index < self.num_groups);
        &self.buildup_models[material_index * self.num_groups + group_index]
    }

    #[cfg(test)]
    pub(crate) fn generate_for_test(
        mu_data: Vec<f32>,
        buildup_models: Vec<BuildupModel>,
        num_materials: usize,
        num_groups: usize,
    ) -> Self {
        let (prepared_buildup, buildup_luts, all_buildup_constant_one) =
            Self::build_prepared(&buildup_models);
        Self {
            mu_data,
            buildup_models,
            prepared_buildup,
            buildup_luts,
            all_buildup_constant_one,
            num_materials,
            num_groups,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buildup::{BuildupModel, GPBuildupProvider, GPParams};
    use crate::mass_attenuation::MaterialDef;

    #[test]
    fn test_gp_interpolation() {
        let mut provider = GPBuildupProvider::new();
        let dummy_data = vec![
            GPParams {
                energy_mev: 0.5,
                a: 0.1,
                b: 2.0,
                c: 0.5,
                d: 0.05,
                xk: 14.0,
            },
            GPParams {
                energy_mev: 1.0,
                a: 0.12,
                b: 2.1,
                c: 0.53,
                d: 0.04,
                xk: 14.4,
            },
            GPParams {
                energy_mev: 10.0,
                a: 0.2,
                b: 1.3,
                c: 0.9,
                d: 0.01,
                xk: 13.5,
            },
        ];
        provider.insert_data("DummyMaterial".to_string(), dummy_data.clone());
        provider.insert_data("DummyMaterial".to_string(), dummy_data);

        // Exact match
        let model_1mev = provider.interpolate("DummyMaterial", 1.0).unwrap();
        if let BuildupModel::GeometricProgression { a, .. } = model_1mev {
            assert!((a - 0.12).abs() < 1e-5);
        } else {
            panic!("Expected GP model");
        }

        // Interpolated (e.g. at 1.414 MeV)
        let model_interp = provider.interpolate("DummyMaterial", 1.414).unwrap();
        if let BuildupModel::GeometricProgression { a, .. } = model_interp {
            // Should be between 1.0 MeV (a=0.12) and 10.0 MeV (a=0.2)
            assert!(a > 0.12 && a < 0.2);
        } else {
            panic!("Expected GP model");
        }

        // Out of range (Extrapolation) should now be an error
        let err_low = provider.interpolate("DummyMaterial", 0.1);
        assert!(matches!(
            err_low,
            Err(BuildupProviderError::EnergyTooLow { .. })
        ));

        let err_high = provider.interpolate("DummyMaterial", 20.0);
        assert!(matches!(
            err_high,
            Err(BuildupProviderError::EnergyTooHigh { .. })
        ));

        let mut registry = MaterialRegistry::new();
        let mut dummy_composition = std::collections::HashMap::new();
        dummy_composition.insert(1, 1.0);
        let dummy_mat = MaterialDef::new(dummy_composition, 1.0);
        registry.insert("DummyMaterial".to_string(), dummy_mat);

        let mat_names = vec!["DummyMaterial".to_string()];
        let buildup_alias_map =
            HashMap::from([("DummyMaterial".to_string(), "DummyMaterial".to_string())]);

        let mu_provider = crate::mass_attenuation::DummyProvider;
        let table = MaterialPhysicsTable::generate(
            &mat_names,
            &buildup_alias_map,
            &registry,
            &[1.0, 2.0],
            &mu_provider,
            &provider,
        )
        .unwrap();

        // Check mu
        assert!((table.get_mu_data()[0] - 0.05).abs() < 1e-6);

        // Check buildup: DummyMaterial (material 0), 2.0 MeV (energy index 1)
        let b = table.get_buildup(0, 1, 5.0);
        assert!(b > 1.0);
    }

    #[test]
    fn test_eval_attenuated_buildup_x4_matches_scalar() {
        let models = vec![
            BuildupModel::Constant(1.0),
            BuildupModel::Taylor {
                a: 2.5,
                alpha1: -0.05,
                alpha2: 0.1,
            },
            BuildupModel::Berger { c: 0.8, d: 0.03 },
            BuildupModel::GeometricProgression {
                a: 0.12,
                b: 2.1,
                c: 0.53,
                d: 0.04,
                xk: 14.4,
            },
        ];
        let table = MaterialPhysicsTable::generate_for_test(vec![0.1; 4], models.clone(), 4, 1);

        let test_ots = [0.0f32, 1e-7, 0.01, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 35.0, 50.0, 90.0];
        for (m_idx, model) in models.iter().enumerate() {
            for chunk in test_ots.chunks_exact(4) {
                let ot = F32x4::from_array([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let got = table.eval_attenuated_buildup_x4(m_idx, 0, ot).to_array();
                for k in 0..4 {
                    let expected = (-chunk[k]).exp() * model.calculate(chunk[k]);
                    if expected.is_nan() {
                        assert!(
                            got[k].is_nan(),
                            "model {m_idx} ot {}: got {:e} expected NaN",
                            chunk[k],
                            got[k]
                        );
                        continue;
                    }
                    if expected.is_infinite() {
                        assert!(
                            got[k].is_infinite() && got[k].is_sign_positive() == expected.is_sign_positive(),
                            "model {m_idx} ot {}: got {:e} expected {:e}",
                            chunk[k],
                            got[k],
                            expected
                        );
                        continue;
                    }
                    let diff = (got[k] - expected).abs();
                    let tol = 1e-6f32.max(expected.abs() * 1e-5);
                    assert!(
                        diff <= tol,
                        "model {m_idx} ot {}: got {:e} expected {:e} diff {:e} tol {:e}",
                        chunk[k],
                        got[k],
                        expected,
                        diff,
                        tol
                    );
                }

                let (att_v, b_v) = table.eval_att_and_buildup_x4(m_idx, 0, ot);
                let att_arr = att_v.to_array();
                let b_arr = b_v.to_array();
                for k in 0..4 {
                    let exp_att = (-chunk[k]).exp();
                    let exp_b_f32 = model.calculate(chunk[k]);
                    let exp_b = eval_model_f64(model, chunk[k] as f64)
                        .filter(|_| exp_b_f32.is_finite())
                        .unwrap_or(exp_b_f32 as f64) as f32;
                    let att_tol = 1e-6f32.max(exp_att.abs() * 1e-5);
                    assert!(
                        (att_arr[k] - exp_att).abs() <= att_tol,
                        "att model {m_idx} ot {}: got {:e} expected {:e}",
                        chunk[k],
                        att_arr[k],
                        exp_att
                    );
                    if exp_b.is_finite() {
                        let b_tol = 1e-5f32.max(exp_b.abs() * 1e-5);
                        assert!(
                            (b_arr[k] - exp_b).abs() <= b_tol,
                            "buildup model {m_idx} ot {}: got {:e} expected {:e}",
                            chunk[k],
                            b_arr[k],
                            exp_b
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_buildup_cubic_lut_dense_accuracy_and_fallback() {
        let gp = BuildupModel::GeometricProgression {
            a: 0.12,
            b: 2.1,
            c: 0.53,
            d: 0.04,
            xk: 14.4,
        };
        let taylor = BuildupModel::Taylor {
            a: 2.5,
            alpha1: -0.05,
            alpha2: 0.1,
        };
        let berger = BuildupModel::Berger { c: 0.8, d: 0.03 };
        let tbl = BuildupModel::Table {
            optical_thicknesses: vec![0.0, 1.0, 5.0, 20.0],
            buildup_factors: vec![1.0, 1.8, 5.2, 22.0],
        };

        let models = vec![gp.clone(), taylor.clone(), berger.clone(), tbl.clone()];
        let table = MaterialPhysicsTable::generate_for_test(vec![0.1; 4], models.clone(), 4, 1);

        // Smooth analytical models must produce a valid LUT covering their finite f32 domain.
        for m_idx in 0..3 {
            let lut = table.buildup_luts[m_idx]
                .as_ref()
                .expect("expected verified cubic LUT for analytical model");
            let expected_min_max_ot = if m_idx == 0 { 10.0 } else { 40.0 };
            assert!(
                lut.max_valid_ot >= expected_min_max_ot,
                "model {m_idx}: max_valid_ot={} too small (expected >= {})",
                lut.max_valid_ot,
                expected_min_max_ot
            );
        }

        // Dense sweep from 0 to 90 mfp including tiny values and out-of-LUT fallback values.
        let mut xs = vec![0.0f32, 1e-7, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2];
        for i in 1..=900 {
            xs.push(i as f32 * 0.1);
        }
        while xs.len() % 4 != 0 {
            xs.push(1.0);
        }

        for (m_idx, model) in models.iter().enumerate() {
            for chunk in xs.chunks_exact(4) {
                let ot = F32x4::from_array([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let (att_v, b_v) = table.eval_att_and_buildup_x4(m_idx, 0, ot);
                let att_arr = att_v.to_array();
                let b_arr = b_v.to_array();
                for k in 0..4 {
                    let exp_att = (-chunk[k]).exp();
                    let exp_b_f32 = model.calculate(chunk[k]);
                    let exp_b = eval_model_f64(model, chunk[k] as f64)
                        .filter(|_| exp_b_f32.is_finite())
                        .unwrap_or(exp_b_f32 as f64) as f32;
                    let att_tol = 1e-6f32.max(exp_att.abs() * 1e-5);
                    assert!(
                        (att_arr[k] - exp_att).abs() <= att_tol,
                        "att model {m_idx} ot={}: got {:e} expected {:e}",
                        chunk[k],
                        att_arr[k],
                        exp_att
                    );
                    if exp_b.is_finite() {
                        let b_tol = 1e-5f32.max(exp_b.abs() * 1e-5);
                        assert!(
                            (b_arr[k] - exp_b).abs() <= b_tol,
                            "b model {m_idx} ot={}: got {:e} expected {:e}",
                            chunk[k],
                            b_arr[k],
                            exp_b
                        );
                    }
                }
            }
        }
    }
}
