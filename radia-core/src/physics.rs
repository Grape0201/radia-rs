use crate::buildup::{BuildupModel, BuildupProvider, BuildupProviderError};
use crate::constants::{O_EPSILON, T_EPSILON};
use crate::mass_attenuation::{
    GroupIndex, MassAttenuationProvider, MassAttenuationProviderError, MaterialIndex,
    MaterialRegistry,
};
use crate::simd_math::{F32x4, exp_f32x4, pow_f32x4};

use std::collections::HashMap;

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
    /// True iff every buildup entry is `Constant(1.0)`.
    all_buildup_constant_one: bool,
    num_materials: usize,
    num_groups: usize,
}

impl MaterialPhysicsTable {
    fn build_prepared(buildup_models: &[BuildupModel]) -> (Vec<PreparedBuildup>, bool) {
        let mut prepared = Vec::with_capacity(buildup_models.len());
        let mut all_one = true;
        for (i, m) in buildup_models.iter().enumerate() {
            if !matches!(m, BuildupModel::Constant(v) if *v == 1.0) {
                all_one = false;
            }
            prepared.push(PreparedBuildup::from_model(m, i));
        }
        (prepared, all_one)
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

        let (prepared_buildup, all_buildup_constant_one) = Self::build_prepared(&buildup_models);

        Ok(Self {
            mu_data,
            buildup_models,
            prepared_buildup,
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

    /// Evaluates `(exp(-ot), B(ot))` across 4 lanes in a single pass, reusing `exp(-ot)`.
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
        let exp_neg_ot = exp_f32x4(ot.neg());

        match self.prepared_buildup[idx] {
            PreparedBuildup::Constant(v) => (exp_neg_ot, F32x4::splat(v)),
            PreparedBuildup::Taylor {
                a,
                one_minus_a,
                neg_alpha1,
                neg_alpha2,
            } => {
                let t1 = exp_f32x4(ot.mul(F32x4::splat(neg_alpha1)));
                let t2 = exp_f32x4(ot.mul(F32x4::splat(neg_alpha2)));
                let b = t1.mul_add(F32x4::splat(a), t2.mul(F32x4::splat(one_minus_a)));
                (exp_neg_ot, b)
            }
            PreparedBuildup::Berger { c, d } => {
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

                if ot.cmp_gt(F32x4::splat(80.0)).any() {
                    return self.eval_att_and_buildup_x4_fallback(material_index, group_index, ot);
                }

                let ot_safe = ot.max(o_eps);
                let x_pow_a = pow_f32x4(ot_safe, F32x4::splat(a));
                let exp_pos_ot = one.div(exp_neg_ot);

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

    /// Evaluates `exp(-ot) * B(ot)` across 4 lanes using SIMD transcendentals.
    #[inline(always)]
    pub(crate) fn eval_attenuated_buildup_x4(
        &self,
        material_index: MaterialIndex,
        group_index: GroupIndex,
        ot: F32x4,
    ) -> F32x4 {
        let idx = material_index * self.num_groups + group_index;
        if let PreparedBuildup::Constant(v) = self.prepared_buildup[idx] {
            let exp_neg_ot = exp_f32x4(ot.neg());
            return if v == 1.0 {
                exp_neg_ot
            } else {
                exp_neg_ot.mul(F32x4::splat(v))
            };
        }
        let (att, b) = self.eval_att_and_buildup_x4(material_index, group_index, ot);
        att.mul(b)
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
        let (prepared_buildup, all_buildup_constant_one) = Self::build_prepared(&buildup_models);
        Self {
            mu_data,
            buildup_models,
            prepared_buildup,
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
                    let exp_b = model.calculate(chunk[k]);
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
}
