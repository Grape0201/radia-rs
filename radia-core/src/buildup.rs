//! Buildup factor calculation and data management.

use crate::constants::{E_EPSILON, O_EPSILON, T_EPSILON};

/// `tanh(-2)` used in the standard ANSI/ANS-6.4.3 (Harima) G-P formula.
pub(crate) const GP_TANH_NEG2_F64: f64 = -0.9640275800758169;
/// `1 / (1 - tanh(-2))` used in the standard ANSI/ANS-6.4.3 (Harima) G-P formula.
pub(crate) const GP_INV_DENOM_F64: f64 = 1.0 / (1.0 - GP_TANH_NEG2_F64);
pub(crate) const GP_TANH_NEG2_F32: f32 = GP_TANH_NEG2_F64 as f32;
pub(crate) const GP_INV_DENOM_F32: f32 = GP_INV_DENOM_F64 as f32;

/// Error type for buildup factor calculations and data management
#[derive(thiserror::Error, Debug)]
pub enum BuildupProviderError {
    #[error("Material '{0}' not found in buildup data")]
    MaterialNotFound(String),

    #[error("Target energy {target} MeV is too low (minimum {min} MeV) for material '{material}'")]
    EnergyTooLow {
        target: f32,
        min: f32,
        material: String,
    },

    #[error("Target energy {target} MeV is too high (maximum {max} MeV) for material '{material}'")]
    EnergyTooHigh {
        target: f32,
        max: f32,
        material: String,
    },

    #[error("Buildup data for '{0}' is empty")]
    EmptyData(String),
}

/// Model representing the buildup factor and its required parameters
#[derive(Clone, Debug)]
pub enum BuildupModel {
    /// Ignores scattering, or useful for testing with a fixed value (usually 1.0)
    Constant(f32),

    /// Taylor form (A, alpha1, alpha2)
    Taylor { a: f32, alpha1: f32, alpha2: f32 },

    /// Berger form (C, D)
    Berger { c: f32, d: f32 },

    /// Geometric Progression (G-P) form.
    /// Has a wide application range (up to 40 mfp) and is the current standard (ANSI/ANS-6.4.3, etc.)
    GeometricProgression {
        a: f32,
        b: f32,
        c: f32,
        d: f32,
        xk: f32,
    },

    Table {
        /// must be sorted
        optical_thicknesses: Vec<f32>,
        buildup_factors: Vec<f32>,
    },
}

impl std::fmt::Display for BuildupModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildupModel::Constant(val) => write!(f, "Constant({:.2})", val),
            BuildupModel::Taylor { a, alpha1, alpha2 } => {
                write!(
                    f,
                    "Taylor(A={:.3e}, a1={:.3e}, a2={:.3e})",
                    a, alpha1, alpha2
                )
            }
            BuildupModel::Berger { c, d } => {
                write!(f, "Berger(C={:.3e}, D={:.3e})", c, d)
            }
            BuildupModel::GeometricProgression { a, b, c, d, xk } => {
                write!(
                    f,
                    "GP(a={:.3e}, b={:.3e}, c={:.3e}, d={:.3e}, xk={:.3e})",
                    a, b, c, d, xk
                )
            }
            BuildupModel::Table {
                optical_thicknesses,
                ..
            } => {
                write!(f, "Table({} pts)", optical_thicknesses.len())
            }
        }
    }
}

impl BuildupModel {
    /// Calculates the buildup factor given the actual optical thickness (mu * r)
    #[inline(always)]
    pub(crate) fn calculate(&self, optical_thickness: f32) -> f32 {
        match self {
            BuildupModel::Constant(val) => *val,
            BuildupModel::Taylor { a, alpha1, alpha2 } => {
                let x = optical_thickness;
                a * (-alpha1 * x).exp() + (1.0 - a) * (-alpha2 * x).exp()
            }
            BuildupModel::Berger { c, d } => {
                let x = optical_thickness;
                1.0 + c * x * (d * x).exp()
            }
            BuildupModel::GeometricProgression { a, b, c, d, xk } => {
                let x = optical_thickness;
                // At zero optical thickness, B(E, 0) = 1.0.
                if x <= O_EPSILON {
                    return 1.0;
                }

                // Standard ANSI/ANS-6.4.3-1991 (Harima) G-P formula for K(x):
                // K(x) = c * x^a + d * (tanh(x / xk - 2) - tanh(-2)) / (1 - tanh(-2))
                let tanh_term = if xk.abs() < T_EPSILON {
                    0.0
                } else {
                    ((x / *xk - 2.0).tanh() - GP_TANH_NEG2_F32) * GP_INV_DENOM_F32
                };
                let k_x = *c * x.powf(*a) + *d * tanh_term;

                // Actual buildup factor B(x)
                if (k_x - 1.0).abs() < T_EPSILON {
                    1.0 + (*b - 1.0) * x
                } else {
                    1.0 + (*b - 1.0) * (k_x.powf(x) - 1.0) / (k_x - 1.0)
                }
            }
            BuildupModel::Table {
                optical_thicknesses,
                buildup_factors,
            } => {
                if optical_thicknesses.is_empty() {
                    return 1.0;
                }

                let x = optical_thickness;

                // Clamping for out-of-bounds
                if x <= optical_thicknesses[0] {
                    return buildup_factors[0];
                }
                if x >= *optical_thicknesses.last().unwrap() {
                    return *buildup_factors.last().unwrap();
                }

                // Binary search for the interval
                match optical_thicknesses.binary_search_by(|val| val.partial_cmp(&x).unwrap()) {
                    Ok(idx) => buildup_factors[idx],
                    Err(idx) => {
                        // idx is the insertion point, so x is between idx-1 and idx
                        let i1 = idx - 1;
                        let i2 = idx;
                        let x1 = optical_thicknesses[i1];
                        let x2 = optical_thicknesses[i2];
                        let y1 = buildup_factors[i1];
                        let y2 = buildup_factors[i2];

                        let weight = (x - x1) / (x2 - x1);
                        y1 + weight * (y2 - y1)
                    }
                }
            }
        }
    }
}

// ==== G-P Method Provider with Interpolation ====
/// Parameter set for the G-P method at a specific energy and target quantity.
#[derive(Clone, Copy, Debug)]
pub struct GPParams {
    pub energy_mev: f32,
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub xk: f32,
}

/// Trait for providing buildup factor models based on material and energy.
pub trait BuildupProvider<M> {
    /// Returns the buildup model for a given material and energy.
    fn get_model(&self, material_name: &str, energy: f32) -> Result<M, BuildupProviderError>;
}

/// A provider that holds hardcoded G-P data and interpolates to an arbitrary energy grid.
pub struct GPBuildupProvider {
    /// Mapping of (Material identifier, TargetQuantity) to their energy-dependent G-P parameters.
    /// Data is assumed to be sorted by energy ascending.
    data: std::collections::HashMap<String, Vec<GPParams>>,
}

impl Default for GPBuildupProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl GPBuildupProvider {
    /// Creates a new provider.
    pub fn new() -> Self {
        Self {
            data: std::collections::HashMap::new(),
        }
    }

    /// Programmatically inserts G-P parameters for a material and quantity.
    /// Data is automatically sorted by energy.
    pub fn insert_data(&mut self, material_name: String, mut params: Vec<GPParams>) {
        params.sort_by(|a, b| a.energy_mev.partial_cmp(&b.energy_mev).unwrap());
        self.data.insert(material_name, params);
    }

    /// Linear interpolation with respect to log(E).
    /// This is common practice for buildup factor parameters.
    pub fn interpolate(
        &self,
        material_name: &str,
        target_energy: f32,
    ) -> Result<BuildupModel, BuildupProviderError> {
        let params_list = self
            .data
            .get(material_name)
            .ok_or_else(|| BuildupProviderError::MaterialNotFound(material_name.to_string()))?;

        if params_list.is_empty() {
            return Err(BuildupProviderError::EmptyData(material_name.to_string()));
        }

        // Extrapolation is not allowed to ensure accuracy
        let min_e = params_list.first().unwrap().energy_mev;
        if target_energy < min_e {
            return Err(BuildupProviderError::EnergyTooLow {
                target: target_energy,
                min: min_e,
                material: material_name.to_string(),
            });
        }

        let max_e = params_list.last().unwrap().energy_mev;
        if target_energy > max_e {
            return Err(BuildupProviderError::EnergyTooHigh {
                target: target_energy,
                max: max_e,
                material: material_name.to_string(),
            });
        }

        // Exact match for boundaries (or very close)
        if (target_energy - min_e).abs() < E_EPSILON {
            let p = params_list.first().unwrap();
            return Ok(BuildupModel::GeometricProgression {
                a: p.a,
                b: p.b,
                c: p.c,
                d: p.d,
                xk: p.xk,
            });
        }
        if (target_energy - max_e).abs() < E_EPSILON {
            let p = params_list.last().unwrap();
            return Ok(BuildupModel::GeometricProgression {
                a: p.a,
                b: p.b,
                c: p.c,
                d: p.d,
                xk: p.xk,
            });
        }

        // Interpolation
        for i in 0..(params_list.len() - 1) {
            let p1 = &params_list[i];
            let p2 = &params_list[i + 1];

            if target_energy >= p1.energy_mev && target_energy <= p2.energy_mev {
                if (p2.energy_mev - p1.energy_mev).abs() <= E_EPSILON {
                    return Ok(BuildupModel::GeometricProgression {
                        a: p1.a,
                        b: p1.b,
                        c: p1.c,
                        d: p1.d,
                        xk: p1.xk,
                    });
                }
                // Log-linear interpolation weight
                let log_e1 = p1.energy_mev.ln();
                let log_e2 = p2.energy_mev.ln();
                let log_e = target_energy.ln();

                let weight = (log_e - log_e1) / (log_e2 - log_e1);

                // Helper for linear interpolation
                let lerp = |v1: f32, v2: f32| v1 + weight * (v2 - v1);

                return Ok(BuildupModel::GeometricProgression {
                    a: lerp(p1.a, p2.a),
                    b: lerp(p1.b, p2.b),
                    c: lerp(p1.c, p2.c),
                    d: lerp(p1.d, p2.d),
                    xk: lerp(p1.xk, p2.xk),
                });
            }
        }

        // This path should technically not be reached if range checks pass
        Err(BuildupProviderError::EmptyData(material_name.to_string()))
    }
}

impl BuildupProvider<BuildupModel> for GPBuildupProvider {
    fn get_model(
        &self,
        material_name: &str,
        energy: f32,
    ) -> Result<BuildupModel, BuildupProviderError> {
        self.interpolate(material_name, energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buildup_constant() {
        let model = BuildupModel::Constant(1.0);
        assert_eq!(model.calculate(5.0), 1.0);
    }
    #[test]
    fn test_buildup_table() {
        let model = BuildupModel::Table {
            optical_thicknesses: vec![0.0, 1.0, 2.0, 5.0, 10.0],
            buildup_factors: vec![1.0, 1.5, 2.5, 6.0, 15.0],
        };

        // Exact matches
        assert!((model.calculate(0.0) - 1.0).abs() < 1e-6);
        assert!((model.calculate(1.0) - 1.5).abs() < 1e-6);
        assert!((model.calculate(5.0) - 6.0).abs() < 1e-6);

        // Interpolation
        // x=0.5 -> between 1.0 and 1.5 (midpoint 1.25)
        assert!((model.calculate(0.5) - 1.25).abs() < 1e-6);
        // x=3.5 -> between 2.0 (y=2.5) and 5.0 (y=6.0). weight = (3.5-2)/(5-2) = 1.5/3 = 0.5.
        // y = 2.5 + 0.5 * (6.0 - 2.5) = 2.5 + 1.75 = 4.25
        assert!((model.calculate(3.5) - 4.25).abs() < 1e-6);

        // Clamping
        assert!((model.calculate(-1.0) - 1.0).abs() < 1e-6);
        assert!((model.calculate(20.0) - 15.0).abs() < 1e-6);
    }
    #[test]
    fn test_gp_unsorted_insertion() {
        let mut provider = GPBuildupProvider::new();
        // Provide data in reverse order of energy
        let unsorted_data = vec![
            GPParams {
                energy_mev: 10.0,
                a: 0.2,
                b: 1.3,
                c: 0.9,
                d: 0.01,
                xk: 13.5,
            },
            GPParams {
                energy_mev: 1.0,
                a: 0.12,
                b: 2.1,
                c: 0.53,
                d: 0.04,
                xk: 14.4,
            },
        ];
        provider.insert_data("UnsortedMaterial".to_string(), unsorted_data);

        // Interpolation at 2.0 MeV should work if it was sorted correctly
        let result = provider.interpolate("UnsortedMaterial", 2.0);
        assert!(result.is_ok());
        if let Ok(BuildupModel::GeometricProgression { a, .. }) = result {
            // a should be between 0.12 (at 1MeV) and 0.2 (at 10MeV)
            assert!(a > 0.12 && a < 0.2);
        } else {
            panic!("Expected GP model, got {:?}", result);
        }
    }

    #[test]
    fn test_gp_boundary_conditions() {
        let model = BuildupModel::GeometricProgression {
            a: -0.089,
            b: 2.103,
            c: 1.441,
            d: 0.0378,
            xk: 14.22,
        };
        assert_eq!(model.calculate(0.0), 1.0);
        assert_eq!(model.calculate(O_EPSILON), 1.0);
        // At x = 1 mfp, B(1) = 1 + (b - 1) * (K - 1) / (K - 1) = b
        assert!((model.calculate(1.0) - 2.103).abs() < 1e-5);

        // K = 1 limit: B(x) = 1 + (b - 1) * x
        let k_one = BuildupModel::GeometricProgression {
            a: 0.0,
            b: 2.5,
            c: 1.0,
            d: 0.0,
            xk: 14.0,
        };
        assert!((k_one.calculate(4.0) - (1.0 + 1.5 * 4.0)).abs() < 1e-5);

        // Defensive guard when xk == 0.0: d term is dropped without NaN/Inf
        let zero_xk = BuildupModel::GeometricProgression {
            a: 0.0,
            b: 2.0,
            c: 1.0,
            d: 0.5,
            xk: 0.0,
        };
        let v = zero_xk.calculate(3.0);
        assert!(v.is_finite());
        assert!((v - (1.0 + 1.0 * 3.0)).abs() < 1e-5);
    }

    #[test]
    fn test_gp_matches_nureg_cr_5740_table3_1mev() {
        // NUREG/CR-5740 (ORNL/RSIC-49/R1, 1991) Table 5.1 G-P coefficients and
        // Table 3 exposure buildup factors at 1.0 MeV.
        let cases: &[(&str, BuildupModel, f32, &[(f32, f32)])] = &[
            (
                "Water 1.0 MeV",
                BuildupModel::GeometricProgression {
                    b: 2.103,
                    c: 1.441,
                    a: -0.089,
                    xk: 14.22,
                    d: 0.0378,
                },
                1.55,
                &[
                    (1.0, 2.08),
                    (5.0, 10.1),
                    (10.0, 26.1),
                    (20.0, 74.0),
                    (40.0, 218.0),
                ],
            ),
            (
                "Iron 1.0 MeV",
                BuildupModel::GeometricProgression {
                    b: 1.841,
                    c: 1.250,
                    a: -0.048,
                    xk: 19.49,
                    d: 0.0140,
                },
                1.16,
                &[
                    (1.0, 1.85),
                    (5.0, 6.74),
                    (10.0, 15.8),
                    (20.0, 41.3),
                    (40.0, 114.0),
                ],
            ),
            (
                "Lead 1.0 MeV",
                BuildupModel::GeometricProgression {
                    b: 1.367,
                    c: 0.811,
                    a: 0.051,
                    xk: 13.67,
                    d: -0.0283,
                },
                0.80,
                &[
                    (1.0, 1.38),
                    (5.0, 2.43),
                    (10.0, 3.51),
                    (20.0, 5.27),
                    (40.0, 7.79),
                ],
            ),
        ];

        for &(label, ref model, max_dev_pct, pts) in cases {
            for &(x, b_ref) in pts {
                let b_got = model.calculate(x);
                let rel_pct = ((b_got - b_ref).abs() / b_ref) * 100.0;
                assert!(
                    rel_pct <= max_dev_pct + 0.5,
                    "{label} at {x} mfp: got {b_got:.4}, ref {b_ref}, diff {rel_pct:.2}% > {:.2}%",
                    max_dev_pct + 0.5
                );
            }
        }
    }
}
