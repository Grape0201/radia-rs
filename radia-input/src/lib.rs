mod atomic_number;
pub mod buildup;
mod common;
mod csg_parser;
pub mod material;
pub mod source;
pub mod world;

use std::collections::HashMap;
use std::path::Path;

use garde::Validate;
use miette::Diagnostic;
use serde::Deserialize;
use thiserror::Error;

use crate::common::is_all_zero_or_more;

#[derive(Error, Diagnostic, Debug)]
pub enum InputError {
    #[error("Material '{0}' not found")]
    MaterialNotFound(String),
    #[error("Primitive '{0}' not found")]
    PrimitiveNotFound(String),
    #[error("CSG operation has no primitives")]
    EmptyCsgOperation,
    #[error("Unknown CSG operation: {0}")]
    UnknownCsgOperation(String),
    #[error("Invalid primitive '{name}': {reason}")]
    InvalidPrimitive { name: String, reason: String },
    #[error("Invalid material '{name}': {reason}")]
    InvalidMaterial { name: String, reason: String },
    #[error("Invalid source: {0}")]
    InvalidSource(String),
    #[error("Invalid buildup parameter for material '{name}': {reason}")]
    InvalidBuildup { name: String, reason: String },
    #[error("Invalid energy group length: {0}")]
    InvalidEnergyGroupLength(String),
    #[error("At least one detector or mesh_tally must be specified")]
    NoDetectors,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Validation(#[from] serde_saphyr::Error),
    #[error(transparent)]
    CsgParseError(#[from] csg_parser::CSGParseError),
}

#[derive(Deserialize, Debug, Validate, Clone)]
pub struct ResponseInput {
    #[garde(dive)]
    #[serde(default)]
    pub user_defined_buildup_tables: HashMap<String, Vec<buildup::GPParamsInput>>,
    #[garde(skip)]
    #[serde(default)]
    pub buildup_map: std::collections::HashMap<String, String>,
    #[garde(custom(is_all_zero_or_more), length(min = 1))]
    pub energies_mev: Vec<f32>,
    #[garde(custom(is_all_zero_or_more), length(min = 1))]
    pub conversion_factors: Vec<f32>,
}

#[derive(Deserialize, Debug, Validate, Clone)]
pub struct DetectorInput {
    #[garde(length(min = 1))]
    pub name: String,
    #[garde(skip)]
    pub position: [f32; 3],
}

#[derive(Deserialize, Debug, Clone)]
pub struct MeshTallyInput {
    pub name: String,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub divisions: [usize; 3],
}

impl garde::Validate for MeshTallyInput {
    type Context = ();
    fn validate_into(
        &self,
        _cx: &Self::Context,
        parent: &mut dyn FnMut() -> garde::Path,
        report: &mut garde::Report,
    ) {
        if self.name.is_empty() {
            report.append(
                parent(),
                garde::Error::new("mesh tally name must not be empty"),
            );
        }
        let coords = ["X", "Y", "Z"];
        for (i, coord) in coords.iter().enumerate() {
            if self.divisions[i] == 0 {
                report.append(
                    parent(),
                    garde::Error::new(format!(
                        "mesh tally '{}' divisions must be >= 1 for coordinate {}",
                        self.name, coord
                    )),
                );
            } else if self.divisions[i] == 1 {
                if self.min[i] > self.max[i] {
                    report.append(
                        parent(),
                        garde::Error::new(format!(
                            "mesh tally '{}' min must be <= max for coordinate {} (min: {}, max: {})",
                            self.name, coord, self.min[i], self.max[i]
                        )),
                    );
                }
            } else if self.min[i] >= self.max[i] {
                report.append(
                    parent(),
                    garde::Error::new(format!(
                        "mesh tally '{}' min must be strictly less than max when divisions > 1 for coordinate {} (min: {}, max: {})",
                        self.name, coord, self.min[i], self.max[i]
                    )),
                );
            }
        }
    }
}

impl MeshTallyInput {
    /// Expands this mesh tally into cell-centered `DetectorInput` points.
    pub fn expand(&self) -> Vec<DetectorInput> {
        let [nx, ny, nz] = self.divisions;
        let dx = (self.max[0] - self.min[0]) / nx as f32;
        let dy = (self.max[1] - self.min[1]) / ny as f32;
        let dz = (self.max[2] - self.min[2]) / nz as f32;

        let mut detectors = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            let x = self.min[0] + (i as f32 + 0.5) * dx;
            for j in 0..ny {
                let y = self.min[1] + (j as f32 + 0.5) * dy;
                for k in 0..nz {
                    let z = self.min[2] + (k as f32 + 0.5) * dz;
                    detectors.push(DetectorInput {
                        name: format!("{}_{}_{}_{}", self.name, i, j, k),
                        position: [x, y, z],
                    });
                }
            }
        }
        detectors
    }
}

#[derive(Deserialize, Debug, Validate, Clone)]
pub struct SimulationInput {
    #[garde(dive)]
    #[serde(default)]
    pub world: world::WorldInput,
    #[garde(dive)]
    #[serde(default)]
    pub user_defined_materials: HashMap<String, material::UserDefinedMaterialInput>,
    #[garde(dive)]
    pub response: ResponseInput,
    #[garde(dive)]
    #[serde(default)]
    pub detectors: Vec<DetectorInput>,
    #[garde(dive)]
    #[serde(default)]
    pub mesh_tallies: Vec<MeshTallyInput>,
    #[garde(dive)]
    pub source: source::SourceInput,
}

impl SimulationInput {
    pub fn from_yaml_file<P: AsRef<Path>>(path: P) -> Result<Self, InputError> {
        let path_ref = path.as_ref();
        let yaml_str = std::fs::read_to_string(path_ref).map_err(InputError::Io)?;
        Self::from_yaml_str(&yaml_str)
    }

    /// Parse and validate a `SimulationInput` from a YAML string.
    /// Useful for in-memory validation (e.g. from a GUI editor) without requiring a file path.
    pub fn from_yaml_str(yaml: &str) -> Result<Self, InputError> {
        let input: SimulationInput = serde_saphyr::from_str_valid(yaml)?;
        input.validate()?;
        Ok(input)
    }

    pub fn validate(&self) -> Result<(), InputError> {
        if self.source.energies_mev.len() != self.source.group_weights.len() {
            return Err(InputError::InvalidEnergyGroupLength(
                "source.energies_mev length and source.group_weights length must match".to_string(),
            ));
        }
        if self.response.energies_mev.len() != self.response.conversion_factors.len() {
            return Err(InputError::InvalidEnergyGroupLength(
                "response.energies_mev length and response.conversion_factors length must match"
                    .to_string(),
            ));
        }
        if self.detectors.is_empty() && self.mesh_tallies.is_empty() {
            return Err(InputError::NoDetectors);
        }

        Ok(())
    }

    /// Returns all point detectors followed by all cell-centered points expanded from `mesh_tallies`.
    pub fn expanded_detectors(&self) -> Vec<DetectorInput> {
        let mesh_count: usize = self
            .mesh_tallies
            .iter()
            .map(|m| m.divisions[0] * m.divisions[1] * m.divisions[2])
            .sum();
        let mut all = Vec::with_capacity(self.detectors.len() + mesh_count);
        all.extend(self.detectors.iter().cloned());
        for mesh in &self.mesh_tallies {
            all.extend(mesh.expand());
        }
        all
    }

    /// Interpolates conversion factors onto the source's energy groups
    pub fn get_interpolated_conversion_factors(&self) -> Result<Vec<f32>, InputError> {
        let qs_e = &self.response.energies_mev;
        let qs_cf = &self.response.conversion_factors;
        let src_e = &self.source.energies_mev;

        Ok(src_e
            .iter()
            .map(|&e| {
                // Find the proper interval for interpolation
                if e <= qs_e[0] {
                    qs_cf[0]
                } else if e >= *qs_e.last().unwrap() {
                    *qs_cf.last().unwrap()
                } else {
                    let mut idx = 0;
                    while idx < qs_e.len() - 1 && qs_e[idx + 1] < e {
                        idx += 1;
                    }

                    let e1 = qs_e[idx];
                    let e2 = qs_e[idx + 1];
                    let f1 = qs_cf[idx];
                    let f2 = qs_cf[idx + 1];

                    // Linear interpolation: f(e) = f1 + (e - e1) * (f2 - f1) / (e2 - e1)
                    f1 + (e - e1) * (f2 - f1) / (e2 - e1)
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_yaml_prefix() -> &'static str {
        r#"
response:
  energies_mev: [1.0]
  conversion_factors: [1.0]
source:
  type: Point
  position: [0.0, 0.0, 0.0]
  intensity: 100.0
  energies_mev: [1.0]
  group_weights: [1.0]
"#
    }

    #[test]
    fn test_mesh_tally_only_2d_slice() {
        let yaml = format!(
            "{}
mesh_tallies:
  - name: xy_plane
    min: [0.0, 10.0, 5.0]
    max: [20.0, 30.0, 5.0]
    divisions: [2, 2, 1]
",
            minimal_yaml_prefix()
        );
        let input = SimulationInput::from_yaml_str(&yaml).unwrap();
        let dets = input.expanded_detectors();
        assert_eq!(dets.len(), 4);
        assert_eq!(dets[0].name, "xy_plane_0_0_0");
        assert_eq!(dets[0].position, [5.0, 15.0, 5.0]);
        assert_eq!(dets[1].name, "xy_plane_0_1_0");
        assert_eq!(dets[1].position, [5.0, 25.0, 5.0]);
        assert_eq!(dets[2].name, "xy_plane_1_0_0");
        assert_eq!(dets[2].position, [15.0, 15.0, 5.0]);
        assert_eq!(dets[3].name, "xy_plane_1_1_0");
        assert_eq!(dets[3].position, [15.0, 25.0, 5.0]);
    }

    #[test]
    fn test_detectors_and_mesh_tallies_combined() {
        let yaml = format!(
            "{}
detectors:
  - name: P1
    position: [1.0, 2.0, 3.0]
mesh_tallies:
  - name: line
    min: [0.0, 0.0, 0.0]
    max: [10.0, 0.0, 0.0]
    divisions: [2, 1, 1]
",
            minimal_yaml_prefix()
        );
        let input = SimulationInput::from_yaml_str(&yaml).unwrap();
        let dets = input.expanded_detectors();
        assert_eq!(dets.len(), 3);
        assert_eq!(dets[0].name, "P1");
        assert_eq!(dets[1].name, "line_0_0_0");
        assert_eq!(dets[1].position, [2.5, 0.0, 0.0]);
        assert_eq!(dets[2].name, "line_1_0_0");
        assert_eq!(dets[2].position, [7.5, 0.0, 0.0]);
    }

    #[test]
    fn test_no_detectors_or_meshes_fails() {
        let yaml = minimal_yaml_prefix();
        assert!(matches!(
            SimulationInput::from_yaml_str(yaml),
            Err(InputError::NoDetectors)
        ));
    }

    #[test]
    fn test_invalid_mesh_tally_bounds_and_nd() {
        let zero_nd = format!(
            "{}
mesh_tallies:
  - name: bad
    min: [0.0, 0.0, 0.0]
    max: [10.0, 10.0, 10.0]
    divisions: [0, 1, 1]
",
            minimal_yaml_prefix()
        );
        assert!(SimulationInput::from_yaml_str(&zero_nd).is_err());

        let equal_bounds_multi_nd = format!(
            "{}
mesh_tallies:
  - name: bad
    min: [0.0, 0.0, 0.0]
    max: [0.0, 10.0, 10.0]
    divisions: [2, 1, 1]
",
            minimal_yaml_prefix()
        );
        assert!(SimulationInput::from_yaml_str(&equal_bounds_multi_nd).is_err());

        let inverted_bounds_single_nd = format!(
            "{}
mesh_tallies:
  - name: bad
    min: [5.0, 0.0, 0.0]
    max: [4.0, 10.0, 10.0]
    divisions: [1, 1, 1]
",
            minimal_yaml_prefix()
        );
        assert!(SimulationInput::from_yaml_str(&inverted_bounds_single_nd).is_err());
    }
}
