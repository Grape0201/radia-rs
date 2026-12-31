mod markdown;

use std::collections::HashMap;

use radia_core::csg::{Instruction, World};
use radia_core::mass_attenuation::{MaterialIndex, MaterialRegistry};
use radia_core::physics::MaterialPhysicsTable;
use radia_core::stats::DetectorStats;
use radia_input::SimulationInput;
use serde::Serialize;

/// Metadata for a simulation run.
#[derive(Debug, Clone, Serialize, Default)]
pub struct RunMetadata {
    pub radia_rs_version: String,
    pub timestamp: String,
    pub os: String,
    pub input_file_hash: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct EvaluatedMaterial {
    pub name: String,
    pub density: f32,
    pub composition: HashMap<usize, f32>,
    pub mu_by_group: Vec<f32>,
    pub buildup_by_group: Vec<String>,
}

/// Summary of physics data used in the calculation.
#[derive(Debug, Clone, Serialize, Default)]
pub struct PhysicsSummary {
    pub cross_section_library: String,
    pub buildup_library: String,
    pub conversion_factors: String,
    pub energy_groups: Vec<f32>,
    pub evaluated_materials: Vec<EvaluatedMaterial>,
}

/// Information about a ray path segment.
#[derive(Debug, Clone, Serialize)]
pub struct PathSegmentSummary {
    pub material_id: Option<MaterialIndex>,
    pub material_name: String,
    pub segments: usize,
    pub physical_thickness_sum: f32,
    pub physical_thickness_min: f32,
    pub physical_thickness_max: f32,
}

/// Detailed results for a specific energy group.
#[derive(Debug, Clone, Serialize)]
pub struct EnergyGroupResult {
    pub group_index: usize,
    pub energy_mev: f32,
    pub count: usize,
    pub uncollided_flux_sum: f32,
    pub uncollided_flux_min: f32,
    pub uncollided_flux_max: f32,
    pub buildup_factor_sum: f32,
    pub buildup_factor_min: f32,
    pub buildup_factor_max: f32,
    pub uncollided_dose_rate_sum: f32,
    pub uncollided_dose_rate_min: f32,
    pub uncollided_dose_rate_max: f32,
    pub dose_rate_with_buildup_sum: f32,
    pub dose_rate_with_buildup_min: f32,
    pub dose_rate_with_buildup_max: f32,
}

/// Simulation result at a specific detector location.
#[derive(Debug, Clone, Serialize)]
pub struct DetectorResult {
    /// 3D position [x, y, z] of the detector.
    pub position: [f32; 3],

    pub total_dose_rate_uncollided: f32,
    pub total_dose_rate_with_buildup: f32,

    pub buildup_material_frequencies: HashMap<Option<usize>, usize>,
    pub energy_group_details: Vec<EnergyGroupResult>,
    pub ray_path_summary: Vec<PathSegmentSummary>,
}

#[inline]
fn scale_min_max(min: f32, max: f32, scale: f32) -> (f32, f32) {
    let a = min * scale;
    let b = max * scale;
    if scale >= 0.0 { (a, b) } else { (b, a) }
}

impl DetectorResult {
    /// Materializes a `DetectorResult` from `radia-core`'s flat `DetectorStats`,
    /// applying constant per-group `conversion_factors` and `intensity_by_group` once.
    pub fn from_stats(
        position: [f32; 3],
        stats: &DetectorStats,
        energy_groups: &[f32],
        conversion_factors: &[f32],
        intensity_by_group: &[f32],
    ) -> Self {
        let mut buildup_material_frequencies = HashMap::new();
        for (slot, &count) in stats.buildup_freq.iter().enumerate() {
            if count > 0 {
                let mat_id = if slot == 0 { None } else { Some(slot - 1) };
                buildup_material_frequencies.insert(mat_id, count);
            }
        }

        let mut total_uncollided = 0.0f64;
        let mut total_with_buildup = 0.0f64;
        let mut energy_group_details = Vec::with_capacity(stats.groups.len());

        for (ig, g) in stats.groups.iter().enumerate() {
            if g.count == 0 {
                continue;
            }
            let cf = conversion_factors.get(ig).copied().unwrap_or(1.0);
            let ibg = intensity_by_group.get(ig).copied().unwrap_or(1.0);
            let pf = cf * ibg;
            let pf_f64 = (cf as f64) * (ibg as f64);

            let flux_sum = (g.geo_att_sum * ibg as f64) as f32;
            let (flux_min, flux_max) = scale_min_max(g.geo_att_min, g.geo_att_max, ibg);

            let unc_dose_sum = g.geo_att_sum * pf_f64;
            let (unc_dose_min, unc_dose_max) = scale_min_max(g.geo_att_min, g.geo_att_max, pf);

            let tot_dose_sum = g.geo_tot_sum * pf_f64;
            let (tot_dose_min, tot_dose_max) = scale_min_max(g.geo_tot_min, g.geo_tot_max, pf);

            total_uncollided += unc_dose_sum;
            total_with_buildup += tot_dose_sum;

            energy_group_details.push(EnergyGroupResult {
                group_index: ig,
                energy_mev: energy_groups.get(ig).copied().unwrap_or(0.0),
                count: g.count,
                uncollided_flux_sum: flux_sum,
                uncollided_flux_min: flux_min,
                uncollided_flux_max: flux_max,
                buildup_factor_sum: g.buildup_sum as f32,
                buildup_factor_min: g.buildup_min,
                buildup_factor_max: g.buildup_max,
                uncollided_dose_rate_sum: unc_dose_sum as f32,
                uncollided_dose_rate_min: unc_dose_min,
                uncollided_dose_rate_max: unc_dose_max,
                dose_rate_with_buildup_sum: tot_dose_sum as f32,
                dose_rate_with_buildup_min: tot_dose_min,
                dose_rate_with_buildup_max: tot_dose_max,
            });
        }

        let mut ray_path_summary = Vec::with_capacity(stats.segs.len());
        for (slot, seg) in stats.segs.iter().enumerate() {
            if seg.segments == 0 {
                continue;
            }
            let (material_id, material_name) = if slot == 0 {
                (None, "Vacuum".to_string())
            } else {
                let id = slot - 1;
                (Some(id), format!("Material_{}", id))
            };
            ray_path_summary.push(PathSegmentSummary {
                material_id,
                material_name,
                segments: seg.segments,
                physical_thickness_sum: seg.phys_sum as f32,
                physical_thickness_min: seg.phys_min,
                physical_thickness_max: seg.phys_max,
            });
        }

        Self {
            position,
            total_dose_rate_uncollided: total_uncollided as f32,
            total_dose_rate_with_buildup: total_with_buildup as f32,
            buildup_material_frequencies,
            energy_group_details,
            ray_path_summary,
        }
    }
}

/// Output format for rendering a `SimulationReport`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReportFormat {
    #[default]
    Markdown,
    Json,
}

/// The root report structure summarizing the entire simulation.
#[derive(Debug, Clone, Serialize, Default)]
pub struct SimulationReport {
    pub metadata: RunMetadata,

    /// Echo of the parsed input as JSON or specific structures.
    pub input_echo: serde_json::Value,

    pub physics_data: PhysicsSummary,

    pub recognized_world: Option<serde_json::Value>,
    pub primitive_names: Vec<String>,

    pub results: Vec<DetectorResult>,

    pub warnings: Vec<String>,
}

impl SimulationReport {
    /// Initializes a `SimulationReport` with metadata, evaluated physics summary, and recognized geometry.
    pub fn new(
        sim_input: &SimulationInput,
        physics_table: &MaterialPhysicsTable,
        registry: &MaterialRegistry,
        world: &World,
        input_file_path: String,
    ) -> Self {
        let timestamp =
            if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                dur.as_secs().to_string()
            } else {
                "unknown".to_string()
            };

        let metadata = RunMetadata {
            radia_rs_version: radia_core::VERSION.to_string(),
            timestamp,
            os: std::env::consts::OS.to_string(),
            input_file_hash: input_file_path,
        };

        let input_echo = std::fs::read_to_string(&metadata.input_file_hash)
            .ok()
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null);

        let mut used_materials: Vec<String> = sim_input
            .world
            .cells
            .iter()
            .map(|c| c.material_name.clone())
            .collect();
        used_materials.sort();
        used_materials.dedup();

        let energy_groups = &sim_input.source.energy_groups;
        let mut evaluated_materials = Vec::new();
        for (i, name) in used_materials.iter().enumerate() {
            if let Some(mat_def) = registry.get_material(name) {
                let mut mu_by_group = Vec::new();
                let mut buildup_by_group = Vec::new();
                for ig in 0..energy_groups.len() {
                    let mu = physics_table.get_mu_data()[i * energy_groups.len() + ig];
                    let buildup = physics_table.get_buildup_model(i, ig).to_string();
                    mu_by_group.push(mu);
                    buildup_by_group.push(buildup);
                }
                evaluated_materials.push(EvaluatedMaterial {
                    name: name.clone(),
                    density: mat_def.density(),
                    composition: mat_def.composition().clone(),
                    mu_by_group,
                    buildup_by_group,
                });
            }
        }

        let physics_data = PhysicsSummary {
            cross_section_library: "NIST XCOM (JSON)".to_string(),
            buildup_library: "Geometric Progression (GP)".to_string(),
            conversion_factors: "Interpolated".to_string(),
            energy_groups: energy_groups.clone(),
            evaluated_materials,
        };

        let mut cell_json = Vec::new();
        for cell in &world.cells {
            let mut insts = Vec::new();
            for inst in &cell.csg.instructions {
                match inst {
                    Instruction::Union => insts.push(serde_json::json!("Union")),
                    Instruction::Intersection => insts.push(serde_json::json!("Intersection")),
                    Instruction::Difference => insts.push(serde_json::json!("Difference")),
                    Instruction::Complement => insts.push(serde_json::json!("Complement")),
                    Instruction::PushPrimitive(id) => {
                        insts.push(serde_json::json!({"PushPrimitive": id}))
                    }
                }
            }
            cell_json.push(serde_json::json!({
                "material_id": cell.material_id,
                "csg": { "instructions": insts }
            }));
        }

        let prim_json: Vec<_> = world
            .primitives
            .get_primitives()
            .iter()
            .map(|p| match p {
                radia_core::primitive::Primitive::Sphere { center, radius2 } => {
                    serde_json::json!({
                        "type": "Sphere",
                        "center": [center.x, center.y, center.z],
                        "radius2": radius2
                    })
                }
                radia_core::primitive::Primitive::RectangularParallelPiped { min, max } => {
                    serde_json::json!({
                        "type": "RectangularParallelPiped",
                        "min": [min.x, min.y, min.z],
                        "max": [max.x, max.y, max.z]
                    })
                }
                radia_core::primitive::Primitive::FiniteCylinder {
                    center,
                    direction,
                    radius2,
                    half_height,
                } => {
                    serde_json::json!({
                        "type": "FiniteCylinder",
                        "center": [center.x, center.y, center.z],
                        "direction": [direction.x, direction.y, direction.z],
                        "radius2": radius2,
                        "half_height": half_height
                    })
                }
            })
            .collect();

        let recognized_world = serde_json::json!({
            "primitives": prim_json,
            "cells": cell_json
        });

        let primitive_names: Vec<String> = sim_input
            .world
            .primitives
            .iter()
            .map(|p| p.name().to_string())
            .collect();

        Self {
            metadata,
            input_echo,
            physics_data,
            recognized_world: Some(recognized_world),
            primitive_names,
            results: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Converts and appends a single detector's `DetectorStats` to `self.results`.
    pub fn add_detector_stats(
        &mut self,
        position: [f32; 3],
        stats: &DetectorStats,
        conversion_factors: &[f32],
        intensity_by_group: &[f32],
    ) {
        let result = DetectorResult::from_stats(
            position,
            stats,
            &self.physics_data.energy_groups,
            conversion_factors,
            intensity_by_group,
        );
        self.results.push(result);
    }

    /// Serializes the full simulation report as pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Renders the report in the requested `ReportFormat`.
    pub fn render(&self, format: ReportFormat) -> Result<String, serde_json::Error> {
        match format {
            ReportFormat::Markdown => Ok(self.to_markdown()),
            ReportFormat::Json => self.to_json(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use radia_core::stats::EnergyGroupStats;

    #[test]
    fn test_detector_result_from_stats_scaling_and_negative_factors() {
        let mut stats = DetectorStats::new(2, 3);
        stats.segs[0].record(10.0);
        stats.segs[1].record(2.0);
        stats.segs[1].record(4.0);
        stats.buildup_freq[1] = 2;

        // Group 0: positive factors
        stats.groups[0] = EnergyGroupStats {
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
        // Group 1: negative conversion factor to verify min/max swap
        stats.groups[1] = EnergyGroupStats {
            count: 2,
            geo_att_sum: 3.0,
            geo_att_min: 1.0,
            geo_att_max: 2.0,
            buildup_sum: 2.0,
            buildup_min: 1.0,
            buildup_max: 1.0,
            geo_tot_sum: 3.0,
            geo_tot_min: 1.0,
            geo_tot_max: 2.0,
        };
        // Group 2: zero count (should be omitted)

        let res = DetectorResult::from_stats(
            [10.0, 0.0, 0.0],
            &stats,
            &[0.5, 1.0, 2.0],
            &[2.0, -3.0, 1.0],
            &[0.5, 0.5, 0.0],
        );

        assert_eq!(res.energy_group_details.len(), 2);
        let g0 = &res.energy_group_details[0];
        assert_eq!(g0.group_index, 0);
        assert_eq!(g0.energy_mev, 0.5);
        assert!((g0.uncollided_flux_sum - 1.5).abs() < 1e-6);
        assert!((g0.uncollided_flux_min - 0.5).abs() < 1e-6);
        assert!((g0.uncollided_flux_max - 1.0).abs() < 1e-6);
        assert!((g0.uncollided_dose_rate_sum - 3.0).abs() < 1e-6);
        assert!((g0.dose_rate_with_buildup_sum - 6.5).abs() < 1e-6);

        let g1 = &res.energy_group_details[1];
        assert_eq!(g1.group_index, 1);
        assert!((g1.uncollided_dose_rate_min - (-3.0)).abs() < 1e-6);
        assert!((g1.uncollided_dose_rate_max - (-1.5)).abs() < 1e-6);
        assert!((g1.dose_rate_with_buildup_min - (-3.0)).abs() < 1e-6);
        assert!((g1.dose_rate_with_buildup_max - (-1.5)).abs() < 1e-6);

        assert!((res.total_dose_rate_uncollided - (3.0 - 4.5)).abs() < 1e-6);
        assert!((res.total_dose_rate_with_buildup - (6.5 - 4.5)).abs() < 1e-6);
        assert_eq!(res.buildup_material_frequencies.get(&Some(0)), Some(&2));
        assert_eq!(res.ray_path_summary.len(), 2);
        assert_eq!(res.ray_path_summary[0].material_id, None);
        assert_eq!(res.ray_path_summary[1].material_id, Some(0));
        assert_eq!(res.ray_path_summary[1].segments, 2);

        let mut report = SimulationReport::default();
        report.physics_data.energy_groups = vec![0.5, 1.0, 2.0];
        report.results.push(res);
        let md = report.to_markdown();
        assert!(md.contains("#### Ray Path Summary (Aggregated)"));
        assert!(!md.contains("Opt. Thickness"));
        assert!(md.contains("Vacuum"));

        assert_eq!(report.render(ReportFormat::Markdown).unwrap(), md);
        let json = report.render(ReportFormat::Json).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["results"].as_array().unwrap().len(), 1);
        assert_eq!(
            parsed["physics_data"]["energy_groups"],
            serde_json::json!([0.5, 1.0, 2.0])
        );
    }
}
