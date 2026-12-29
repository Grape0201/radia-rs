use std::fmt::Write;

use crate::SimulationReport;

impl SimulationReport {
    /// Renders the full simulation report as GitHub-flavored Markdown.
    pub fn to_markdown(&self) -> String {
        let mut md = String::new();
        let _ = writeln!(md, "# radia-rs Simulation Report\n");

        let _ = writeln!(md, "## Metadata");
        let _ = writeln!(md, "- **Version:** {}", self.metadata.radia_rs_version);
        let _ = writeln!(md, "- **Timestamp:** {}", self.metadata.timestamp);
        let _ = writeln!(md, "- **OS:** {}", self.metadata.os);
        let _ = writeln!(
            md,
            "- **Input File Hash:** {}\n",
            self.metadata.input_file_hash
        );

        let _ = writeln!(md, "## Physics Summary");
        let _ = writeln!(
            md,
            "- **Cross Section Library:** {}",
            self.physics_data.cross_section_library
        );
        let _ = writeln!(
            md,
            "- **Buildup Library:** {}",
            self.physics_data.buildup_library
        );
        let _ = writeln!(
            md,
            "- **Conversion Factors:** {}\n",
            self.physics_data.conversion_factors
        );

        if let Some(world) = &self.recognized_world {
            let _ = writeln!(md, "## Recognized World Structure");

            if let Some(primitives) = world.get("primitives").and_then(|p| p.as_array()) {
                let _ = writeln!(md, "### Primitives");
                let _ = writeln!(md, "| Index | Type | Parameters |");
                let _ = writeln!(md, "|-------|------|------------|");
                for (i, p) in primitives.iter().enumerate() {
                    let p_type = p.get("type").and_then(|t| t.as_str()).unwrap_or("Unknown");
                    let p_name = if i < self.primitive_names.len() {
                        self.primitive_names[i].clone()
                    } else {
                        format!("Primitive_{}", i)
                    };
                    let mut params = Vec::new();
                    if let Some(obj) = p.as_object() {
                        for (k, v) in obj {
                            if k != "type" {
                                params.push(format!("{}: {}", k, v));
                            }
                        }
                    }
                    let _ = writeln!(
                        md,
                        "| {} ({}) | {} | {} |",
                        i,
                        p_name,
                        p_type,
                        params.join(", ")
                    );
                }
                let _ = writeln!(md);
            }

            if let Some(cells) = world.get("cells").and_then(|c| c.as_array()) {
                let _ = writeln!(md, "### Cells");
                let _ = writeln!(md, "| Index | Material | CSG Instructions (RPN) |");
                let _ = writeln!(md, "|-------|----------|------------------------|");
                for (i, c) in cells.iter().enumerate() {
                    let mat_id =
                        c.get("material_id").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let mat_name = if mat_id < self.physics_data.evaluated_materials.len() {
                        self.physics_data.evaluated_materials[mat_id].name.clone()
                    } else {
                        format!("Material_{}", mat_id)
                    };

                    let mut inst_strs = Vec::new();
                    if let Some(instructions) = c
                        .get("csg")
                        .and_then(|csg| csg.get("instructions"))
                        .and_then(|ins| ins.as_array())
                    {
                        for inst in instructions {
                            if let Some(s) = inst.as_str() {
                                inst_strs.push(s.to_string());
                            } else if let Some(obj) = inst.as_object() {
                                for (k, v) in obj {
                                    if k == "PushPrimitive" {
                                        if let Some(id) = v.as_u64() {
                                            let id = id as usize;
                                            let name = if id < self.primitive_names.len() {
                                                self.primitive_names[id].clone()
                                            } else {
                                                format!("{}", id)
                                            };
                                            inst_strs.push(format!("{}({})", k, name));
                                        } else {
                                            inst_strs.push(format!("{}({:?})", k, v));
                                        }
                                    } else {
                                        inst_strs.push(format!("{}({})", k, v));
                                    }
                                }
                            }
                        }
                    }
                    let _ = writeln!(md, "| {} | {} | {} |", i, mat_name, inst_strs.join(" "));
                }
                let _ = writeln!(md);
            }
        }

        if !self.physics_data.evaluated_materials.is_empty() {
            let _ = writeln!(md, "## Evaluated Material Properties");
            for mat in &self.physics_data.evaluated_materials {
                let _ = writeln!(md, "### {} (Density: {:.3} g/cm^3)", mat.name, mat.density);
                let _ = writeln!(md, "**Composition:**");
                let mut comp_strs: Vec<_> = mat.composition.iter().collect();
                comp_strs.sort_by_key(|tuple| *tuple.0);
                let formatted_comps: Vec<String> = comp_strs
                    .into_iter()
                    .map(|(z, frac)| format!("Z={} ({:.2}%)", z, frac * 100.0))
                    .collect();
                let _ = writeln!(md, "- {}\n", formatted_comps.join(", "));

                let _ = writeln!(
                    md,
                    "| Energy (MeV) | $\\mu$ (cm$^{{-1}}$) | Buildup Model |"
                );
                let _ = writeln!(md, "|--------------|-------------------|---------------|");
                for (ig, &energy) in self.physics_data.energy_groups.iter().enumerate() {
                    let _ = writeln!(
                        md,
                        "| {:.3} | {:.4e} | {} |",
                        energy, mat.mu_by_group[ig], mat.buildup_by_group[ig]
                    );
                }
                let _ = writeln!(md);
            }
        }

        if !self.warnings.is_empty() {
            let _ = writeln!(md, "## Warnings");
            for w in &self.warnings {
                let _ = writeln!(md, "- {}", w);
            }
            let _ = writeln!(md);
        }

        let _ = writeln!(md, "## Results");
        if self.results.is_empty() {
            let _ = writeln!(md, "No results collected.");
        } else {
            for (i, res) in self.results.iter().enumerate() {
                let _ = writeln!(
                    md,
                    "### Detector {} at `[{:.3}, {:.3}, {:.3}]`",
                    i + 1,
                    res.position[0],
                    res.position[1],
                    res.position[2]
                );

                let mut buildup_parts = Vec::new();
                let total_freq: usize = res.buildup_material_frequencies.values().sum();

                let mut sorted_freqs: Vec<_> = res.buildup_material_frequencies.iter().collect();
                sorted_freqs.sort_by_key(|&(_, count)| std::cmp::Reverse(count));

                for (&mid, count) in sorted_freqs {
                    let freq = (*count as f32 / total_freq as f32) * 100.0;
                    let m_name = match mid {
                        Some(id) if id < self.physics_data.evaluated_materials.len() => {
                            self.physics_data.evaluated_materials[id].name.clone()
                        }
                        Some(id) => format!("Material_{}", id),
                        None => "Vacuum".to_string(),
                    };
                    buildup_parts.push(format!("{} ({:.1}%)", m_name, freq));
                }

                let _ = writeln!(md, "- **Buildup Material:** {}", buildup_parts.join(", "));
                let _ = writeln!(
                    md,
                    "- **Total Dose Rate (Uncollided):** {:.6e}",
                    res.total_dose_rate_uncollided
                );
                let _ = writeln!(
                    md,
                    "- **Total Dose Rate (with Buildup):** {:.6e}\n",
                    res.total_dose_rate_with_buildup
                );

                if !res.energy_group_details.is_empty() {
                    let _ = writeln!(md, "#### Energy Group Details (Aggregated)");
                    let _ = writeln!(
                        md,
                        "| Group | Energy (MeV) | Segments | Uncollided Flux (Avg/Min/Max) | Buildup Factor (Avg/Min/Max) | Dose Rate (Unc.) (Avg/Min/Max) | Dose Rate (Total) (Avg/Min/Max) |"
                    );
                    let _ = writeln!(
                        md,
                        "|-------|--------------|----------|-------------------------------|------------------------------|--------------------------------|---------------------------------|"
                    );

                    for eg in &res.energy_group_details {
                        let count = eg.count as f32;
                        let energy = self
                            .physics_data
                            .energy_groups
                            .get(eg.group_index)
                            .copied()
                            .unwrap_or(eg.energy_mev);
                        let _ = writeln!(
                            md,
                            "| {} | {:.3} | {} | {:.2e} / {:.2e} / {:.2e} | {:.2e} / {:.2e} / {:.2e} | {:.2e} / {:.2e} / {:.2e} | {:.2e} / {:.2e} / {:.2e} |",
                            eg.group_index,
                            energy,
                            eg.count,
                            eg.uncollided_flux_sum / count,
                            eg.uncollided_flux_min,
                            eg.uncollided_flux_max,
                            eg.buildup_factor_sum / count,
                            eg.buildup_factor_min,
                            eg.buildup_factor_max,
                            eg.uncollided_dose_rate_sum / count,
                            eg.uncollided_dose_rate_min,
                            eg.uncollided_dose_rate_max,
                            eg.dose_rate_with_buildup_sum / count,
                            eg.dose_rate_with_buildup_min,
                            eg.dose_rate_with_buildup_max
                        );
                    }
                    let _ = writeln!(md);
                }

                if !res.ray_path_summary.is_empty() {
                    let total_phys: f32 = res
                        .ray_path_summary
                        .iter()
                        .map(|seg| seg.physical_thickness_sum)
                        .sum();

                    let _ = writeln!(md, "#### Ray Path Summary (Aggregated)");
                    let _ = writeln!(
                        md,
                        "| Material | Proportion (%) | Phys. Thickness (Avg/Min/Max) |"
                    );
                    let _ = writeln!(
                        md,
                        "|----------|----------------|-------------------------------|"
                    );

                    for seg in &res.ray_path_summary {
                        let count = seg.segments as f32;
                        let proportion = if total_phys > 0.0 {
                            (seg.physical_thickness_sum / total_phys) * 100.0
                        } else {
                            0.0
                        };

                        let avg_phys = seg.physical_thickness_sum / count;

                        let display_name = match seg.material_id {
                            Some(id) if id < self.physics_data.evaluated_materials.len() => {
                                self.physics_data.evaluated_materials[id].name.clone()
                            }
                            Some(_) => seg.material_name.clone(),
                            None => "Vacuum".to_string(),
                        };

                        let _ = writeln!(
                            md,
                            "| {} | {:.2}% | {:.2e} / {:.2e} / {:.2e} |",
                            display_name,
                            proportion,
                            avg_phys,
                            seg.physical_thickness_min,
                            seg.physical_thickness_max
                        );
                    }
                    let _ = writeln!(md);
                }
            }
        }

        md
    }
}
