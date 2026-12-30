# radia-rs Public-Benchmark Validation Suite

Self-contained verification and validation suite for `radia-rs` using publicly available photon shielding standards, handbooks, and OpenMC Monte Carlo reference matrices.

## Quick Start

```bash
python3 validation/run_validation.py
```

Options:
- `--no-build`: reuse an existing `target/release/radia-cli` binary without rebuilding.

The script runs all 5 tiers via `radia-cli --collector detailed`, checks every required criterion, prints a summary to stdout, and writes `validation/validation_report.md` (gitignored, generated locally). It uses only the Python 3 standard library and requires no internet access at runtime.

## Buildup Data (Local Only, Gitignored under `data/`)

To avoid committing full buildup-factor tables to the repository, both buildup datasets are kept locally under the gitignored `data/` directory (alongside `data/elements.json` and `data/compositions.json`):

- **`data/buildup.json`** — **ANSI/ANS-6.4.3-1991** Geometric Progression (G-P) exposure buildup coefficients (`energy_mev`, `a`, `b`, `c`, `d`, `xk`), loaded automatically by `radia-cli`:
  - **Water, Concrete (NBS), Iron, Lead:** D. K. Trubey, *NUREG/CR-5740 (ORNL/RSIC-49/R1)*, 1991, OSTI ID `5441669`, Table 5.1 (Exposure G-P coefficients; cross-verified against 1,696 Table 3 points).
  - **Air:** NUREG/CR-5740 Table 5.1 (for air, exposure and energy-absorption buildup coincide; cross-verified against 400 Table 4 points).
  - **Tungsten:** ANSI/ANS-6.4.3-1991 (ORNL/RSIC-49) via `CormacThomas/shielding-attenuation` (Apache-2.0), 24 energies (0.015–10 MeV).
- **`data/ans643_table3_exposure.json`** — NUREG/CR-5740 Table 3 / Table 4 reference points used by Tier 2. If this file is not present locally, `run_validation.py` skips Tier 2 gracefully instead of failing.

## Validation Tiers

| Tier | Directory | Reference Source | What It Validates | Pass Criterion |
|------|-----------|------------------|-------------------|----------------|
| 1 | `cases/01_analytical/` | CNSC Booklet v4.0 (2017) + ICRP-116 Table A.1; independent numerical integrals | Unshielded Cs-137 & Co-60 dose-rate constants, self-absorbing sphere, cylinder + slab CSG/quadrature | `<= 2.0%` (CNSC), `<= 1.0%` (integrals) |
| 2 | `cases/02_ans643_buildup/` | NUREG/CR-5740 (ORNL/RSIC-49/R1) Table 3 / Table 4 (117 points, 1–40 mfp) | End-to-end G-P formula, `data/buildup.json`, `BuildupCubicLut`, and `elements.json` $\mu$ lookup | `<= max(max_dev_pct + 1.0%, 2.0%)` |
| 3 | `cases/03_tvl_hvl/` | CNSC Radionuclide Information Booklet v4.0 (2017); NCRP-49 | Broad-beam HVL1/HVL2/TVL1/TVL2 attenuation for Cs-137 & Co-60 in Pb, Fe, Concrete | Monotonic + `TVL1+TVL2` effective thickness err `<= 10%` (`HVL1/HVL2/TVL1` informational) |
| 4 | `cases/04_ans661_tank/` | ANSI/ANS-6.6.1 Reference Problem II.1 & MicroShield | Large water-filled cylindrical tank in air (0.8 MeV, 12 ft × 35 ft) | `20 ft` & `50 ft` within ANS-6.6.1 range & `<= 15%` of MicroShield (`200/500 ft` informational) |
| 5 | `cases/05_openmc_spheres/` | `CormacThomas/shielding-attenuation` v1.14 (Apache-2.0, OpenMC 5M histories) | Concentric spherical shells (Pb, W, Concrete, Water; 1–10 mfp) | Uncollided `<= 1.0%` (all 8); G-P `<= 2.0%` (Tungsten & Water; Lead/Concrete informational due to EBF vs EABF/edition difference) |

## Known Modeling Limits (Informational Comparisons)

- **CNSC Booklet v4.0 small depths (`HVL1`):** CNSC does not publish its exact dose quantity, concrete composition, or conservatism margins, and shows a systematic offset at `HVL1` in Lead and Iron relative to point-kernel ANSI/ANS-6.4.3 / LSPBF calculations. At `TVL1+TVL2` (100× attenuation), all 6 cases agree within `10%`.
- **ANSI/ANS-6.6.1 far-field (`200 ft`, `500 ft`):** Straight-line point-kernel codes omit skyshine / large-angle air scatter, which becomes significant at hundreds of feet.
- **OpenMC finite spherical shells vs infinite-medium G-P:** Infinite-medium G-P buildup assumes backscatter from beyond the detector/outer boundary and no finite-slab leakage, so point-kernel G-P values typically exceed finite-shell Monte Carlo in low-Z media (Water, Concrete) while tracking closely in Lead. Also note that `CormacThomas/shielding-attenuation` uses NUREG/CR-5740 Energy-Absorption (EABF) G-P coefficients for Concrete and a different Lead table edition, whereas `data/buildup.json` consistently uses NUREG/CR-5740 Table 5.1 Exposure (EBF) coefficients.
