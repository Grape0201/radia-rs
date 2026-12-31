# radia-core

The core library for the `radia-rs` photon shielding simulation engine.

## Module Overview

- `csg/`: Constructive Solid Geometry (CSG) engine.
  - `csg/logic.rs`: Pure discrete RPN validation, reference evaluation, abstract-interpretation compiler, and multi-backend bitmask evaluator with direct-mapped cache.
  - `csg/sweep.rs`: Event bit-packing, branchless small sorting networks, and sweep-line ray segmentation.
  - `csg/mod.rs`: `PrimitiveStorage` and `World` validation.
- `primitive/`: Convex geometric primitives and SIMD-accelerated SoA batched intersections.
  - `primitive/batch.rs`: `RayBatch64`, `RayEventMasks`, event mask classification, and bundle AABB disjoint check.
  - `primitive/sphere.rs`, `primitive/rpp.rs`, `primitive/cylinder.rs`: Batched Sphere, RPP, and FiniteCylinder intersection kernels.
- `kernel/`: Point Kernel dose-rate engine (serial & `rayon` parallel, with or without detailed statistics).
  - `kernel/buildup_select.rs`: Multi-layer buildup material selection state machine (`LastTwoBlocks`) and rule.
  - `kernel/eval.rs`: Batched SIMD optical-thickness computation and dose/stats evaluators.
- `stats.rs`: Flat, mergeable statistics accumulators (`SegStats`, `EnergyGroupStats`, `DetectorStats`).
- `physics.rs`: `MaterialPhysicsTable`, `PreparedBuildup`, and verified piecewise-cubic Chebyshev LUT (`BuildupCubicLut`).
- `buildup.rs`: Buildup factor models (`Constant`, `Taylor`, `Berger`, ANSI/ANS-6.4.3 `GeometricProgression`, `Table`) and log-linear interpolation (`GPBuildupProvider`).
- `mass_attenuation.rs`: Material composition and mass attenuation provider traits.
- `source.rs`: Volumetric source discretization (`generate_cylinder_source`, `generate_cuboid_source`, `generate_sphere_source`).
- `simd_math.rs`: Portable 4-wide/8-wide SIMD vectors (NEON / SSE2 / AVX2+FMA / scalar) and fast transcendental math.
- `constants.rs`: Precision and tolerance constants (`EPSILON`, `EPSILON2`, `T_EPSILON`, `O_EPSILON`, `E_EPSILON`).

## Formal Specification Docs

Detailed mathematical specifications, preconditions, invariants, and candidate theorems prepared for formal verification (Lean 4) live in [`docs/spec/`](docs/spec/00_overview.md):

- [00_overview.md](docs/spec/00_overview.md) — Pipeline, units, constants, and V&V boundaries
- [01_csg.md](docs/spec/01_csg.md) — CSG RPN logic, compiler, evaluator, and cache
- [02_ray_segmentation.md](docs/spec/02_ray_segmentation.md) — Primitive intersections, culling, event masks, and sweep-line segmentation
- [03_kernel_and_stats.md](docs/spec/03_kernel_and_stats.md) — Point-kernel dose evaluation, buildup selection, generation stamps, and stats monoid laws
- [04_physics_and_buildup.md](docs/spec/04_physics_and_buildup.md) — Attenuation coefficients, buildup models, interpolation, and LUT/SIMD accuracy contracts
- [05_source.md](docs/spec/05_source.md) — Volumetric source discretization and intensity conservation
