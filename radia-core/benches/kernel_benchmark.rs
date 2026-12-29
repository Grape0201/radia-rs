use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use glam::Vec3A;
use pprof::criterion::{Output, PProfProfiler};
use radia_core::buildup::GPBuildupProvider;
use radia_core::csg::{Cell, FlatCSG, Instruction, World};
use radia_core::kernel::{
    calculate_dose_rate, calculate_dose_rate_parallel, calculate_dose_rate_with_stats,
    calculate_dose_rate_with_stats_parallel,
};
use radia_core::mass_attenuation::{DummyProvider, MaterialDef, MaterialRegistry};
use radia_core::primitive::Primitive;
use radia_core::source::{PointSource, generate_sphere_source};
use std::collections::HashMap;
use std::hint::black_box;

fn config_with_profiler() -> Criterion {
    Criterion::default().with_profiler(PProfProfiler::new(100, Output::Flamegraph(None)))
}

fn generate_test_environment() -> (
    World,
    radia_core::physics::MaterialPhysicsTable,
    Vec<PointSource>,
    Vec<f32>,
    Vec<f32>,
) {
    // 1. Setup Materials (Water and Iron)
    let mut water_composition = HashMap::new();
    water_composition.insert(1, 0.111); // Hydrogen
    water_composition.insert(8, 0.889); // Oxygen
    let water = MaterialDef::new(water_composition, 1.0);

    let mut iron_composition = HashMap::new();
    iron_composition.insert(26, 1.0); // Iron (weight fraction)
    let iron = MaterialDef::new(iron_composition, 7.874);

    let mut registry = MaterialRegistry::new(); // Assuming MaterialRegistry::new() exists
    registry.insert("Water".to_string(), water);
    registry.insert("Iron".to_string(), iron);

    let material_names = Vec::from(["Water".to_string(), "Iron".to_string()]);
    let buildup_alias_map = HashMap::from([
        ("Water".to_string(), "DummyMaterial".to_string()),
        ("Iron".to_string(), "DummyMaterial".to_string()),
    ]);
    let energy_groups = vec![0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0];

    // 2. Setup Physics (Attenuation and Buildup)
    let mut gp_provider = GPBuildupProvider::new();
    let dummy_params = vec![
        radia_core::buildup::GPParams {
            energy_mev: 0.5,
            a: 0.1,
            b: 2.0,
            c: 0.5,
            d: 0.05,
            xk: 14.0,
        },
        radia_core::buildup::GPParams {
            energy_mev: 1.0,
            a: 0.12,
            b: 2.1,
            c: 0.53,
            d: 0.04,
            xk: 14.4,
        },
        radia_core::buildup::GPParams {
            energy_mev: 10.0,
            a: 0.2,
            b: 1.3,
            c: 0.9,
            d: 0.01,
            xk: 13.5,
        },
    ];
    gp_provider.insert_data("DummyMaterial".to_string(), dummy_params);

    let physics_table = radia_core::physics::MaterialPhysicsTable::generate(
        &material_names,
        &buildup_alias_map,
        &registry,
        &energy_groups,
        &DummyProvider,
        &gp_provider,
    )
    .expect("Failed to generate physics table");

    // 3. Setup Geometry (Nested Spheres: Inner Iron core, Outer Water shell)
    let mut world = World {
        primitives: radia_core::csg::PrimitiveStorage::new(),
        cells: vec![],
    };

    let inner_sphere = Primitive::Sphere {
        center: Vec3A::ZERO,
        radius2: 10.0 * 10.0,
    };
    let outer_sphere = Primitive::Sphere {
        center: Vec3A::ZERO,
        radius2: 50.0 * 50.0,
    };

    world.primitives.add(inner_sphere);
    world.primitives.add(outer_sphere);

    // Cell 0: Iron core (material index 1)
    world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![Instruction::PushPrimitive(0)],
        },
        material_id: 1,
    });
    // Cell 1: Water shell (material index 0)
    world.cells.push(Cell {
        material_id: 0,
        csg: FlatCSG {
            instructions: vec![
                Instruction::PushPrimitive(1),
                Instruction::PushPrimitive(0),
                Instruction::Difference,
            ],
        },
    });
    world.validate().unwrap();

    // 4. Setup Sources (e.g. 1000 points arranged in a grid inside the core)
    let sources = generate_sphere_source(Vec3A::ZERO, 9.0, 10, 10, 10, 1.0);

    // 5. Setup Conversion Factors and Intensity
    let conversion_factors = vec![1.0; energy_groups.len()];
    let intensity_by_group = vec![1.0 / energy_groups.len() as f32; energy_groups.len()];

    (
        world,
        physics_table,
        sources,
        conversion_factors,
        intensity_by_group,
    )
}

fn benchmark_single(c: &mut Criterion) {
    let (world, physics_table, sources, conversion_factors, intensity_by_group) =
        generate_test_environment();
    let detector_position = Vec3A::new(100.0, 0.0, 0.0);

    c.bench_function("calculate_dose_rate", |b| {
        b.iter(|| {
            calculate_dose_rate(
                black_box(&physics_table),
                black_box(&world),
                black_box(&conversion_factors),
                black_box(&intensity_by_group),
                black_box(detector_position),
                black_box(&sources),
            )
        })
    });

    c.bench_function("calculate_dose_rate_with_stats", |b| {
        b.iter(|| {
            calculate_dose_rate_with_stats(
                black_box(&physics_table),
                black_box(&world),
                black_box(&conversion_factors),
                black_box(&intensity_by_group),
                black_box(detector_position),
                black_box(&sources),
            )
        })
    });
}

fn benchmark_parallel(c: &mut Criterion) {
    let (world, physics_table, sources, conversion_factors, intensity_by_group) =
        generate_test_environment();
    let detector_position = Vec3A::new(100.0, 0.0, 0.0);

    let mut group = c.benchmark_group("Parallel_Dose_Calculation");
    let chunk_sizes = [10, 50, 100, 500, 1000];

    for &size in &chunk_sizes {
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &s| {
            b.iter(|| {
                calculate_dose_rate_parallel(
                    black_box(&physics_table),
                    &world,
                    &conversion_factors,
                    &intensity_by_group,
                    detector_position,
                    &sources,
                    s,
                )
            });
        });
    }
    group.finish();
}

fn generate_large_env(
    no_buildup: bool,
    nd_r: usize,
    nd_theta: usize,
    nd_phi: usize,
) -> (
    World,
    radia_core::physics::MaterialPhysicsTable,
    Vec<PointSource>,
    Vec<f32>,
    Vec<f32>,
) {
    let mut water_composition = HashMap::new();
    water_composition.insert(1, 0.111);
    water_composition.insert(8, 0.889);
    let water = MaterialDef::new(water_composition, 1.0);

    let mut iron_composition = HashMap::new();
    iron_composition.insert(26, 1.0);
    let iron = MaterialDef::new(iron_composition, 7.874);

    let mut registry = MaterialRegistry::new();
    registry.insert("Water".to_string(), water);
    registry.insert("Iron".to_string(), iron);

    let material_names = Vec::from(["Water".to_string(), "Iron".to_string()]);
    let alias = if no_buildup { "none" } else { "DummyMaterial" };
    let buildup_alias_map = HashMap::from([
        ("Water".to_string(), alias.to_string()),
        ("Iron".to_string(), alias.to_string()),
    ]);
    let energy_groups = vec![0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0];

    let mut gp_provider = GPBuildupProvider::new();
    let dummy_params = vec![
        radia_core::buildup::GPParams {
            energy_mev: 0.5,
            a: 0.1,
            b: 2.0,
            c: 0.5,
            d: 0.05,
            xk: 14.0,
        },
        radia_core::buildup::GPParams {
            energy_mev: 1.0,
            a: 0.12,
            b: 2.1,
            c: 0.53,
            d: 0.04,
            xk: 14.4,
        },
        radia_core::buildup::GPParams {
            energy_mev: 10.0,
            a: 0.2,
            b: 1.3,
            c: 0.9,
            d: 0.01,
            xk: 13.5,
        },
    ];
    gp_provider.insert_data("DummyMaterial".to_string(), dummy_params);

    let physics_table = radia_core::physics::MaterialPhysicsTable::generate(
        &material_names,
        &buildup_alias_map,
        &registry,
        &energy_groups,
        &DummyProvider,
        &gp_provider,
    )
    .expect("Failed to generate physics table");

    let mut world = World {
        primitives: radia_core::csg::PrimitiveStorage::new(),
        cells: vec![],
    };
    world.primitives.add(Primitive::Sphere {
        center: Vec3A::ZERO,
        radius2: 10.0 * 10.0,
    });
    world.primitives.add(Primitive::Sphere {
        center: Vec3A::ZERO,
        radius2: 50.0 * 50.0,
    });
    world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![Instruction::PushPrimitive(0)],
        },
        material_id: 1,
    });
    world.cells.push(Cell {
        material_id: 0,
        csg: FlatCSG {
            instructions: vec![
                Instruction::PushPrimitive(1),
                Instruction::PushPrimitive(0),
                Instruction::Difference,
            ],
        },
    });
    world.validate().unwrap();

    let sources = generate_sphere_source(Vec3A::ZERO, 9.0, nd_r, nd_theta, nd_phi, 1.0);
    let conversion_factors = vec![1.0; energy_groups.len()];
    let intensity_by_group = vec![1.0 / energy_groups.len() as f32; energy_groups.len()];

    (
        world,
        physics_table,
        sources,
        conversion_factors,
        intensity_by_group,
    )
}

fn benchmark_realistic_workloads(c: &mut Criterion) {
    let detector_position = Vec3A::new(100.0, 0.0, 0.0);
    let mut group = c.benchmark_group("Realistic_100k");

    // 100k sources with G-P buildup (parallel)
    let (world_gp, phys_gp, sources_gp, cf_gp, ibg_gp) = generate_large_env(false, 20, 50, 100);
    group.bench_function("100k_sphere_gp_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_parallel(
                black_box(&phys_gp),
                &world_gp,
                &cf_gp,
                &ibg_gp,
                detector_position,
                &sources_gp,
                4096,
            )
        })
    });

    group.bench_function("100k_sphere_gp_with_stats_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_with_stats_parallel(
                black_box(&phys_gp),
                &world_gp,
                &cf_gp,
                &ibg_gp,
                detector_position,
                &sources_gp,
                4096,
            )
        })
    });

    // 100k sources without buildup (parallel)
    let (world_no, phys_no, sources_no, cf_no, ibg_no) = generate_large_env(true, 20, 50, 100);
    group.bench_function("100k_sphere_no_buildup_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_parallel(
                black_box(&phys_no),
                &world_no,
                &cf_no,
                &ibg_no,
                detector_position,
                &sources_no,
                4096,
            )
        })
    });

    group.bench_function("100k_sphere_no_buildup_with_stats_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_with_stats_parallel(
                black_box(&phys_no),
                &world_no,
                &cf_no,
                &ibg_no,
                detector_position,
                &sources_no,
                4096,
            )
        })
    });

    // 100k sources, 5-layer cylindrical cask (parallel, no buildup)
    let mut cask_world = World {
        primitives: radia_core::csg::PrimitiveStorage::new(),
        cells: vec![],
    };
    let radii = [50.0f32, 55.0, 70.0, 90.0, 95.0];
    let heights = [200.0f32, 205.0, 220.0, 240.0, 245.0];
    for i in 0..5 {
        cask_world.primitives.add(Primitive::FiniteCylinder {
            center: Vec3A::ZERO,
            direction: Vec3A::Z,
            radius2: radii[i] * radii[i],
            half_height: heights[i],
        });
    }
    cask_world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![Instruction::PushPrimitive(0)],
        },
        material_id: 0,
    });
    for i in 1..5 {
        cask_world.cells.push(Cell {
            csg: FlatCSG {
                instructions: vec![
                    Instruction::PushPrimitive(i),
                    Instruction::PushPrimitive(i - 1),
                    Instruction::Difference,
                ],
            },
            material_id: i % 2,
        });
    }
    cask_world.validate().unwrap();
    let cask_sources = radia_core::source::generate_cylinder_source(
        Vec3A::new(0.0, 0.0, -190.0),
        Vec3A::new(0.0, 0.0, 380.0),
        45.0,
        50,
        100,
        20,
        1.0,
    );
    let cask_det = Vec3A::new(195.0, 0.0, 0.0);
    group.bench_function("100k_cask_5cyl_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_parallel(
                black_box(&phys_no),
                &cask_world,
                &cf_no,
                &ibg_no,
                cask_det,
                &cask_sources,
                4096,
            )
        })
    });

    // 100k sources, RPP hot cell (parallel, no buildup)
    let mut hc_world = World {
        primitives: radia_core::csg::PrimitiveStorage::new(),
        cells: vec![],
    };
    hc_world.primitives.add(Primitive::RectangularParallelPiped {
        min: Vec3A::new(-200.0, -200.0, -200.0),
        max: Vec3A::new(200.0, 200.0, 200.0),
    });
    hc_world.primitives.add(Primitive::RectangularParallelPiped {
        min: Vec3A::new(200.0, -200.0, -200.0),
        max: Vec3A::new(300.0, 200.0, 200.0),
    });
    hc_world.primitives.add(Primitive::RectangularParallelPiped {
        min: Vec3A::new(200.0, -50.0, -50.0),
        max: Vec3A::new(300.0, 50.0, 50.0),
    });
    hc_world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![Instruction::PushPrimitive(0)],
        },
        material_id: 0,
    });
    hc_world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![
                Instruction::PushPrimitive(1),
                Instruction::PushPrimitive(2),
                Instruction::Difference,
            ],
        },
        material_id: 1,
    });
    hc_world.cells.push(Cell {
        csg: FlatCSG {
            instructions: vec![Instruction::PushPrimitive(2)],
        },
        material_id: 0,
    });
    hc_world.validate().unwrap();
    let hc_sources = radia_core::source::generate_cuboid_source(
        -50.0, 50.0, -50.0, 50.0, -50.0, 50.0, 50, 50, 40, 1.0,
    );
    let hc_det = Vec3A::new(310.0, 100.0, 0.0);
    group.bench_function("100k_hot_cell_rpp_parallel", |b| {
        b.iter(|| {
            calculate_dose_rate_parallel(
                black_box(&phys_no),
                &hc_world,
                &cf_no,
                &ibg_no,
                hc_det,
                &hc_sources,
                4096,
            )
        })
    });

    group.finish();
}

criterion_group!(
    name = benches;
    config = config_with_profiler();
    // config = Criterion::default();
    targets = benchmark_single, benchmark_parallel, benchmark_realistic_workloads
);
criterion_main!(benches);
