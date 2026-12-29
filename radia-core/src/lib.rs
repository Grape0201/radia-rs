pub mod buildup;
pub mod constants;
pub mod csg;
pub mod kernel;
pub mod mass_attenuation;
pub mod physics;
pub mod primitive;
pub(crate) mod simd_math;
pub mod source;
pub mod stats;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
