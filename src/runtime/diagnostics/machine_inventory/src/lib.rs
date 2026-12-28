//! What machine this is: the CPU, memory, GPU and toolchain, whether Gufo runs
//! on it, and its fingerprint. `gufo diagnose` reports it; the C interface in
//! `include/gufo/machine_inventory.h` gives it to the C++ benchmarks.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod arch;
pub mod compatibility;
pub mod fingerprint;
pub mod host;
pub mod inventory;
mod scan;
pub mod sysfs;
mod text;

pub use compatibility::Compatibility;
pub use fingerprint::Fingerprint;
pub use host::Host;
pub use inventory::{GttAdvice, Inventory};
pub use sysfs::{CgroupRoom, Gtt, Sysfs};

#[cfg(test)]
mod tests;
