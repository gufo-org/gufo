//! The machine fingerprint: what a benchmark result depends on, and the
//! SHA-256 of its JSON as an ID to compare machines by.

use gufo_crypto::sha256::Sha256;

use crate::inventory::Inventory;
use crate::text::Json;

const SCHEMA: &str = "1.0.0";

/// The fields the ID covers.
#[derive(Debug, Clone, Copy)]
pub struct Canonical<'a> {
    pub schema_version: &'a [u8],
    pub cpp_standard: &'a [u8],
    pub cpu_architecture: &'a [u8],
    pub cpu_logical_cores: u32,
    pub cpu_model: &'a [u8],
    pub cpu_physical_cores: u32,
    pub cxx_compiler: &'a [u8],
    pub gpu_architecture: &'a [u8],
    pub gpu_compute_units: u32,
    pub gpu_driver: &'a [u8],
    pub gpu_name: &'a [u8],
    pub gpu_pci_id: &'a [u8],
    pub kernel_release: &'a [u8],
    pub memory_total_bytes: u64,
    pub memory_type: &'a [u8],
    pub rocm_version: &'a [u8],
}

impl Canonical<'_> {
    /// Every byte counts: another spelling is another ID.
    fn json(&self) -> Vec<u8> {
        let mut json = Json::new();
        json.text("cppStandard", self.cpp_standard);
        json.text("cpuArchitecture", self.cpu_architecture);
        json.value("cpuLogicalCores", self.cpu_logical_cores);
        json.text("cpuModel", self.cpu_model);
        json.value("cpuPhysicalCores", self.cpu_physical_cores);
        json.text("cxxCompiler", self.cxx_compiler);
        json.text("gpuArchitecture", self.gpu_architecture);
        json.value("gpuComputeUnits", self.gpu_compute_units);
        json.text("gpuDriver", self.gpu_driver);
        json.text("gpuName", self.gpu_name);
        json.text("gpuPciId", self.gpu_pci_id);
        json.text("kernelRelease", self.kernel_release);
        json.value("memoryTotalBytes", self.memory_total_bytes);
        json.text("memoryType", self.memory_type);
        json.text("rocmVersion", self.rocm_version);
        json.text("schemaVersion", self.schema_version);
        json.finish_bare()
    }

    pub fn id(&self) -> String {
        id_of(&self.json())
    }
}

fn id_of(canonical: &[u8]) -> String {
    let mut hash = Sha256::new();
    let digest = hash.update(canonical).and_then(|()| hash.finish());
    let digest = digest.expect("a new hash is not finished");
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[derive(Debug, Clone)]
pub struct Fingerprint<'a> {
    inventory: &'a Inventory,
    canonical: Vec<u8>,
    pub id: String,
}

impl<'a> Fingerprint<'a> {
    pub fn new(inventory: &'a Inventory) -> Self {
        let Inventory { cpu, memory, gpu, toolchain, .. } = inventory;
        let canonical = Canonical {
            schema_version: SCHEMA.as_bytes(),
            cpp_standard: toolchain.cpp_standard.as_bytes(),
            cpu_architecture: cpu.architecture.as_bytes(),
            cpu_logical_cores: cpu.logical_cores,
            cpu_model: &cpu.model_name,
            cpu_physical_cores: cpu.physical_cores,
            cxx_compiler: &toolchain.cxx_compiler,
            gpu_architecture: &gpu.architecture,
            gpu_compute_units: gpu.compute_units,
            gpu_driver: &gpu.driver,
            gpu_name: &gpu.name,
            gpu_pci_id: &gpu.pci_id,
            kernel_release: &toolchain.kernel_release,
            memory_total_bytes: memory.total_bytes,
            memory_type: memory.memory_type.as_bytes(),
            rocm_version: &toolchain.rocm_version,
        }
        .json();
        let id = id_of(&canonical);
        Self { inventory, canonical, id }
    }

    pub fn json(&self) -> Vec<u8> {
        let mut json = Json::new();
        json.text("schemaVersion", SCHEMA);
        json.text("fingerprintId", &self.id);
        json.raw("canonical", &self.canonical);
        json.finish()
    }

    pub fn human(&self) -> Vec<u8> {
        let Inventory { cpu, gpu, toolchain, .. } = self.inventory;
        let threads = format!(" ({} threads)\n", cpu.logical_cores);
        let units = format!(", {} CUs]\n", gpu.compute_units);
        [
            b"=== Machine Fingerprint ===\nFingerprint ID      : ",
            self.id.as_bytes(),
            b"\nTarget Platform     : ",
            &toolchain.target_platform,
            b" (",
            &toolchain.os_name,
            b" ",
            &toolchain.kernel_release,
            b")\nCPU Model           : ",
            &cpu.model_name,
            threads.as_bytes(),
            b"GPU Architecture    : ",
            &gpu.name,
            b" [",
            &gpu.architecture,
            units.as_bytes(),
            b"Pinned Toolchain    : ROCm ",
            &toolchain.rocm_version,
            b"\n",
        ]
        .concat()
    }
}
