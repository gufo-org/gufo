//! The machine: the kernel's files and what the host adds, merged.

use crate::arch;
use crate::host::{Hip, HipDevice, Host};
use crate::sysfs::{Card, Gtt, Sysfs};
use crate::text::Json;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

#[derive(Debug, Clone)]
pub struct Cpu {
    pub model_name: Vec<u8>,
    pub vendor: Vec<u8>,
    pub architecture: &'static str,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub numa_nodes: u32,
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct Memory {
    /// The host's physical memory, also in a container whose `/proc/meminfo`
    /// reports its limit.
    pub total_bytes: u64,
    /// The process's cgroup v2 memory limit; 0 without one.
    pub cgroup_limit_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
    pub memory_type: &'static str,
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct Gpu {
    pub name: Vec<u8>,
    pub architecture: Vec<u8>,
    pub raw_arch_name: Vec<u8>,
    pub compute_units: u32,
    pub total_memory_bytes: u64,
    pub driver: Vec<u8>,
    pub pci_id: Vec<u8>,
    pub pci_slot: Vec<u8>,
    pub power_mode: Vec<u8>,
    /// HIP's index of the described card, so that `ROCR_VISIBLE_DEVICES` can
    /// name it: inference runs on device 0. `None` when no HIP device matches.
    pub hip_device_index: Option<usize>,
    pub gtt: Option<Gtt>,
    pub clock_state: &'static str,
    pub edge_temperature: Option<String>,
    pub availability: Vec<u8>,
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct Toolchain {
    pub os_name: Vec<u8>,
    pub target_platform: Vec<u8>,
    pub kernel_release: Vec<u8>,
    pub amdgpu_status: &'static str,
    pub rocm_version: Vec<u8>,
    pub cxx_compiler: Vec<u8>,
    pub cpp_standard: &'static str,
    pub source: &'static str,
}

#[derive(Debug, Clone)]
pub struct Inventory {
    pub cpu: Cpu,
    pub memory: Memory,
    pub gpu: Gpu,
    pub toolchain: Toolchain,
    pub engine_revision: Vec<u8>,
}

/// GTT against the size docs/install/host.md recommends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GttAdvice {
    pub total_bytes: u64,
    pub used_bytes: u64,
    /// 0 when unknown.
    pub vram_bytes: u64,
    pub recommended_bytes: u64,
    /// More than 1 GiB below it; the slack absorbs MiB rounding of
    /// `amdgpu.gttsize`.
    pub below_recommended: bool,
    /// The BIOS reserves more than 1 GiB above the 512 MiB minimum. The
    /// reserve is missing from RAM, so a GTT derived from RAM would stay
    /// small: it is the setting to change first (#2105).
    pub bios_reserve: bool,
}

impl Inventory {
    pub fn collect(sysfs: &Sysfs, host: &Host) -> Self {
        let linux = host.os_name.eq_ignore_ascii_case(b"linux");
        let cpu = cpu(sysfs, host, linux);
        let mut memory = memory(sysfs, host, linux);
        let gpu = gpu(sysfs, &host.hip, linux, &mut memory.memory_type);
        // Without an amdgpu module to inspect, the display driver is loaded
        // when HIP enumerates the device.
        let loaded = linux || gpu.availability == b"available";
        let toolchain = Toolchain {
            os_name: host.os_name.clone(),
            target_platform: [
                cpu.architecture.as_bytes(),
                b"-",
                &host.os_name.to_ascii_lowercase(),
            ]
            .concat(),
            kernel_release: host.kernel_release.clone().unwrap_or_else(|| b"unknown".to_vec()),
            amdgpu_status: if loaded { "loaded" } else { "unavailable" },
            rocm_version: host.rocm_version.clone(),
            cxx_compiler: host.cxx_compiler.clone(),
            cpp_standard: "C++20",
            source: if linux { "Nix Toolchain Pins + Linux UAPI" } else { "HIP runtime" },
        };
        Self { cpu, memory, gpu, toolchain, engine_revision: host.engine_revision.clone() }
    }

    pub fn supported_gpu(&self) -> bool {
        arch::is_rdna35(&self.gpu.architecture) || arch::is_rdna3(&self.gpu.architecture)
    }

    /// Empty for an unsupported GPU.
    pub fn product(&self) -> &'static str {
        if !self.supported_gpu() {
            return "";
        }
        arch::product(&self.gpu.architecture, &self.gpu.name, &self.cpu.model_name)
    }

    /// `None` when the driver reports no GTT or the RAM is unknown.
    pub fn gtt_advice(&self) -> Option<GttAdvice> {
        let gtt = self.gpu.gtt.filter(|_| self.memory.total_bytes != 0)?;
        let recommended_bytes = self.memory.total_bytes.saturating_sub(4 * GIB);
        Some(GttAdvice {
            total_bytes: gtt.total_bytes,
            used_bytes: gtt.used_bytes,
            vram_bytes: gtt.vram_bytes,
            recommended_bytes,
            below_recommended: gtt.total_bytes.wrapping_add(GIB) < recommended_bytes,
            // A discrete card's VRAM is its own memory, not a reserve.
            bios_reserve: self.supported_gpu() && gtt.vram_bytes > 512 * MIB + GIB,
        })
    }

    pub fn json(&self) -> Vec<u8> {
        let Self { cpu, memory, gpu, toolchain, .. } = self;
        let mut json = Json::new();
        json.open(b"cpu");
        json.text("modelName", &cpu.model_name);
        json.text("vendor", &cpu.vendor);
        json.text("architecture", cpu.architecture);
        json.value("logicalCores", cpu.logical_cores);
        json.value("physicalCores", cpu.physical_cores);
        json.value("numaNodes", cpu.numa_nodes);
        json.text("source", cpu.source);
        json.close();
        json.open(b"memory");
        json.value("totalBytes", memory.total_bytes);
        json.value("availableBytes", memory.available_bytes);
        json.value("freeBytes", memory.free_bytes);
        if memory.cgroup_limit_bytes != 0 {
            json.value("cgroupLimitBytes", memory.cgroup_limit_bytes);
        }
        json.text("memoryType", memory.memory_type);
        json.value("isUnified", true);
        json.text("source", memory.source);
        json.close();
        json.open(b"gpu");
        json.text("name", &gpu.name);
        json.text("architecture", &gpu.architecture);
        json.text("rawArchName", &gpu.raw_arch_name);
        json.value("computeUnits", gpu.compute_units);
        json.value("totalMemoryBytes", gpu.total_memory_bytes);
        json.text("driverName", &gpu.driver);
        json.text("pciId", &gpu.pci_id);
        json.text("pciSlot", &gpu.pci_slot);
        json.text("powerMode", &gpu.power_mode);
        json.text("clockState", gpu.clock_state);
        json.text("availability", &gpu.availability);
        json.open(b"temperatures");
        if let Some(celsius) = &gpu.edge_temperature {
            json.text("edge_temperature_c", celsius);
        }
        json.close();
        json.text("source", gpu.source);
        json.close();
        json.open(b"toolchain");
        json.text("kernelRelease", &toolchain.kernel_release);
        json.text("amdgpuStatus", toolchain.amdgpu_status);
        json.text("rocmVersion", &toolchain.rocm_version);
        json.text("cxxCompiler", &toolchain.cxx_compiler);
        json.text("cppStandard", toolchain.cpp_standard);
        json.text("source", toolchain.source);
        json.close();
        json.finish()
    }

    pub fn human(&self) -> Vec<u8> {
        let Self { cpu, memory, gpu, toolchain, .. } = self;
        let mut out = b"=== Hardware and Software Inventory ===\n\n".to_vec();
        let mut line = |label: &str, parts: &[&[u8]]| {
            out.extend_from_slice(format!("{label:<20}: ").as_bytes());
            parts.iter().for_each(|part| out.extend_from_slice(part));
            out.push(b'\n');
        };
        let threads = format!(" ({} threads, {})", cpu.logical_cores, cpu.architecture);
        line("CPU Model", &[&cpu.model_name, threads.as_bytes()]);
        let total = format!("{} GiB ({})", memory.total_bytes / GIB, memory.memory_type);
        line("System Memory", &[total.as_bytes()]);
        let limit = memory.cgroup_limit_bytes;
        if limit != 0 {
            let limit = if limit < GIB {
                format!("{} MiB (cgroup)", limit / MIB)
            } else {
                format!("{} GiB (cgroup)", limit / GIB)
            };
            line("Memory Limit", &[limit.as_bytes()]);
        }
        let units = format!(", {} CUs] (", gpu.compute_units);
        let units = units.as_bytes();
        line("GPU Model", &[&gpu.name, b" [", &gpu.architecture, units, &gpu.availability, b")"]);
        if toolchain.os_name == b"Linux" {
            line("Linux Kernel", &[&toolchain.kernel_release]);
        } else {
            line("OS Release", &[&toolchain.os_name, b" ", &toolchain.kernel_release]);
        }
        line("ROCm Version", &[&toolchain.rocm_version]);
        out
    }
}

fn cpu(sysfs: &Sysfs, host: &Host, linux: bool) -> Cpu {
    let mut cpu = Cpu {
        model_name: b"unavailable (could not read /proc/cpuinfo)".to_vec(),
        vendor: Vec::new(),
        architecture: "x86_64",
        logical_cores: 0,
        physical_cores: 0,
        numa_nodes: 1,
        source: "/proc/cpuinfo",
    };
    if let Some(read) = sysfs.cpu() {
        cpu.model_name = read.model_name;
        cpu.vendor = read.vendor;
        cpu.logical_cores = read.logical_cores;
        cpu.physical_cores = read.physical_cores;
        cpu.numa_nodes = read.numa_nodes;
    } else if let Some(os) = host.cpu.as_ref().filter(|_| !linux) {
        cpu.model_name = if os.model_name.is_empty() {
            b"unavailable (processor name not reported)".to_vec()
        } else {
            os.model_name.clone()
        };
        cpu.vendor.clone_from(&os.vendor);
        cpu.logical_cores = os.logical_cores;
        cpu.physical_cores = os.physical_cores;
        cpu.source = "OS processor query";
    }
    cpu
}

fn memory(sysfs: &Sysfs, host: &Host, linux: bool) -> Memory {
    let mut memory = Memory {
        total_bytes: 0,
        cgroup_limit_bytes: 0,
        available_bytes: 0,
        free_bytes: 0,
        memory_type: "Unified",
        source: "/proc/meminfo",
    };
    if let Some(read) = sysfs.memory() {
        memory.total_bytes = read.total_bytes.max(sysfs.node_memory_total().unwrap_or(0));
        memory.available_bytes = read.available_bytes;
        memory.free_bytes = read.free_bytes;
        memory.cgroup_limit_bytes = sysfs.cgroup_memory_limit().unwrap_or(0);
    } else if let Some(os) = host.memory.filter(|_| !linux) {
        memory.total_bytes = os.total_bytes;
        memory.available_bytes = os.available_bytes;
        memory.free_bytes = os.available_bytes;
        memory.source = "OS memory status";
    }
    memory
}

fn gpu(sysfs: &Sysfs, hip: &Hip, linux: bool, memory_type: &mut &'static str) -> Gpu {
    let mut gpu = Gpu {
        name: Vec::new(),
        architecture: Vec::new(),
        raw_arch_name: Vec::new(),
        compute_units: 0,
        total_memory_bytes: 0,
        driver: b"amdgpu".to_vec(),
        pci_id: Vec::new(),
        pci_slot: Vec::new(),
        power_mode: b"auto".to_vec(),
        hip_device_index: None,
        gtt: None,
        clock_state: "unavailable (sysfs unreadable or power-managed)",
        edge_temperature: None,
        availability: b"available".to_vec(),
        source: "HIP + /sys/class/drm",
    };
    // The RDNA 3.5 card, else the first. A discrete AMD GPU in the same
    // machine must not supply the numbers of the part Gufo runs on.
    let cards = sysfs.cards();
    let rdna35 = cards.iter().find(|card| arch::pci_target(&card.pci_id).is_some());
    let described = rdna35.or(cards.first());
    if let Some(card) = described {
        describe(&mut gpu, card, memory_type);
    } else if !linux {
        gpu.driver = b"AMD display driver".to_vec();
        gpu.pci_id = b"unavailable".to_vec();
        gpu.power_mode = b"unavailable".to_vec();
        gpu.source = "HIP";
    }
    gpu.availability = match hip {
        Hip::Uncompiled => b"uncompiled (ENGINE_ENABLE_HIP=OFF)".to_vec(),
        Hip::Failed(error) => unavailable(error),
        Hip::Devices(devices) => match hip_index(devices, described) {
            Some(index) => {
                gpu.hip_device_index = Some(index);
                let known_units = rdna35.is_some_and(|card| card.compute_units != 0);
                merge(&mut gpu, &devices[index], known_units, memory_type)
            }
            // Its numbers would come from another device, so none are taken.
            None => match rdna35 {
                Some(card) if !devices.is_empty() => [
                    b"available (no HIP device matches the RDNA 3.5 card ",
                    &card.pci_slot[..],
                    b"; run with ROCR_VISIBLE_DEVICES=<index>)",
                ]
                .concat(),
                _ => unavailable(b"hipSuccess"),
            },
        },
    };
    gpu
}

fn unavailable(error: &[u8]) -> Vec<u8> {
    [b"unavailable (", error, b")"].concat()
}

fn describe(gpu: &mut Gpu, card: &Card, memory_type: &mut &'static str) {
    if !card.driver.is_empty() {
        gpu.driver.clone_from(&card.driver);
    }
    gpu.pci_id.clone_from(&card.pci_id);
    gpu.pci_slot.clone_from(&card.pci_slot);
    gpu.power_mode.clone_from(&card.power_mode);
    gpu.gtt = card.gtt;
    gpu.edge_temperature.clone_from(&card.edge_temperature);
    gpu.compute_units = card.compute_units;
    if let Some(target) = arch::pci_target(&card.pci_id) {
        gpu.architecture = target.into();
        *memory_type = arch::memory_type(target);
    } else {
        gpu.architecture.clone_from(&card.pci_id);
        gpu.availability = [b"unsupported GPU (", &card.pci_id[..], b")"].concat();
    }
}

/// The device at the PCI slot of `card`; without a slot to match, the first.
fn hip_index(devices: &[HipDevice], card: Option<&Card>) -> Option<usize> {
    match card.map(|card| &card.pci_slot).filter(|slot| !slot.is_empty()) {
        Some(slot) => devices.iter().position(|device| device.pci_slot.eq_ignore_ascii_case(slot)),
        None => (!devices.is_empty()).then_some(0),
    }
}

/// Takes over what HIP says about the card and returns its availability.
fn merge(
    gpu: &mut Gpu,
    device: &HipDevice,
    known_units: bool,
    memory_type: &mut &'static str,
) -> Vec<u8> {
    let Some(properties) = &device.properties else {
        return gpu.availability.clone();
    };
    gpu.name.clone_from(&properties.name);
    gpu.raw_arch_name.clone_from(&properties.arch);
    gpu.total_memory_bytes = properties.memory_bytes;
    // HIP counts workgroup processors; the KFD count is what rocminfo reports.
    if !known_units {
        gpu.compute_units = properties.processors;
    }
    // gfx1150 and gfx1151 are distinct machines and must not share a
    // fingerprint or a disk-cache identity.
    if let Some(target) = arch::target(&properties.arch) {
        gpu.architecture = target.into();
        *memory_type = arch::memory_type(target);
        b"available".to_vec()
    } else {
        gpu.architecture.clone_from(&properties.arch);
        b"unsupported architecture".to_vec()
    }
}
