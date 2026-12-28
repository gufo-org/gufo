use std::ffi::c_void;

use crate::GufoCliBytes;
use gufo_machine_inventory::abi::GufoMachineHost;

#[repr(C)]
pub struct GufoCliHipDevice {
    pub name: GufoCliBytes,
    pub architecture: GufoCliBytes,
    pub major: i32,
    pub minor: i32,
    pub total_global_mem: u64,
    pub index: i32,
}

#[repr(C)]
pub struct GufoCliHipProbe {
    pub supported: bool,
    pub major: i32,
    pub minor: i32,
    pub patch: i32,
    pub device_count: i32,
    pub error_name: GufoCliBytes,
    pub error_storage: [std::os::raw::c_char; 256],
}

pub type GufoCliHipDeviceFn = Option<unsafe extern "C" fn(*mut c_void, *const GufoCliHipDevice)>;

pub type GufoCliHipProbeFn =
    Option<unsafe extern "C" fn(*mut c_void, *mut GufoCliHipProbe, GufoCliHipDeviceFn)>;

#[repr(C)]
pub struct GufoCliBenchmarkOptions {
    pub warmup: u32,
    pub repetitions: u32,
    pub duration_ms: u32,
    pub transfer_chunk_bytes: usize,
    pub working_set_bytes: *const usize,
    pub working_set_count: usize,
}

#[repr(C)]
pub struct GufoCliBandwidthPath {
    pub path_name: GufoCliBytes,
    pub allocation_type: GufoCliBytes,
    pub working_set_bytes: u64,
    pub warmup_runs: u32,
    pub elapsed_ms: f64,
    pub sentinel_verified: bool,
    pub status: GufoCliBytes,
    pub reason: GufoCliBytes,
    pub samples: *const f64,
    pub sample_count: usize,
}

pub type GufoCliBandwidthPathFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoCliBandwidthPath)>;

pub type GufoCliBandwidthFn = Option<
    unsafe extern "C" fn(*const GufoCliBenchmarkOptions, *mut c_void, GufoCliBandwidthPathFn),
>;

pub type GufoCliReadMemoryFn = Option<unsafe extern "C" fn(data: *const u8, size: usize) -> u64>;

#[repr(C)]
pub struct GufoCliAllocationPhase {
    pub name: GufoCliBytes,
    pub operation: GufoCliBytes,
    pub unit: GufoCliBytes,
    pub status: GufoCliBytes,
    pub reason: GufoCliBytes,
    pub samples: *const f64,
    pub sample_count: usize,
    pub minor_faults: u64,
    pub major_faults: u64,
}

#[repr(C)]
pub struct GufoCliAllocationPath {
    pub path_name: GufoCliBytes,
    pub allocation_api: GufoCliBytes,
    pub flags: GufoCliBytes,
    pub status: GufoCliBytes,
    pub reason: GufoCliBytes,
    pub pointer_memory_type: GufoCliBytes,
    pub residency_evidence: GufoCliBytes,
    pub placement_inference: GufoCliBytes,
    pub working_set_bytes: u64,
    pub expected_checksum: u64,
    pub cpu_checksum: u64,
    pub gpu_checksum: u64,
    pub checksum_verified: bool,
    pub managed: bool,
    pub phases: *const GufoCliAllocationPhase,
    pub phase_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoCliPages {
    pub size_bytes: u64,
    pub huge_total: u64,
    pub huge_size_bytes: u64,
}

pub type GufoCliAllocationPathFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoCliAllocationPath)>;

pub type GufoCliAllocationFn = Option<
    unsafe extern "C" fn(
        *const GufoCliBenchmarkOptions,
        *mut GufoCliPages,
        *mut c_void,
        GufoCliAllocationPathFn,
    ) -> bool,
>;

#[repr(C)]
pub struct GufoCliNpu {
    pub device_count: usize,
    pub node: GufoCliBytes,
    pub driver: GufoCliBytes,
    pub pci_id: GufoCliBytes,
    pub firmware: GufoCliBytes,
    pub opens: bool,
    pub xrt_device: GufoCliBytes,
    pub error: GufoCliBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoCliRdmaPort {
    pub number: u32,
    pub active: bool,
    pub mtu: u32,
    pub link_layer: i32,
    pub gid_count: usize,
    pub roce_v2_gid_count: usize,
}

#[repr(C)]
pub struct GufoCliRdmaDevice {
    pub name: GufoCliBytes,
    pub error: GufoCliBytes,
    pub ports: *const GufoCliRdmaPort,
    pub port_count: usize,
}

#[repr(C)]
pub struct GufoCliRdma {
    pub available: bool,
    pub listed: bool,
    pub error: GufoCliBytes,
    pub devices: *const GufoCliRdmaDevice,
    pub device_count: usize,
}

#[repr(C)]
pub struct GufoCliHostPin {
    pub pinned: bool,
    pub trial_bytes: u64,
    pub limit_bytes: u64,
    pub failure: GufoCliBytes,
}

#[repr(C)]
pub struct GufoCliMachine {
    pub host: *const GufoMachineHost,
    pub npu: *const GufoCliNpu,
    pub rdma: *const GufoCliRdma,
    pub host_pin: *const GufoCliHostPin,
    pub gpu_refusal: GufoCliBytes,
}

pub type GufoCliMachineResultFn = Option<unsafe extern "C" fn(*mut c_void, *const GufoCliMachine)>;

pub type GufoCliMachineFn =
    Option<unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliMachineResultFn)>;
