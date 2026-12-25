//! The C interface of `include/gufo/machine_inventory.h`.

use std::ffi::c_void;

use gufo_ffi::{guard, guard_or, input};

use crate::fingerprint::Canonical;
use crate::host::{Hip, HipDevice, HipProperties, OsCpu, OsMemory};
use crate::{Fingerprint, Host, Inventory, Sysfs, arch};

pub use gufo_ffi::Text as GufoMachineBytes;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoMachineHipDevice {
    pub pci_slot: GufoMachineBytes,
    pub has_properties: bool,
    pub name: GufoMachineBytes,
    pub arch: GufoMachineBytes,
    pub memory_bytes: u64,
    pub processors: u32,
}

#[repr(C)]
pub struct GufoMachineHost {
    pub os_name: GufoMachineBytes,
    pub kernel_release: GufoMachineBytes,
    pub has_cpu: bool,
    pub cpu_model: GufoMachineBytes,
    pub cpu_vendor: GufoMachineBytes,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub has_memory: bool,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
    pub hip_compiled: bool,
    pub hip_error: GufoMachineBytes,
    pub hip_devices: *const GufoMachineHipDevice,
    pub hip_device_count: usize,
    pub engine_revision: GufoMachineBytes,
    pub cxx_compiler: GufoMachineBytes,
    pub rocm_version: GufoMachineBytes,
}

#[repr(C)]
pub struct GufoMachineSummary {
    pub fingerprint_id: GufoMachineBytes,
    pub fingerprint_json: GufoMachineBytes,
    pub kernel_release: GufoMachineBytes,
    pub rocm_version: GufoMachineBytes,
    pub gpu_architecture: GufoMachineBytes,
    pub compute_units: u32,
    pub gpu_power_mode: GufoMachineBytes,
    pub gpu_clock_state: GufoMachineBytes,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
    pub memory_type: GufoMachineBytes,
}

#[repr(C)]
pub struct GufoMachineCanonical {
    pub schema_version: GufoMachineBytes,
    pub cpp_standard: GufoMachineBytes,
    pub cpu_architecture: GufoMachineBytes,
    pub cpu_logical_cores: u32,
    pub cpu_model: GufoMachineBytes,
    pub cpu_physical_cores: u32,
    pub cxx_compiler: GufoMachineBytes,
    pub gpu_architecture: GufoMachineBytes,
    pub gpu_compute_units: u32,
    pub gpu_driver: GufoMachineBytes,
    pub gpu_name: GufoMachineBytes,
    pub gpu_pci_id: GufoMachineBytes,
    pub kernel_release: GufoMachineBytes,
    pub memory_total_bytes: u64,
    pub memory_type: GufoMachineBytes,
    pub rocm_version: GufoMachineBytes,
}

pub type GufoMachineSummaryFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoMachineSummary)>;

impl GufoMachineHost {
    /// A copy, or `None` for an invalid range.
    ///
    /// # Safety
    /// The ranges and the device list are valid for the call.
    #[allow(unsafe_code)]
    pub unsafe fn read(&self) -> Option<Host> {
        // SAFETY: as the caller guarantees.
        let bytes = |text: GufoMachineBytes| unsafe { text.get() }.map(<[u8]>::to_vec);
        // SAFETY: as the caller guarantees.
        let devices = unsafe { input(self.hip_devices, self.hip_device_count) }?;
        let hip_error = bytes(self.hip_error)?;
        let hip = if !self.hip_compiled {
            Hip::Uncompiled
        } else if !hip_error.is_empty() {
            Hip::Failed(hip_error)
        } else {
            let device = |device: &GufoMachineHipDevice| {
                let properties = if device.has_properties {
                    Some(HipProperties {
                        name: bytes(device.name)?,
                        arch: bytes(device.arch)?,
                        memory_bytes: device.memory_bytes,
                        processors: device.processors,
                    })
                } else {
                    None
                };
                Some(HipDevice { pci_slot: bytes(device.pci_slot)?, properties })
            };
            Hip::Devices(devices.iter().map(device).collect::<Option<_>>()?)
        };
        let cpu = OsCpu {
            model_name: bytes(self.cpu_model)?,
            vendor: bytes(self.cpu_vendor)?,
            logical_cores: self.logical_cores,
            physical_cores: self.physical_cores,
        };
        let memory = OsMemory {
            total_bytes: self.memory_total_bytes,
            available_bytes: self.memory_available_bytes,
        };
        let release = self.kernel_release;
        Some(Host {
            os_name: bytes(self.os_name)?,
            kernel_release: if release.data.is_null() { None } else { Some(bytes(release)?) },
            cpu: self.has_cpu.then_some(cpu),
            memory: self.has_memory.then_some(memory),
            hip,
            engine_revision: bytes(self.engine_revision)?,
            cxx_compiler: bytes(self.cxx_compiler)?,
            rocm_version: bytes(self.rocm_version)?,
        })
    }
}

/// # Safety
/// `host` is null or valid with what it points to, and `result` may be called
/// with `context`, all for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_summary(
    host: *const GufoMachineHost,
    context: *mut c_void,
    result: GufoMachineSummaryFn,
) -> bool {
    guard_or(false, || {
        let result = result?;
        // SAFETY: the caller upholds the contract above; `as_ref` rejects null.
        let host = unsafe { host.as_ref()?.read() }?;
        let inventory = Inventory::collect(&Sysfs::default(), &host);
        let fingerprint = Fingerprint::new(&inventory);
        let json = fingerprint.json();
        let bytes = GufoMachineBytes::within;
        let summary = GufoMachineSummary {
            fingerprint_id: bytes(fingerprint.id.as_bytes()),
            fingerprint_json: bytes(&json),
            kernel_release: bytes(&inventory.toolchain.kernel_release),
            rocm_version: bytes(&inventory.toolchain.rocm_version),
            gpu_architecture: bytes(&inventory.gpu.architecture),
            compute_units: inventory.gpu.compute_units,
            gpu_power_mode: bytes(&inventory.gpu.power_mode),
            gpu_clock_state: bytes(inventory.gpu.clock_state.as_bytes()),
            memory_total_bytes: inventory.memory.total_bytes,
            memory_available_bytes: inventory.memory.available_bytes,
            memory_type: bytes(inventory.memory.memory_type.as_bytes()),
        };
        // SAFETY: the caller's callback; `summary` and what it lends outlive
        // the call.
        unsafe { result(context, &raw const summary) };
        Some(true)
    })
}

/// # Safety
/// `canonical` is null or valid with its ranges, and `id` null or valid for a
/// write of 64 bytes, for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_fingerprint_id(
    canonical: *const GufoMachineCanonical,
    id: *mut u8,
) -> bool {
    guard_or(false, || {
        // SAFETY: the caller upholds the contract above; `as_ref` rejects null.
        let from = unsafe { canonical.as_ref() }?;
        // SAFETY: as the caller guarantees.
        let id = unsafe { gufo_ffi::output(id, 64) }?;
        // SAFETY: as the caller guarantees.
        let bytes = |text: GufoMachineBytes| unsafe { text.get() };
        let canonical = Canonical {
            schema_version: bytes(from.schema_version)?,
            cpp_standard: bytes(from.cpp_standard)?,
            cpu_architecture: bytes(from.cpu_architecture)?,
            cpu_logical_cores: from.cpu_logical_cores,
            cpu_model: bytes(from.cpu_model)?,
            cpu_physical_cores: from.cpu_physical_cores,
            cxx_compiler: bytes(from.cxx_compiler)?,
            gpu_architecture: bytes(from.gpu_architecture)?,
            gpu_compute_units: from.gpu_compute_units,
            gpu_driver: bytes(from.gpu_driver)?,
            gpu_name: bytes(from.gpu_name)?,
            gpu_pci_id: bytes(from.gpu_pci_id)?,
            kernel_release: bytes(from.kernel_release)?,
            memory_total_bytes: from.memory_total_bytes,
            memory_type: bytes(from.memory_type)?,
            rocm_version: bytes(from.rocm_version)?,
        };
        id.copy_from_slice(canonical.id().as_bytes());
        Some(true)
    })
}

#[repr(C)]
pub struct GufoMachineGtt {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub vram_bytes: u64,
}

/// # Safety
/// `gtt` is null or valid for a write.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_gtt(index: usize, gtt: *mut GufoMachineGtt) -> bool {
    guard_or(false, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let found = unsafe { gtt.as_mut() }?;
        let gtt = Sysfs::default().gtts().into_iter().nth(index)?;
        *found = GufoMachineGtt {
            total_bytes: gtt.total_bytes,
            used_bytes: gtt.used_bytes,
            vram_bytes: gtt.vram_bytes,
        };
        Some(true)
    })
}

fn fixed(text: &'static str) -> GufoMachineBytes {
    GufoMachineBytes::within(text.as_bytes())
}

/// # Safety
/// `pci_id` is valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_pci_target(pci_id: GufoMachineBytes) -> GufoMachineBytes {
    guard(fixed(""), || {
        // SAFETY: as the caller guarantees.
        let pci_id = unsafe { pci_id.get() }.unwrap_or_default();
        fixed(arch::pci_target(pci_id).unwrap_or(""))
    })
}

/// # Safety
/// `arch` is valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_memory_type(arch: GufoMachineBytes) -> GufoMachineBytes {
    guard(fixed(""), || {
        // SAFETY: as the caller guarantees.
        let arch = unsafe { arch.get() }.unwrap_or_default();
        fixed(arch::memory_type(arch::target(arch).unwrap_or("")))
    })
}

/// # Safety
/// The ranges are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_product(
    arch: GufoMachineBytes,
    gpu_name: GufoMachineBytes,
    cpu_model: GufoMachineBytes,
) -> GufoMachineBytes {
    guard(fixed(""), || {
        // SAFETY: as the caller guarantees.
        let bytes = |text: GufoMachineBytes| unsafe { text.get() }.unwrap_or_default();
        fixed(arch::product(bytes(arch), bytes(gpu_name), bytes(cpu_model)))
    })
}
