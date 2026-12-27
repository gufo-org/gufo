//! The C interface of `include/gufo/machine_inventory.h`.

use gufo_ffi::{guard, guard_or, input};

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
/// Each pointer is null or valid for the call: `host` with its ranges, `id` for
/// a write of 64 bytes and `compute_units` for one of a number.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_machine_fingerprint(
    host: *const GufoMachineHost,
    id: *mut u8,
    compute_units: *mut u32,
) -> bool {
    guard_or(false, || {
        // SAFETY: the caller upholds the contract above; `as_ref`, `as_mut` and
        // `output` reject null.
        let (host, id, compute_units) =
            unsafe { (host.as_ref()?.read()?, gufo_ffi::output(id, 64)?, compute_units.as_mut()?) };
        let inventory = Inventory::collect(&Sysfs::default(), &host);
        id.copy_from_slice(Fingerprint::new(&inventory).id.as_bytes());
        *compute_units = inventory.gpu.compute_units;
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
