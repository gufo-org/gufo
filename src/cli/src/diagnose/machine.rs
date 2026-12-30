//! The `gufo diagnose` report: the checks over what the host measured, their
//! status and the text or JSON written for them.

use gufo_program_model::{GufoCliBytes, GufoCliMachine, GufoCliMachineResultFn, GufoCliRdmaPort};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;

use crate::clock::utc_now;
use gufo_machine_inventory::{Compatibility, Fingerprint, GttAdvice, Inventory, Sysfs};
use gufo_peers::Peer;

/// What the report says about the machine.
#[derive(Debug, Clone, Default)]
struct Machine<'a> {
    engine_revision: &'a [u8],
    timestamp: &'a [u8],
    fingerprint: &'a [u8],
    inventory: &'a [u8],
    compatibility: &'a [u8],
    fingerprint_id: &'a [u8],
    compatible: bool,
    os_name: &'a [u8],
    target_platform: &'a [u8],
    kernel_release: &'a [u8],
    amdgpu_status: &'a [u8],
    rocm_version: &'a [u8],
    cpu_model: &'a [u8],
    logical_cores: u32,
    physical_cores: u32,
    memory_total_bytes: u64,
    memory_available_bytes: u64,
    cgroup_limit_bytes: u64,
    memory_type: &'a [u8],
    gpu_name: &'a [u8],
    gpu_architecture: &'a [u8],
    compute_units: u32,
    gpu_driver: &'a [u8],
    gpu_pci_id: &'a [u8],
    gpu_power_mode: &'a [u8],
    gpu_availability: &'a [u8],
    hip_device_index: i32,
    gpu_supported: bool,
    gpu_product: &'a [u8],
    /// Why no model can run on it, written by the host; empty when it can.
    gpu_refusal: &'a [u8],
    gtt: Option<GttAdvice>,
    npu: Option<Npu<'a>>,
    rdma: Option<Rdma<'a>>,
    host_pin: Option<HostPin<'a>>,
    /// The servers on this machine, where they tell; not from the host.
    servers: Option<Result<Vec<Peer>, String>>,
}

/// Whether a trial buffer could be pinned for the GPU.
#[derive(Debug, Clone, Default)]
struct HostPin<'a> {
    trial_bytes: u64,
    /// The locked-memory limit; `None` without one.
    limit_bytes: Option<u64>,
    /// Why it could not be pinned, written by the host.
    failure: Option<&'a [u8]>,
}

#[derive(Debug, Clone, Default)]
struct Npu<'a> {
    device_count: usize,
    node: &'a [u8],
    driver: &'a [u8],
    pci_id: &'a [u8],
    firmware: &'a [u8],
    /// The XRT device name, or why the device does not open.
    opened: Option<Result<&'a [u8], &'a [u8]>>,
}

#[derive(Debug, Clone)]
enum Rdma<'a> {
    /// libibverbs does not load.
    Unavailable(&'a [u8]),
    /// The device list cannot be read.
    Unlisted(&'a [u8]),
    Devices(Vec<RdmaDevice<'a>>),
}

#[derive(Debug, Clone, Default)]
struct RdmaDevice<'a> {
    name: &'a [u8],
    error: &'a [u8],
    ports: &'a [GufoCliRdmaPort],
}

/// The parts of the report the inventory crate writes.
struct Texts {
    fingerprint: Vec<u8>,
    fingerprint_id: String,
    inventory: Vec<u8>,
    compatibility: Vec<u8>,
    compatible: bool,
}

impl Texts {
    fn new(inventory: &Inventory, section: &[u8], json: bool) -> Self {
        let fingerprint = Fingerprint::new(inventory);
        let compatibility = Compatibility::evaluate(inventory, section);
        let pick = |human: Vec<u8>, written: Vec<u8>| if json { written } else { human };
        Self {
            fingerprint: pick(fingerprint.human(), fingerprint.json()),
            fingerprint_id: fingerprint.id,
            inventory: pick(inventory.human(), inventory.json()),
            compatibility: pick(compatibility.human(), compatibility.json()),
            compatible: compatibility.supported(),
        }
    }
}

impl<'a> Machine<'a> {
    /// The machine `section` reports on.
    ///
    /// # Safety
    /// The pointers and ranges in `machine` are valid for `'a`.
    #[allow(unsafe_code)]
    unsafe fn read(
        machine: &'a GufoCliMachine,
        inventory: &'a Inventory,
        texts: &'a Texts,
        timestamp: &'a str,
        section: &[u8],
    ) -> Self {
        // SAFETY: as the caller guarantees.
        let bytes = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default();
        // SAFETY: as the caller guarantees.
        let (npu, rdma) = unsafe { (machine.npu.as_ref(), machine.rdma.as_ref()) };
        // SAFETY: as the caller guarantees.
        let host_pin = unsafe { machine.host_pin.as_ref() };
        let Inventory { cpu, memory, gpu, toolchain, engine_revision } = inventory;
        let with_gtt = matches!(section, b"all" | b"inventory" | b"gpu");
        Self {
            engine_revision,
            timestamp: timestamp.as_bytes(),
            fingerprint: &texts.fingerprint,
            inventory: &texts.inventory,
            compatibility: &texts.compatibility,
            fingerprint_id: texts.fingerprint_id.as_bytes(),
            compatible: texts.compatible,
            os_name: &toolchain.os_name,
            target_platform: &toolchain.target_platform,
            kernel_release: &toolchain.kernel_release,
            amdgpu_status: toolchain.amdgpu_status.as_bytes(),
            rocm_version: &toolchain.rocm_version,
            cpu_model: &cpu.model_name,
            logical_cores: cpu.logical_cores,
            physical_cores: cpu.physical_cores,
            memory_total_bytes: memory.total_bytes,
            memory_available_bytes: memory.available_bytes,
            cgroup_limit_bytes: memory.cgroup_limit_bytes,
            memory_type: memory.memory_type.as_bytes(),
            gpu_name: &gpu.name,
            gpu_architecture: &gpu.architecture,
            compute_units: gpu.compute_units,
            gpu_driver: &gpu.driver,
            gpu_pci_id: &gpu.pci_id,
            gpu_power_mode: &gpu.power_mode,
            gpu_availability: &gpu.availability,
            hip_device_index: gpu
                .hip_device_index
                .and_then(|index| i32::try_from(index).ok())
                .unwrap_or(-1),
            gpu_supported: inventory.supported_gpu(),
            gpu_product: inventory.product().as_bytes(),
            gpu_refusal: bytes(machine.gpu_refusal),
            gtt: inventory.gtt_advice().filter(|_| with_gtt),
            npu: npu.map(|npu| Npu {
                device_count: npu.device_count,
                node: bytes(npu.node),
                driver: bytes(npu.driver),
                pci_id: bytes(npu.pci_id),
                firmware: bytes(npu.firmware),
                opened: (npu.device_count != 0).then(|| {
                    if npu.opens { Ok(bytes(npu.xrt_device)) } else { Err(bytes(npu.error)) }
                }),
            }),
            rdma: rdma.map(|rdma| {
                if !rdma.available {
                    return Rdma::Unavailable(bytes(rdma.error));
                }
                if !rdma.listed {
                    return Rdma::Unlisted(bytes(rdma.error));
                }
                // SAFETY: as the caller guarantees.
                let devices = unsafe { gufo_ffi::input(rdma.devices, rdma.device_count) };
                Rdma::Devices(
                    devices
                        .unwrap_or_default()
                        .iter()
                        .map(|device| RdmaDevice {
                            name: bytes(device.name),
                            error: bytes(device.error),
                            // SAFETY: as the caller guarantees.
                            ports: unsafe { gufo_ffi::input(device.ports, device.port_count) }
                                .unwrap_or_default(),
                        })
                        .collect(),
                )
            }),
            host_pin: host_pin.map(|pin| HostPin {
                trial_bytes: pin.trial_bytes,
                limit_bytes: (pin.limit_bytes != u64::MAX).then_some(pin.limit_bytes),
                failure: (!pin.pinned).then(|| bytes(pin.failure)),
            }),
            servers: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Status {
    Pass,
    Warn,
    Fail,
}

impl Status {
    fn name(self) -> &'static [u8] {
        match self {
            Self::Pass => b"PASS",
            Self::Warn => b"WARN",
            Self::Fail => b"FAIL",
        }
    }
}

#[derive(Debug)]
struct Check {
    name: &'static str,
    status: Status,
    message: Vec<u8>,
    /// Written in key order.
    details: BTreeMap<Vec<u8>, Vec<u8>>,
}

impl Check {
    fn new(name: &'static str, status: Status, message: impl Into<Vec<u8>>) -> Self {
        Self { name, status, message: message.into(), details: BTreeMap::new() }
    }

    fn detail(&mut self, key: impl Into<Vec<u8>>, value: impl Into<Vec<u8>>) {
        self.details.insert(key.into(), value.into());
    }

    fn number(&mut self, key: &str, value: impl std::fmt::Display) {
        self.detail(key, value.to_string());
    }
}

fn gib(bytes: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let value = bytes as f64 / (1u64 << 30) as f64;
    format!("{value:.1}")
}

fn platform_check(machine: &Machine<'_>, errors: &mut Vec<Vec<u8>>) -> Check {
    let target = machine.target_platform;
    let mut check = if target == b"x86_64-linux" || target == b"x86_64-windows" {
        Check::new(
            "platform",
            Status::Pass,
            [b"Supported architecture: ", machine.os_name, b" x86-64"].concat(),
        )
    } else {
        errors.push(b"Unsupported platform architecture detected".to_vec());
        Check::new(
            "platform",
            Status::Fail,
            [
                b"Unsupported target platform ",
                target,
                b": only Linux and Windows x86-64 are supported",
            ]
            .concat(),
        )
    };
    check.detail("targetArchitecture", target);
    check
}

fn host_checks(machine: &Machine<'_>, checks: &mut Vec<Check>) {
    let mut system =
        Check::new("system", Status::Pass, "Host operating system and kernel identified");
    system.detail("osName", machine.os_name);
    system.detail("kernelRelease", machine.kernel_release);
    checks.push(system);

    let mut cpu = Check::new("cpu", Status::Pass, "CPU processor topology queried");
    cpu.detail("modelName", machine.cpu_model);
    cpu.number("logicalCores", machine.logical_cores);
    cpu.number("physicalCores", machine.physical_cores);
    checks.push(cpu);

    let mut memory = Check::new("memory", Status::Pass, "Host unified memory pool identified");
    memory.number("totalBytes", machine.memory_total_bytes);
    memory.number("availableBytes", machine.memory_available_bytes);
    memory.detail("memoryType", machine.memory_type);
    // Under a container limit the host's RAM and the limit differ; both
    // matter: the GTT limit is the host's, the RAM cache's room the limit's.
    if machine.cgroup_limit_bytes != 0 {
        memory.number("cgroupLimitBytes", machine.cgroup_limit_bytes);
    }
    checks.push(memory);
}

fn gpu_check(machine: &Machine<'_>, errors: &mut Vec<Vec<u8>>) -> Check {
    let product = machine.gpu_product;
    let index = machine.hip_device_index;
    let (status, message) = if !machine.gpu_supported {
        errors.push([b"Unsupported GPU architecture: ", machine.gpu_architecture].concat());
        (
            Status::Fail,
            [
                &b"Unsupported GPU architecture: expected gfx1151 (Strix Halo or Gorgon Halo), \
                   gfx1150 (Strix Point or Gorgon Point) or gfx1103 (Phoenix or Hawk Point), \
                   detected "[..],
                machine.gpu_architecture,
            ]
            .concat(),
        )
    } else if !machine.gpu_refusal.is_empty() {
        // HIP still lists the GPU, but aborts when a model loads.
        errors.push([product, b" cannot be used"].concat());
        (Status::Fail, [product, b" cannot be used: ", machine.gpu_refusal].concat())
    } else if machine.gpu_availability.starts_with(b"available (no HIP device") {
        // HIP enumerates devices but none is this card, so inference would
        // run on another GPU.
        (Status::Warn, [product, b" is ", machine.gpu_availability].concat())
    } else if index > 0 {
        // Inference opens HIP device 0. A discrete AMD GPU in the same
        // machine is first in ROCr order, so the run would land on it.
        let advice = format!(
            " is HIP device {index}; inference uses device 0, run with ROCR_VISIBLE_DEVICES={index}"
        );
        (Status::Warn, [product, advice.as_bytes()].concat())
    } else {
        (Status::Pass, product.to_vec())
    };
    let mut check = Check::new("gpu", status, message);
    check.detail("name", machine.gpu_name);
    check.detail("architecture", machine.gpu_architecture);
    check.number("computeUnits", machine.compute_units);
    check.detail("driverName", machine.gpu_driver);
    check.detail("pciId", machine.gpu_pci_id);
    check.detail("powerMode", machine.gpu_power_mode);
    if index >= 0 {
        check.number("hipDeviceIndex", index);
    }
    check
}

/// The GTT pool caps how much system memory the GPU can map. The amdgpu
/// default is half of RAM; docs/install/host.md recommends RAM less 4 GiB.
fn gtt_check(gtt: &GttAdvice, memory_bytes: u64) -> Check {
    let (total, recommended) = (gib(gtt.total_bytes), gib(gtt.recommended_bytes));
    let (status, message) = if gtt.bios_reserve {
        (
            Status::Warn,
            format!(
                "The BIOS reserves {} GiB as GPU memory, leaving {} GiB of RAM and a GTT limit of \
                 {total} GiB; set the UMA frame buffer to its 512 MiB minimum, then rerun gufo \
                 diagnose for the amdgpu.gttsize to boot with (see docs/install/host.md)",
                gib(gtt.vram_bytes),
                gib(memory_bytes),
            ),
        )
    } else if gtt.below_recommended {
        let mib = gtt.recommended_bytes >> 20;
        (
            Status::Warn,
            format!(
                "GTT limit {total} GiB is well below RAM less 4 GiB ({recommended} GiB); boot with \
                 amdgpu.gttsize={mib} ttm.pages_limit={} (see docs/install/host.md)",
                mib * 256
            ),
        )
    } else {
        (Status::Pass, format!("GTT limit {total} GiB reaches RAM less 4 GiB ({recommended} GiB)"))
    };
    let mut check = Check::new("gtt", status, message);
    check.number("totalBytes", gtt.total_bytes);
    check.number("usedBytes", gtt.used_bytes);
    check.number("recommendedBytes", gtt.recommended_bytes);
    if gtt.vram_bytes != 0 {
        check.number("vramBytes", gtt.vram_bytes);
    }
    check
}

/// GPU buffers in host memory are pinned so that the kernel does not move them.
fn pinning_check(pin: &HostPin<'_>) -> Check {
    let (status, message) = match pin.failure {
        Some(failure) => (Status::Warn, failure.to_vec()),
        None => {
            let mib = pin.trial_bytes >> 20;
            (Status::Pass, format!("Host memory can be pinned (a {mib} MiB trial)").into_bytes())
        }
    };
    let mut check = Check::new("pinning", status, message);
    check.number("trialBytes", pin.trial_bytes);
    let limit = pin.limit_bytes.map_or_else(|| "unlimited".to_owned(), |limit| limit.to_string());
    check.detail("lockedMemoryLimitBytes", limit);
    check
}

/// An absent NPU is a warning: GPU paths do not need it.
fn npu_check(npu: &Npu<'_>) -> Check {
    let (status, message) = match npu.opened {
        None => (Status::Warn, b"No XDNA NPU found (no amdxdna accel node)".to_vec()),
        Some(Ok(_)) => (Status::Pass, [b"XDNA NPU ", npu.node, b" opens through XRT"].concat()),
        Some(Err(error)) => (
            Status::Warn,
            [b"XDNA NPU ", npu.node, b" found, but XRT cannot open it: ", error].concat(),
        ),
    };
    let mut check = Check::new("npu", status, message);
    check.number("devices", npu.device_count);
    if npu.opened.is_some() {
        check.detail("node", npu.node);
        check.detail("driver", npu.driver);
        check.detail("pciId", npu.pci_id);
        check.detail("firmware", npu.firmware);
    }
    if let Some(Ok(device)) = npu.opened {
        check.detail("xrtDevice", device);
    }
    check
}

/// One line per port: state, MTU, link layer and GIDs by type.
fn port_line(port: &GufoCliRdmaPort) -> String {
    let state = if port.active { "active" } else { "down" };
    let mtu = match port.mtu {
        1..=5 => (128u32 << port.mtu).to_string(),
        _ => "unknown".to_string(),
    };
    let layer = match port.link_layer {
        1 => "infiniband",
        2 => "ethernet",
        _ => "unspecified",
    };
    let mut line = format!("{state}, mtu {mtu}, {layer}, {} GIDs", port.gid_count);
    if port.roce_v2_gid_count != 0 {
        line += &format!(" ({} RoCE v2)", port.roce_v2_gid_count);
    }
    line
}

/// Only a TP=2 link over RDMA needs libibverbs; a library that cannot load is
/// a warning, so its user learns why before the pair fails to connect.
fn rdma_check(rdma: &Rdma<'_>) -> Check {
    let devices = match rdma {
        // The reason names what is missing (rdma-core on Linux).
        Rdma::Unavailable(error) => {
            return Check::new("rdma", Status::Warn, [b"TP=2 cannot use RDMA: ", *error].concat());
        }
        Rdma::Unlisted(error) => {
            return Check::new(
                "rdma",
                Status::Warn,
                [&b"libibverbs loads, but the RDMA device list cannot be read: "[..], error]
                    .concat(),
            );
        }
        Rdma::Devices(devices) => devices,
    };
    let active = devices.iter().flat_map(|device| device.ports).filter(|port| port.active).count();
    let failed = devices.iter().filter(|device| !device.error.is_empty()).count();
    let mut message = if devices.is_empty() {
        "libibverbs loads; no RDMA device (only TP=2 over RDMA needs one)".to_string()
    } else {
        format!("libibverbs loads; {} RDMA device(s), {active} active port(s)", devices.len())
    };
    if failed != 0 {
        message += &format!("; {failed} cannot be opened (check /dev/infiniband permissions)");
    }
    let status = if failed != 0 { Status::Warn } else { Status::Pass };
    let mut check = Check::new("rdma", status, message);
    check.number("devices", devices.len());
    for device in devices {
        if !device.error.is_empty() {
            check.detail(device.name, device.error);
        }
        for port in device.ports {
            check.detail(
                [device.name, format!(":{}", port.number).as_bytes()].concat(),
                port_line(port),
            );
        }
    }
    check
}

/// What the running servers say about their memory, beside what the kernel
/// says: theirs is only a hint.
fn servers_check(servers: &Result<Vec<Peer>, String>, machine: &Machine<'_>) -> Check {
    let peers = match servers {
        Ok(peers) => peers,
        Err(error) => {
            let message = format!("The running gufo servers cannot be listed: {error}");
            return Check::new("servers", Status::Warn, message);
        }
    };
    let sum = |bytes: fn(&Peer) -> u64| peers.iter().map(bytes).fold(0, u64::saturating_add);
    let held = sum(|peer| peer.status.held_bytes);
    // A server that does not respond holds its memory, but takes no more.
    let expected = sum(|peer| if peer.responding { peer.status.expected_bytes } else { 0 });
    let message = format!(
        "{} gufo server(s) running, which report {} GiB of GPU and NPU memory held and {} GiB more \
         expected; {} of {} GiB RAM are available",
        peers.len(),
        gib(held),
        gib(expected),
        gib(machine.memory_available_bytes),
        gib(machine.memory_total_bytes),
    );
    let mut check = Check::new("servers", Status::Pass, message);
    check.number("heldBytes", held);
    check.number("expectedBytes", expected);
    for Peer { status, responding, .. } in peers {
        let state = if *responding { &status.state } else { "not responding" };
        let caches = match status.releasable_bytes {
            Some(bytes) if bytes != 0 => format!(", {} GiB in caches", gib(bytes)),
            _ => String::new(),
        };
        check.detail(
            format!("{} {} ({})", status.kind, status.model, status.pid),
            format!(
                "{state}, {} GiB held{caches}, {} GiB expected{}{}",
                gib(status.held_bytes),
                gib(status.expected_bytes),
                match status.managed_bytes {
                    0 => String::new(),
                    bytes => format!(", {} GiB of its need in managed memory", gib(bytes)),
                },
                // What a request already took is held, not to come. The server
                // itself leaves out what is on the NPU.
                match status.later_bytes.min(
                    status
                        .need_bytes
                        .saturating_sub(status.need_npu_bytes)
                        .saturating_add(status.later_bytes)
                        .saturating_sub(status.held_bytes.saturating_sub(status.npu_bytes)),
                ) {
                    0 => String::new(),
                    bytes => format!(", {} GiB more at the peak of a request", gib(bytes)),
                }
            ),
        );
    }
    check
}

fn toolchain_check(machine: &Machine<'_>) -> Check {
    let mut check = Check::new("toolchain", Status::Pass, "Toolchain and driver stack verified");
    check.detail("kernelRelease", machine.kernel_release);
    check.detail("amdgpuStatus", machine.amdgpu_status);
    check.detail("rocmVersion", machine.rocm_version);
    check
}

struct Report<'a> {
    machine: &'a Machine<'a>,
    status: Status,
    checks: Vec<Check>,
    errors: Vec<Vec<u8>>,
}

const SCHEMA_VERSION: &[u8] = b"1.0.0";

impl<'a> Report<'a> {
    fn new(machine: &'a Machine<'a>, section: &[u8]) -> Self {
        let everything = section == b"all" || section == b"inventory";
        let (mut checks, mut errors) = (Vec::new(), Vec::new());
        if everything || section == b"platform" {
            checks.push(platform_check(machine, &mut errors));
        }
        if everything {
            host_checks(machine, &mut checks);
        }
        if everything || section == b"gpu" {
            checks.push(gpu_check(machine, &mut errors));
        }
        // The host leaves out what the section does not ask for.
        checks.extend(machine.gtt.as_ref().map(|gtt| gtt_check(gtt, machine.memory_total_bytes)));
        checks.extend(machine.host_pin.as_ref().map(pinning_check));
        checks.extend(machine.npu.as_ref().map(npu_check));
        checks.extend(machine.rdma.as_ref().map(rdma_check));
        if everything {
            checks.push(toolchain_check(machine));
            checks.extend(machine.servers.as_ref().map(|servers| servers_check(servers, machine)));
        }
        let worst = checks.iter().map(|check| check.status).max().unwrap_or(Status::Pass);
        let status = if machine.compatible && errors.is_empty() { worst } else { Status::Fail };
        Self { machine, status, checks, errors }
    }

    fn json(&self) -> Vec<u8> {
        let machine = self.machine;
        let mut out = b"{\n".to_vec();
        for (key, value) in [
            ("schemaVersion", SCHEMA_VERSION),
            ("engineRevision", machine.engine_revision),
            ("timestamp", machine.timestamp),
            ("status", self.status.name()),
            ("fingerprintId", machine.fingerprint_id),
        ] {
            out.extend_from_slice(format!("  \"{key}\": ").as_bytes());
            quote(value, &mut out);
            out.extend_from_slice(b",\n");
        }
        for (key, value) in [
            ("fingerprint", machine.fingerprint),
            ("inventory", machine.inventory),
            ("compatibility", machine.compatibility),
        ] {
            out.extend_from_slice(format!("  \"{key}\": ").as_bytes());
            out.extend_from_slice(value);
            out.extend_from_slice(b",\n");
        }
        out.extend_from_slice(b"  \"checks\": [\n");
        for (i, check) in self.checks.iter().enumerate() {
            out.extend_from_slice(b"    {\n");
            for (key, value) in [
                ("name", check.name.as_bytes()),
                ("status", check.status.name()),
                ("message", &check.message),
            ] {
                out.extend_from_slice(format!("      \"{key}\": ").as_bytes());
                quote(value, &mut out);
                out.extend_from_slice(b",\n");
            }
            out.extend_from_slice(b"      \"details\": {");
            for (j, (key, value)) in check.details.iter().enumerate() {
                out.extend_from_slice(if j == 0 { b"\n        " } else { b",\n        " });
                quote(key, &mut out);
                out.extend_from_slice(b": ");
                quote(value, &mut out);
            }
            out.extend_from_slice(if check.details.is_empty() { b"}\n" } else { b"\n      }\n" });
            out.extend_from_slice(if i + 1 < self.checks.len() { b"    },\n" } else { b"    }\n" });
        }
        // No check adds a warning beyond its status.
        out.extend_from_slice(b"  ],\n  \"warnings\": [],\n  \"errors\": [");
        for (i, error) in self.errors.iter().enumerate() {
            out.extend_from_slice(if i == 0 { b"\n    " } else { b",\n    " });
            quote(error, &mut out);
        }
        out.extend_from_slice(if self.errors.is_empty() { b"]\n}\n" } else { b"\n  ]\n}\n" });
        out
    }

    fn human(&self) -> Vec<u8> {
        let machine = self.machine;
        let mut out = Vec::new();
        for part in [
            &b"=== Gufo Diagnostics ===\nEngine Revision : "[..],
            machine.engine_revision,
            b"\nSchema Version  : ",
            SCHEMA_VERSION,
            b"\nTimestamp       : ",
            machine.timestamp,
            b"\nOverall Status  : [",
            self.status.name(),
            b"]\n\n",
            machine.fingerprint,
            b"\n",
            machine.inventory,
            b"\n",
            machine.compatibility,
            b"\n--- Checks ---\n",
        ] {
            out.extend_from_slice(part);
        }
        for check in &self.checks {
            for part in [
                b"  [",
                check.status.name(),
                b"] ",
                check.name.as_bytes(),
                b": ",
                &check.message,
                b"\n",
            ] {
                out.extend_from_slice(part);
            }
            for (key, value) in &check.details {
                for part in [&b"      - "[..], key, b": ", value, b"\n"] {
                    out.extend_from_slice(part);
                }
            }
        }
        if !self.errors.is_empty() {
            out.extend_from_slice(b"\n--- Errors ---\n");
            for error in &self.errors {
                for part in [&b"  [ERROR] "[..], error, b"\n"] {
                    out.extend_from_slice(part);
                }
            }
        }
        out
    }
}

/// Appends `text` as a JSON string. Bytes that are not UTF-8 pass unchanged.
pub(crate) fn quote(text: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    for &byte in text {
        match byte {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0..0x20 => out.extend_from_slice(format!("\\u{byte:04x}").as_bytes()),
            _ => out.push(byte),
        }
    }
    out.push(b'"');
}

pub(crate) type MeasureFn = unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliMachineResultFn);

/// What one call of the host's `measure` lends its result to.
struct Measurement<F, T> {
    receive: Option<F>,
    result: Option<T>,
}

/// # Safety
/// `context` is the `Measurement` the call lends; `machine` and what it points
/// to are valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_machine<F, T>(context: *mut c_void, machine: *const GufoCliMachine)
where
    F: FnOnce(&GufoCliMachine, &Inventory) -> T,
{
    // SAFETY: as the caller guarantees.
    let (measurement, machine) =
        unsafe { (&mut *context.cast::<Measurement<F, T>>(), machine.as_ref()) };
    let host = machine.and_then(|machine| {
        // SAFETY: as the caller guarantees.
        unsafe { machine.host.as_ref()?.read() }
    });
    if let (Some(machine), Some(host), Some(receive)) = (machine, host, measurement.receive.take())
    {
        let inventory = Inventory::collect(&Sysfs::default(), &host);
        measurement.result = Some(receive(machine, &inventory));
    }
}

/// What `receive` makes of the machine, measured for `section`; `None` when
/// the host gives no result.
///
/// # Safety
/// `measure` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn measured<F, T>(measure: MeasureFn, section: &[u8], receive: F) -> Option<T>
where
    F: FnOnce(&GufoCliMachine, &Inventory) -> T,
{
    let mut measurement = Measurement { receive: Some(receive), result: None };
    let context = (&raw mut measurement).cast();
    // SAFETY: as the caller guarantees; `section` and `measurement` outlive
    // the call.
    unsafe { measure(GufoCliBytes::new(section), context, Some(receive_machine::<F, T>)) };
    measurement.result
}

/// The report for `section` and whether it is healthy; `None` when the host
/// gives no result.
///
/// # Safety
/// `measure` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn report(
    measure: MeasureFn,
    section: &[u8],
    json: bool,
    data: PathBuf,
) -> Option<(Vec<u8>, bool)> {
    // Asks for the running servers while the host measures the machine.
    let servers = matches!(section, b"all" | b"inventory")
        .then(|| std::thread::spawn(move || gufo_peers::list(&data)));
    let timestamp = utc_now();
    let render = |machine: &GufoCliMachine, inventory: &Inventory| {
        let texts = Texts::new(inventory, section, json);
        // SAFETY: the host lends the machine for this call.
        let mut machine = unsafe { Machine::read(machine, inventory, &texts, &timestamp, section) };
        machine.servers = servers.and_then(|servers| servers.join().ok().flatten());
        let report = Report::new(&machine, section);
        let text = if json { report.json() } else { report.human() };
        (text, report.status != Status::Fail)
    };
    // SAFETY: as the caller guarantees.
    unsafe { measured(measure, section, render) }
}

/// `gufo diagnose --fingerprint`; `None` when the host gives no result.
///
/// # Safety
/// `measure` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn fingerprint(measure: MeasureFn, json: bool) -> Option<Vec<u8>> {
    // SAFETY: as the caller guarantees. The empty section has no NPU or RDMA.
    unsafe {
        measured(measure, b"", |_, inventory| {
            let fingerprint = Fingerprint::new(inventory);
            if json { fingerprint.json() } else { fingerprint.human() }
        })
    }
}

#[cfg(test)]
#[path = "machine_tests.rs"]
mod tests;
