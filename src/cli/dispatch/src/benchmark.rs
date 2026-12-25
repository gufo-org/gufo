//! `gufo diagnose --benchmark`: the CPU is measured in Rust, HIP by the host.
//! The host also has the loop that reads memory.

use std::ffi::c_void;

use gufo_diagnostic_artifacts::{allocation, bandwidth};

use crate::abi::GufoCliBytes;
use crate::diagnose::Request;
use crate::machine::MeasureFn;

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

/// The host's callbacks a benchmark needs.
pub(crate) struct Host {
    pub machine: MeasureFn,
    pub read_memory: GufoCliReadMemoryFn,
    pub bandwidth: GufoCliBandwidthFn,
    pub allocation: GufoCliAllocationFn,
}

/// # Safety
/// `text` is readable for the call.
#[allow(unsafe_code)]
unsafe fn owned(text: GufoCliBytes) -> Vec<u8> {
    // SAFETY: as the caller guarantees.
    unsafe { text.get() }.unwrap_or_default().to_vec()
}

/// # Safety
/// `data` is null or readable for `len` values for the call.
#[allow(unsafe_code)]
unsafe fn values<'a, T>(data: *const T, len: usize) -> &'a [T] {
    // SAFETY: as the caller guarantees.
    unsafe { gufo_ffi::input(data, len) }.unwrap_or_default()
}

/// # Safety
/// `context` is the list the call lends; `path` and what it points to are valid
/// for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_bandwidth(context: *mut c_void, path: *const GufoCliBandwidthPath) {
    // SAFETY: as the caller guarantees.
    unsafe {
        let paths = &mut *context.cast::<Vec<bandwidth::PathResult>>();
        let Some(path) = path.as_ref() else { return };
        paths.push(bandwidth::PathResult {
            backend: b"hip".to_vec(),
            path_name: owned(path.path_name),
            allocation_type: owned(path.allocation_type),
            working_set_bytes: path.working_set_bytes,
            warmup_runs: path.warmup_runs,
            elapsed_ms: path.elapsed_ms,
            sentinel_verified: path.sentinel_verified,
            status: owned(path.status),
            reason: owned(path.reason),
            samples: values(path.samples, path.sample_count).to_vec(),
        });
    }
}

/// # Safety
/// As `receive_bandwidth`.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_allocation(context: *mut c_void, path: *const GufoCliAllocationPath) {
    // SAFETY: as the caller guarantees.
    unsafe {
        let paths = &mut *context.cast::<Vec<allocation::PathResult>>();
        let Some(path) = path.as_ref() else { return };
        let phases = values(path.phases, path.phase_count).iter();
        let phases = phases.map(|phase| allocation::Phase {
            name: owned(phase.name),
            operation: owned(phase.operation),
            unit: owned(phase.unit),
            status: owned(phase.status),
            reason: owned(phase.reason),
            samples: values(phase.samples, phase.sample_count).to_vec(),
            minor_faults: phase.minor_faults,
            major_faults: phase.major_faults,
        });
        paths.push(allocation::PathResult {
            path_name: owned(path.path_name),
            allocation_api: owned(path.allocation_api),
            flags: owned(path.flags),
            status: owned(path.status),
            reason: owned(path.reason),
            pointer_memory_type: owned(path.pointer_memory_type),
            residency_evidence: owned(path.residency_evidence),
            placement_inference: owned(path.placement_inference),
            working_set_bytes: path.working_set_bytes,
            expected_checksum: path.expected_checksum,
            cpu_checksum: path.cpu_checksum,
            gpu_checksum: path.gpu_checksum,
            checksum_verified: path.checksum_verified,
            managed: path.managed,
            phases: phases.collect(),
        });
    }
}

/// The report of the benchmark `request` asks for and whether it succeeded, or
/// the message and the exit code of a failure.
///
/// # Safety
/// The callbacks of `host` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn run(
    host: &Host,
    request: &Request,
) -> Result<(Vec<u8>, bool), (Vec<u8>, i32)> {
    // SAFETY: as the caller guarantees. The empty section has no NPU or RDMA.
    let machine = unsafe {
        crate::machine::measured(host.machine, b"", |machine, inventory| {
            let revision = inventory.engine_revision.clone();
            (owned(machine.timestamp), revision, allocation::Machine::new(inventory))
        })
    };
    let Some((timestamp, engine_revision, machine)) = machine else {
        return Err((b"diagnose: missing collection result\n".to_vec(), 1));
    };
    let ffi = |sizes: &[usize]| GufoCliBenchmarkOptions {
        warmup: request.warmup,
        repetitions: request.repetitions,
        duration_ms: request.duration_ms,
        transfer_chunk_bytes: allocation::TRANSFER_CHUNK,
        working_set_bytes: sizes.as_ptr(),
        working_set_count: sizes.len(),
    };
    if request.benchmark == b"bandwidth" {
        let options = bandwidth::Options {
            warmup: request.warmup,
            repetitions: request.repetitions,
            duration_ms: request.duration_ms,
            working_set_bytes: bandwidth::WORKING_SET,
        };
        let mut paths = Vec::new();
        for backend in request.backends.split(|&byte| byte == b',') {
            if let (b"cpu", Some(read)) = (backend, host.read_memory) {
                // SAFETY: as the caller guarantees; the bytes are readable.
                let sum = |bytes: &[u8]| unsafe { read(bytes.as_ptr(), bytes.len()) };
                paths.extend(bandwidth::measure_cpu(&options, sum));
            } else if let (b"hip", Some(measure)) = (backend, host.bandwidth) {
                let options = ffi(&[bandwidth::WORKING_SET]);
                let context = (&raw mut paths).cast();
                // SAFETY: as the caller guarantees; the options and `paths`
                // outlive the call.
                unsafe { measure(&raw const options, context, Some(receive_bandwidth)) };
            }
        }
        let fingerprint_id = machine.fingerprint_id;
        let report =
            bandwidth::Report { fingerprint_id, engine_revision, timestamp, options, paths };
        return Ok((if request.json { report.json() } else { report.human() }, true));
    }
    let sizes = allocation::parse_working_set(&request.working_set_mib)
        .map_err(|error| (format!("Error: {error}\n").into_bytes(), 2))?;
    let native = ffi(&sizes);
    let (mut pages, mut paths) = (GufoCliPages::default(), Vec::new());
    let compiled = host.allocation.is_some_and(|measure| {
        let context = (&raw mut paths).cast();
        // SAFETY: as the caller guarantees; the options, the sizes, `pages` and
        // `paths` outlive the call.
        unsafe { measure(&raw const native, &raw mut pages, context, Some(receive_allocation)) }
    });
    let options = allocation::Options {
        warmup: request.warmup,
        repetitions: request.repetitions,
        transfer_chunk_bytes: allocation::TRANSFER_CHUNK,
        working_set_bytes: sizes,
    };
    let report = if compiled {
        let pages = allocation::Pages {
            size_bytes: pages.size_bytes,
            huge_total: pages.huge_total,
            huge_size_bytes: pages.huge_size_bytes,
        };
        allocation::Report::new(engine_revision, timestamp, options, machine, pages, paths)
    } else {
        allocation::Report::uncompiled(timestamp, options, machine)
    };
    Ok((if request.json { report.json() } else { report.human() }, report.success()))
}
