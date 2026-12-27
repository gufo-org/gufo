//! `gufo diagnose --benchmark allocation`: what each kind of HIP memory costs
//! and where its pages are.

use gufo_machine_inventory::{Fingerprint, Inventory};

use crate::SCHEMA;
use crate::format::{lines, list, object, push, quoted, significant};
use crate::statistics::Statistics;

/// The kinds of memory measured, in the order of the report.
pub const PATHS: [&str; 5] = [
    "hip_malloc",
    "hip_malloc_managed",
    "hip_host_malloc_mapped",
    "file_mmap_host_register",
    "hip_malloc_async",
];

/// The bytes one explicit copy moves.
pub const TRANSFER_CHUNK: usize = 64 << 20;

/// The phases every completed path has.
const PHASES: [&[u8]; 5] =
    [b"allocation", b"first_gpu_touch_read", b"warm_gpu_read", b"warm_gpu_write", b"teardown"];

const LIMITATIONS: [&str; 5] = [
    "HIP pointer attributes identify API-visible memory types, not physical DRAM banks or cache \
     residency on an integrated APU.",
    "Linux mincore reports whether host-mapped pages are resident in the process mapping; it does \
     not identify GPU cache residency.",
    "Minor and major faults are process-level getrusage deltas and may include unrelated runtime \
     activity.",
    "No privileged performance counters, page migration counters, persistent huge-page settings, \
     NUMA changes, or power-policy changes are used.",
    "The file-backed path uses an unnamed memfd mapping so artifacts contain no host path; \
     end-to-end #125 separately measures the real GGUF files.",
];

#[derive(Debug, Clone)]
pub struct Options {
    pub warmup: u32,
    pub repetitions: u32,
    pub transfer_chunk_bytes: usize,
    pub working_set_bytes: Vec<usize>,
}

/// The operating system's pages; zeros when nothing was measured.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pages {
    pub size_bytes: u64,
    pub huge_total: u64,
    pub huge_size_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Phase {
    pub name: Vec<u8>,
    pub operation: Vec<u8>,
    pub unit: Vec<u8>,
    pub status: Vec<u8>,
    pub reason: Vec<u8>,
    pub samples: Vec<f64>,
    pub minor_faults: u64,
    pub major_faults: u64,
}

#[derive(Debug, Clone, Default)]
pub struct PathResult {
    pub path_name: Vec<u8>,
    pub allocation_api: Vec<u8>,
    pub flags: Vec<u8>,
    /// `completed`, `unsupported` or `unavailable`.
    pub status: Vec<u8>,
    pub reason: Vec<u8>,
    pub pointer_memory_type: Vec<u8>,
    pub residency_evidence: Vec<u8>,
    pub placement_inference: Vec<u8>,
    pub working_set_bytes: u64,
    pub expected_checksum: u64,
    pub cpu_checksum: u64,
    pub gpu_checksum: u64,
    pub checksum_verified: bool,
    pub managed: bool,
    pub phases: Vec<Phase>,
}

/// What the report says about the machine.
#[derive(Debug, Clone)]
pub struct Machine {
    pub fingerprint_id: String,
    pub fingerprint_json: Vec<u8>,
    pub kernel_release: Vec<u8>,
    pub rocm_version: Vec<u8>,
    pub gpu_architecture: Vec<u8>,
    pub compute_units: u32,
    pub gpu_power_mode: Vec<u8>,
    pub gpu_clock_state: Vec<u8>,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
    pub memory_type: Vec<u8>,
}

impl Machine {
    pub fn new(inventory: &Inventory) -> Self {
        let Inventory { memory, gpu, toolchain, .. } = inventory;
        let fingerprint = Fingerprint::new(inventory);
        Self {
            fingerprint_json: fingerprint.json(),
            fingerprint_id: fingerprint.id,
            kernel_release: toolchain.kernel_release.clone(),
            rocm_version: toolchain.rocm_version.clone(),
            gpu_architecture: gpu.architecture.clone(),
            compute_units: gpu.compute_units,
            gpu_power_mode: gpu.power_mode.clone(),
            gpu_clock_state: gpu.clock_state.as_bytes().to_vec(),
            memory_total_bytes: memory.total_bytes,
            memory_available_bytes: memory.available_bytes,
            memory_type: memory.memory_type.as_bytes().to_vec(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    pub engine_revision: Vec<u8>,
    pub timestamp: Vec<u8>,
    pub options: Options,
    pub machine: Machine,
    pub pages: Pages,
    pub paths: Vec<PathResult>,
    pub limitations: &'static [&'static str],
}

/// The sizes of a list such as `64,1024`, in MiB.
pub fn parse_working_set(text: &[u8]) -> Result<Vec<usize>, &'static str> {
    let size = |part: &[u8]| -> Option<usize> {
        let digits = part.iter().all(u8::is_ascii_digit);
        let size: usize = std::str::from_utf8(part).ok().filter(|_| digits)?.parse().ok()?;
        (size != 0).then_some(size)?.checked_mul(1 << 20)
    };
    text.split(|&byte| byte == b',')
        .map(size)
        .collect::<Option<_>>()
        .ok_or("working-set sizes must be positive comma-separated MiB")
}

impl Report {
    pub fn new(
        engine_revision: Vec<u8>,
        timestamp: Vec<u8>,
        options: Options,
        machine: Machine,
        pages: Pages,
        paths: Vec<PathResult>,
    ) -> Self {
        Self {
            engine_revision,
            timestamp,
            options,
            machine,
            pages,
            paths,
            limitations: &LIMITATIONS,
        }
    }

    /// The report of a build without HIP.
    pub fn uncompiled(timestamp: Vec<u8>, options: Options, machine: Machine) -> Self {
        let path = |size: usize, name: &str| PathResult {
            path_name: name.into(),
            allocation_api: b"HIP unavailable".to_vec(),
            status: b"unsupported".to_vec(),
            reason: b"uncompiled (ENGINE_ENABLE_HIP=OFF)".to_vec(),
            placement_inference: b"No HIP placement evidence is available.".to_vec(),
            working_set_bytes: size as u64,
            ..PathResult::default()
        };
        let sizes = &options.working_set_bytes;
        Self {
            paths: sizes.iter().flat_map(|&size| PATHS.map(|name| path(size, name))).collect(),
            engine_revision: b"development".to_vec(),
            timestamp,
            options,
            machine,
            pages: Pages::default(),
            limitations: &[],
        }
    }

    fn all_requested_paths_reported(&self) -> bool {
        self.paths.len() == self.options.working_set_bytes.len() * PATHS.len()
    }

    /// Every path passes `completed`, or says why it did not complete.
    fn all_paths(&self, completed: impl Fn(&PathResult) -> bool) -> bool {
        self.paths.iter().all(|path| match &path.status[..] {
            b"completed" => completed(path),
            _ => !path.reason.is_empty(),
        })
    }

    fn checksums_verified(&self) -> bool {
        self.all_paths(|path| path.checksum_verified)
    }

    fn phases_separated(&self) -> bool {
        self.all_paths(|path| {
            PHASES.iter().all(|name| path.phases.iter().any(|phase| phase.name == *name))
        })
    }

    pub fn success(&self) -> bool {
        self.all_requested_paths_reported() && self.checksums_verified() && self.phases_separated()
    }

    fn status(&self) -> &'static str {
        if self.success() { "completed" } else { "failed" }
    }

    pub fn json(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let Self { options, machine, pages, .. } = self;
        object(&mut out, 2, |report| {
            report.text("schemaVersion", SCHEMA);
            report.text("artifactType", "hipAllocation");
            report.text("fingerprintId", &machine.fingerprint_id);
            report.text("engineRevision", &self.engine_revision);
            report.text("timestamp", &self.timestamp);
            object(report.member("summary"), 4, |summary| {
                summary.value("allRequestedPathsReported", self.all_requested_paths_reported());
                summary.value("checksumsVerified", self.checksums_verified());
                summary.value("phasesSeparated", self.phases_separated());
                summary.text("status", self.status());
            });
            object(report.member("options"), 4, |members| {
                members.value("warmup", options.warmup);
                members.value("repetitions", options.repetitions);
                members.value("transferChunkBytes", options.transfer_chunk_bytes);
                list(members.member("workingSetBytes"), &options.working_set_bytes, |out, size| {
                    push(out, size);
                });
            });
            object(report.member("machine"), 4, |members| {
                members.text("kernelRelease", &machine.kernel_release);
                members.text("rocmVersion", &machine.rocm_version);
                members.text("gpuArchitecture", &machine.gpu_architecture);
                members.value("gpuComputeUnits", machine.compute_units);
                members.text("gpuPowerMode", &machine.gpu_power_mode);
                members.text("gpuClockState", &machine.gpu_clock_state);
                members.value("memoryTotalBytes", machine.memory_total_bytes);
                members.value("memoryAvailableBytes", machine.memory_available_bytes);
                members.text("memoryType", &machine.memory_type);
                members.value("pageSizeBytes", pages.size_bytes);
                members.value("hugePagesTotal", pages.huge_total);
                members.value("hugePageSizeBytes", pages.huge_size_bytes);
            });
            report.member("fingerprint").extend_from_slice(&machine.fingerprint_json);
            lines(report.member("paths"), 4, 2, &self.paths, |out, _, path| path.json(out));
            list(report.member("limitations"), self.limitations, |out, text| {
                quoted(out, text.as_bytes());
            });
        });
        out.push(b'\n');
        out
    }

    pub fn human(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let Self { machine, pages, .. } = self;
        let mut put = |parts: &[&[u8]]| parts.iter().for_each(|part| out.extend_from_slice(part));
        put(&[
            b"=== HIP Allocation and Placement Diagnostic ===\nStatus          : ",
            self.status().as_bytes(),
            b"\nFingerprint ID  : ",
            machine.fingerprint_id.as_bytes(),
            b"\nEngine Revision : ",
            &self.engine_revision,
            b"\nROCm / Kernel   : ",
            &machine.rocm_version,
            b" / ",
            &machine.kernel_release,
            b"\nGPU / Power     : ",
            &machine.gpu_architecture,
            b" / ",
            &machine.gpu_power_mode,
            format!(
                "\nPages           : {} B base, {} huge pages @ {} B\n\n",
                pages.size_bytes, pages.huge_total, pages.huge_size_bytes
            )
            .as_bytes(),
        ]);
        let reason = |reason: &[u8]| {
            if reason.is_empty() { Vec::new() } else { [b" (", reason, b")"].concat() }
        };
        for path in &self.paths {
            put(&[
                &path.path_name,
                format!(" @ {} MiB: ", path.working_set_bytes >> 20).as_bytes(),
                &path.status,
                &reason(&path.reason),
                b"\n  api=",
                &path.allocation_api,
                b" flags=",
                &path.flags,
                b" pointer=",
                &path.pointer_memory_type,
                b" checksum=",
                if path.checksum_verified { b"verified" } else { b"n/a" },
                b"\n",
            ]);
            for phase in &path.phases {
                let median = Statistics::of(&phase.samples).median;
                put(&[
                    b"    ",
                    &phase.name,
                    &vec![b' '; 26_usize.saturating_sub(phase.name.len())],
                    format!("{median:>12.3} ").as_bytes(),
                    &phase.unit,
                    b"  ",
                    &phase.status,
                    &reason(&phase.reason),
                    b"\n",
                ]);
            }
        }
        if !self.limitations.is_empty() {
            put(&[b"\nInference limits:\n"]);
            for limitation in self.limitations {
                put(&[b"  - ", limitation.as_bytes(), b"\n"]);
            }
        }
        out
    }
}

impl PathResult {
    fn json(&self, out: &mut Vec<u8>) {
        object(out, 6, |path| {
            path.text("pathName", &self.path_name);
            path.text("allocationApi", &self.allocation_api);
            path.text("flags", &self.flags);
            path.value("workingSetBytes", self.working_set_bytes);
            path.text("status", &self.status);
            path.text("reason", &self.reason);
            path.text("pointerMemoryType", &self.pointer_memory_type);
            path.value("managed", self.managed);
            path.text("residencyEvidence", &self.residency_evidence);
            path.text("placementInference", &self.placement_inference);
            path.value("expectedChecksum", self.expected_checksum);
            path.value("cpuChecksum", self.cpu_checksum);
            path.value("gpuChecksum", self.gpu_checksum);
            path.value("checksumVerified", self.checksum_verified);
            lines(path.member("phases"), 10, 6, &self.phases, |out, _, phase| phase.json(out));
        });
    }
}

impl Phase {
    fn json(&self, out: &mut Vec<u8>) {
        let numbers = Statistics::of(&self.samples);
        object(out, 12, |phase| {
            phase.text("name", &self.name);
            phase.text("operation", &self.operation);
            phase.text("unit", &self.unit);
            phase.text("status", &self.status);
            phase.text("reason", &self.reason);
            phase.value("median", significant(numbers.median, 12));
            phase.value("p95", significant(numbers.p95, 12));
            phase.value("minimum", significant(numbers.minimum, 12));
            phase.value("maximum", significant(numbers.maximum, 12));
            phase.value("minorFaults", self.minor_faults);
            phase.value("majorFaults", self.major_faults);
            list(phase.member("rawRepetitions"), &self.samples, |out, &sample| {
                push(out, significant(sample, 12));
            });
        });
    }
}
