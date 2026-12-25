//! `gufo diagnose --benchmark bandwidth`: how fast the CPU and the GPU move
//! memory.

use std::hint::black_box;
use std::time::Instant;

use crate::SCHEMA;
use crate::format::{left, lines, list, object, push, significant};
use crate::statistics::Statistics;

/// The bytes each path moves.
pub const WORKING_SET: usize = 256 << 20;

#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub warmup: u32,
    /// The least number of measured iterations per path.
    pub repetitions: u32,
    /// The least time per path.
    pub duration_ms: u32,
    pub working_set_bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct PathResult {
    pub backend: Vec<u8>,
    pub path_name: Vec<u8>,
    pub allocation_type: Vec<u8>,
    pub working_set_bytes: u64,
    pub warmup_runs: u32,
    /// The time of the measured iterations.
    pub elapsed_ms: f64,
    pub sentinel_verified: bool,
    /// `completed` or `unavailable`.
    pub status: Vec<u8>,
    pub reason: Vec<u8>,
    /// Gigabytes per second of each iteration.
    pub samples: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct Report {
    pub fingerprint_id: String,
    pub engine_revision: Vec<u8>,
    pub timestamp: Vec<u8>,
    pub options: Options,
    pub paths: Vec<PathResult>,
}

/// Runs `iteration` as often and as long as `options` ask. It returns the
/// seconds that count and the bytes moved in them.
fn measure(
    options: &Options,
    name: &str,
    mut iteration: impl FnMut(usize) -> (f64, f64),
) -> PathResult {
    let mut samples = Vec::new();
    let started = Instant::now();
    let mut elapsed_ms = 0.0;
    while samples.len() < options.repetitions as usize
        || elapsed_ms < f64::from(options.duration_ms)
    {
        let (seconds, bytes) = iteration(samples.len());
        samples.push(bytes / 1e9 / seconds.max(1e-9));
        elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    }
    PathResult {
        backend: b"cpu".to_vec(),
        path_name: name.into(),
        allocation_type: b"host_pageable".to_vec(),
        working_set_bytes: options.working_set_bytes as u64,
        warmup_runs: options.warmup,
        elapsed_ms,
        sentinel_verified: true,
        status: b"completed".to_vec(),
        reason: Vec::new(),
        samples,
    }
}

/// Copies, reads and fills a buffer of the working set's size. `sum` is the
/// loop that reads it.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn measure_cpu(options: &Options, sum: impl Fn(&[u8]) -> u64) -> Vec<PathResult> {
    let size = options.working_set_bytes;
    if size == 0 {
        return Vec::new();
    }
    let source: Vec<u8> = (0..size).map(|index| (index * 17 + 31) as u8).collect();
    let mut target = source.clone();
    let checked = [0, size / 2, size - 1];

    for _ in 0..options.warmup {
        target.copy_from_slice(black_box(&source));
    }
    let mut copied = true;
    let mut copy = measure(options, "cpu_copy", |_| {
        target.fill(0);
        black_box(&mut target);
        let start = Instant::now();
        target.copy_from_slice(black_box(&source));
        black_box(&mut target);
        let seconds = start.elapsed().as_secs_f64();
        copied &= checked.iter().all(|&at| target[at] == source[at]);
        // A copy reads the bytes and writes them.
        (seconds, size as f64 * 2.0)
    });
    copy.sentinel_verified = copied;

    let mut total = 0;
    for _ in 0..options.warmup {
        total = black_box(sum(black_box(&source)));
    }
    let mut read = measure(options, "cpu_read", |_| {
        let start = Instant::now();
        total = black_box(sum(black_box(&source)));
        (start.elapsed().as_secs_f64(), size as f64)
    });
    read.sentinel_verified = total != 0;

    for run in 0..options.warmup {
        target.fill(run as u8);
        black_box(&mut target);
    }
    let mut filled = true;
    let mut write = measure(options, "cpu_write", |run| {
        let value = (run + 0x5A) as u8;
        let start = Instant::now();
        target.fill(black_box(value));
        black_box(&mut target);
        let seconds = start.elapsed().as_secs_f64();
        filled &= target[0] == value && target[size - 1] == value;
        (seconds, size as f64)
    });
    write.sentinel_verified = filled;

    vec![copy, read, write]
}

/// A speed in the text report: its whole part and its hundredths.
#[allow(clippy::cast_possible_truncation)]
fn speed(value: f64) -> String {
    // What x86-64 gives for a number that no `int` holds.
    let int = |value: f64| {
        let whole = value.trunc();
        if whole > f64::from(i32::MIN) && whole <= f64::from(i32::MAX) {
            whole as i32
        } else {
            i32::MIN
        }
    };
    format!("{}.{}", int(value), int(value * 100.0) % 100)
}

impl Report {
    pub fn json(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let options = &self.options;
        object(&mut out, 2, |report| {
            report.text("schemaVersion", SCHEMA);
            report.text("fingerprintId", &self.fingerprint_id);
            report.text("engineRevision", &self.engine_revision);
            report.text("timestamp", &self.timestamp);
            object(report.member("options"), 4, |members| {
                members.value("warmup", options.warmup);
                members.value("repetitions", options.repetitions);
                members.value("durationMs", options.duration_ms);
                members.value("workingSetBytes", options.working_set_bytes);
            });
            lines(report.member("paths"), 4, 2, &self.paths, |out, index, path| {
                path.json(out, index == 0);
            });
        });
        out.push(b'\n');
        out
    }

    pub fn human(&self) -> Vec<u8> {
        let mut out = b"=== Sustained Memory Bandwidth Benchmark ===\n".to_vec();
        let megabytes = format!("{} MiB\n", self.options.working_set_bytes >> 20);
        for (name, value) in [
            ("Schema Version  : ", SCHEMA.as_bytes()),
            ("Fingerprint ID  : ", self.fingerprint_id.as_bytes()),
            ("Engine Revision : ", &self.engine_revision),
            ("Timestamp       : ", &self.timestamp),
            ("Working Set     : ", megabytes.as_bytes()),
        ] {
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(value);
            out.push(b'\n');
        }
        let mut row = |backend: &[u8], path: &[u8], rest: [&[u8]; 4]| {
            left(&mut out, backend, 8);
            left(&mut out, path, 26);
            for (text, width) in rest.into_iter().zip([14, 12, 12, 12]) {
                left(&mut out, text, width);
            }
        };
        row(b"Backend", b"Path", [b"Median GB/s", b"P95 GB/s", b"Max GB/s", b"Status"]);
        out.push(b'\n');
        out.resize(out.len() + 84, b'-');
        out.push(b'\n');
        for path in &self.paths {
            let numbers = Statistics::of(&path.samples);
            left(&mut out, &path.backend, 8);
            left(&mut out, &path.path_name, 26);
            left(&mut out, speed(numbers.median).as_bytes(), 14);
            left(&mut out, speed(numbers.p95).as_bytes(), 12);
            left(&mut out, speed(numbers.maximum).as_bytes(), 12);
            left(&mut out, &path.status, 12);
            if !path.reason.is_empty() {
                out.extend_from_slice(b" (");
                out.extend_from_slice(&path.reason);
                out.push(b')');
            }
            out.push(b'\n');
        }
        out
    }
}

impl PathResult {
    fn json(&self, out: &mut Vec<u8>, first: bool) {
        let numbers = Statistics::of(&self.samples);
        object(out, 6, |path| {
            path.text("backend", &self.backend);
            path.text("pathName", &self.path_name);
            path.text("allocationType", &self.allocation_type);
            path.value("workingSetBytes", self.working_set_bytes);
            path.value("warmupRuns", self.warmup_runs);
            path.value("repetitions", self.samples.len());
            // Artifacts have always had the first time in the short form.
            if first {
                path.value("elapsedMs", significant(self.elapsed_ms, 6));
            } else {
                path.value("elapsedMs", format_args!("{:.2}", self.elapsed_ms));
            }
            path.value("medianGbps", format_args!("{:.2}", numbers.median));
            path.value("p95Gbps", format_args!("{:.2}", numbers.p95));
            path.value("minGbps", format_args!("{:.2}", numbers.minimum));
            path.value("maxGbps", format_args!("{:.2}", numbers.maximum));
            path.value("sentinelVerified", self.sentinel_verified);
            path.text("status", &self.status);
            path.text("reason", &self.reason);
            list(path.member("rawRepetitionsGbps"), &self.samples, |out, sample| {
                push(out, format_args!("{sample:.2}"));
            });
        });
    }
}
