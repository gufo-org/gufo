//! `gufo probe`: command-line parsing and report rendering in Rust.
//! The host supplies HIP version and device data through a narrow C ABI.

use crate::dispatch::{Host, error, print, usage_error};
use crate::options::parser::Parser;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HipDevice {
    pub name: Vec<u8>,
    pub architecture: Vec<u8>,
    pub major: i32,
    pub minor: i32,
    pub total_global_mem: u64,
    pub index: i32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HipProbe {
    pub supported: bool,
    pub version: (i32, i32, i32),
    /// `-1` when `hipGetDeviceCount` failed.
    pub device_count: i32,
    pub error: Option<Vec<u8>>,
    pub devices: Vec<HipDevice>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProbeWrite {
    pub stderr: bool,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProbeReport {
    pub writes: Vec<ProbeWrite>,
    pub code: i32,
}

fn hip_required() -> bool {
    for name in ["GUFO_REQUIRE_HIP", "GUFO_REQUIRE_GPU", "GUFO_REQUIRE_GFX1151"] {
        if let Some(value) = std::env::var_os(name) {
            let value = value.to_string_lossy();
            return value != "0" && value != "false";
        }
    }
    false
}

fn out(writes: &mut Vec<ProbeWrite>, bytes: impl Into<Vec<u8>>) {
    writes.push(ProbeWrite { stderr: false, bytes: bytes.into() });
}

fn err(writes: &mut Vec<ProbeWrite>, bytes: impl Into<Vec<u8>>) {
    writes.push(ProbeWrite { stderr: true, bytes: bytes.into() });
}

/// Renders the report formerly produced by C++ `RunProbe`.
pub(crate) fn render(hip: &HipProbe) -> ProbeReport {
    render_with_required(hip, hip_required())
}

fn render_with_required(hip: &HipProbe, required: bool) -> ProbeReport {
    let mut writes = Vec::new();
    out(&mut writes, &b"Hello, Strix Halo!\n"[..]);
    if !hip.supported {
        out(&mut writes, &b"Build: CMake, C++20, CPU-only (no ROCm)\n"[..]);
        out(&mut writes, &b"OK\n"[..]);
        return ProbeReport { writes, code: 0 };
    }

    out(&mut writes, &b"Build: CMake, C++20, ROCm/HIP enabled\n"[..]);
    out(
        &mut writes,
        format!("ROCm version: {}.{}.{}\n", hip.version.0, hip.version.1, hip.version.2)
            .into_bytes(),
    );
    if hip.device_count < 0 {
        let mut message = b"HIP error on hipGetDeviceCount: ".to_vec();
        message.extend_from_slice(hip.error.as_deref().unwrap_or_default());
        message.push(b'\n');
        err(&mut writes, message);
        if required {
            return ProbeReport { writes, code: 1 };
        }
        out(&mut writes, &b"SKIP: HIP device discovery failed\n"[..]);
        out(&mut writes, &b"OK\n"[..]);
        return ProbeReport { writes, code: 0 };
    }

    out(&mut writes, format!("HIP device count: {}\n", hip.device_count).into_bytes());
    if hip.device_count == 0 {
        out(
            &mut writes,
            "No HIP device found — is kfd loaded / device in render group?\n".as_bytes(),
        );
        if required {
            return ProbeReport { writes, code: 1 };
        }
        out(&mut writes, &b"OK\n"[..]);
        return ProbeReport { writes, code: 0 };
    }

    for device in &hip.devices {
        let mut line = format!("device[{}]: ", device.index).into_bytes();
        line.extend_from_slice(&device.name);
        line.push(b'\n');
        out(&mut writes, line);
        let mut line = b"  arch:        ".to_vec();
        line.extend_from_slice(&device.architecture);
        line.push(b'\n');
        out(&mut writes, line);
        out(
            &mut writes,
            format!("  computeCap:  {}.{}\n", device.major, device.minor).into_bytes(),
        );
        let gib = device.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0);
        out(&mut writes, format!("  totalMem:    {:.2} GiB (unified)\n", gib).into_bytes());
    }
    out(&mut writes, &b"OK\n"[..]);
    ProbeReport { writes, code: 0 }
}

pub(crate) fn emit(hip: &HipProbe) -> i32 {
    let report = render(hip);
    for write in report.writes {
        if write.stderr {
            error(&[&write.bytes]);
        } else {
            print(&write.bytes);
        }
    }
    report.code
}

/// Runs `gufo probe` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let parser = Parser::new(b"gufo probe", b"Probe GPU availability.");
    match parser.parse(args, &|_| None) {
        // Unlike the other commands, a parse error prints no usage.
        Err(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        Err(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            2
        }
        Ok(parsed) if parsed.help => {
            print(&parser.help());
            0
        }
        Ok(_) => host.probe(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_report_is_rust_rendered() {
        let report = render(&HipProbe::default());
        assert_eq!(report.code, 0);
        assert_eq!(
            report.writes.iter().map(|write| write.bytes.as_slice()).collect::<Vec<_>>(),
            [
                &b"Hello, Strix Halo!\n"[..],
                &b"Build: CMake, C++20, CPU-only (no ROCm)\n"[..],
                &b"OK\n"[..],
            ]
        );
    }

    #[test]
    fn device_report_contains_all_fields() {
        let hip = HipProbe {
            supported: true,
            version: (6, 4, 0),
            device_count: 1,
            error: None,
            devices: vec![HipDevice {
                name: b"Strix Halo".to_vec(),
                architecture: b"gfx1151".to_vec(),
                major: 12,
                minor: 0,
                total_global_mem: 128_u64 << 30,
                index: 0,
            }],
        };
        let report = render(&hip);
        assert_eq!(report.code, 0);
        let text = report
            .writes
            .iter()
            .map(|write| String::from_utf8(write.bytes.clone()).unwrap())
            .collect::<String>();
        assert!(text.contains("ROCm version: 6.4.0\n"));
        assert!(text.contains("device[0]: Strix Halo\n"));
        assert!(text.contains("  arch:        gfx1151\n"));
        assert!(text.contains("  computeCap:  12.0\n"));
        assert!(text.contains("  totalMem:    128.00 GiB (unified)\n"));
        assert!(text.ends_with("OK\n"));
    }

    #[test]
    fn device_report_preserves_original_indices() {
        let hip = HipProbe {
            supported: true,
            device_count: 2,
            devices: vec![
                HipDevice { name: b"first".to_vec(), index: 0, ..Default::default() },
                HipDevice { name: b"third".to_vec(), index: 3, ..Default::default() },
            ],
            ..Default::default()
        };
        let report = render(&hip);
        let text = report
            .writes
            .iter()
            .map(|write| String::from_utf8(write.bytes.clone()).unwrap())
            .collect::<String>();
        assert!(text.contains("device[0]: first\n"));
        assert!(text.contains("device[3]: third\n"));
        assert!(!text.contains("device[1]:"));
    }

    #[test]
    fn nonfatal_discovery_failures_still_print_ok() {
        let hip = HipProbe {
            supported: true,
            device_count: -1,
            error: Some(b"no devices".to_vec()),
            ..Default::default()
        };
        let report = render_with_required(&hip, false);
        assert_eq!(report.code, 0);
        assert!(report.writes.last().unwrap().bytes.ends_with(b"OK\n"));

        let hip = HipProbe { supported: true, device_count: 0, ..Default::default() };
        let report = render_with_required(&hip, false);
        assert_eq!(report.code, 0);
        assert!(report.writes.last().unwrap().bytes.ends_with(b"OK\n"));
    }

    #[test]
    fn required_discovery_failures_omit_ok() {
        let hip = HipProbe {
            supported: true,
            device_count: -1,
            error: Some(b"no devices".to_vec()),
            ..Default::default()
        };
        let report = render_with_required(&hip, true);
        assert_eq!(report.code, 1);
        assert!(!report.writes.iter().any(|write| write.bytes.ends_with(b"OK\n")));

        let hip = HipProbe { supported: true, device_count: 0, ..Default::default() };
        let report = render_with_required(&hip, true);
        assert_eq!(report.code, 1);
        assert!(!report.writes.iter().any(|write| write.bytes.ends_with(b"OK\n")));
    }
}
