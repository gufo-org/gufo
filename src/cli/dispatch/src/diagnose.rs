//! `gufo diagnose`: the command line, parsed with clap; src/cli/diagnose
//! checks the values and runs the diagnostics.

use crate::abi::GufoCliBytes;
use crate::dispatch::{Host, error, print};
use crate::parser::{Kind, Parser};

/// The parsed command line (`GufoCliDiagnoseRequest`, `DiagnoseOptions`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Request {
    pub json: bool,
    pub fingerprint: bool,
    pub validate_artifact: Vec<u8>,
    pub benchmark: Vec<u8>,
    pub backends: Vec<u8>,
    pub warmup: u32,
    pub repetitions: u32,
    pub duration_ms: u32,
    pub working_set_mib: Vec<u8>,
    pub output: Vec<u8>,
    pub section: Vec<u8>,
}

/// `Request` for the host; the ranges borrow it.
#[repr(C)]
pub struct GufoCliDiagnoseRequest {
    pub json: bool,
    pub fingerprint: bool,
    pub validate_artifact: GufoCliBytes,
    pub benchmark: GufoCliBytes,
    pub backends: GufoCliBytes,
    pub warmup: u32,
    pub repetitions: u32,
    pub duration_ms: u32,
    pub working_set_mib: GufoCliBytes,
    pub output: GufoCliBytes,
    pub section: GufoCliBytes,
}

impl Request {
    /// The C mirror of the request, valid while `self` is.
    pub(crate) fn ffi(&self) -> GufoCliDiagnoseRequest {
        GufoCliDiagnoseRequest {
            json: self.json,
            fingerprint: self.fingerprint,
            validate_artifact: GufoCliBytes::new(&self.validate_artifact),
            benchmark: GufoCliBytes::new(&self.benchmark),
            backends: GufoCliBytes::new(&self.backends),
            warmup: self.warmup,
            repetitions: self.repetitions,
            duration_ms: self.duration_ms,
            working_set_mib: GufoCliBytes::new(&self.working_set_mib),
            output: GufoCliBytes::new(&self.output),
            section: GufoCliBytes::new(&self.section),
        }
    }
}

/// The parser and the indices of its options.
fn parser() -> (Parser, [usize; 11]) {
    let mut parser = Parser::new(
        b"gufo diagnose",
        b"Run non-interactive system, hardware, and benchmark diagnostics for AMD RDNA 3.5 APUs.",
    );
    let mut add = |long: &[u8], hint: &[u8], description: &[u8], kind| {
        parser.add(b"", long, hint, description, b"", kind)
    };
    let indices = [
        add(
            b"--json",
            b"",
            b"Emit structured JSON output conforming to diagnostics schema v1.0.0",
            Kind::Flag,
        ),
        add(
            b"--fingerprint",
            b"",
            b"Generate canonical machine fingerprint and SHA-256 ID",
            Kind::Flag,
        ),
        add(
            b"--validate-artifact",
            b"PATH",
            b"Validate a diagnostic/benchmark artifact against schema & fingerprint",
            Kind::Bytes,
        ),
        add(b"--benchmark", b"NAME", b"Run benchmark suite: bandwidth, allocation", Kind::Bytes),
        add(b"--backends", b"CSV", b"Backends to benchmark (default: cpu,hip)", Kind::Bytes),
        add(b"--warmup", b"N", b"Number of warmup iterations (default: 3)", Kind::Unsigned32),
        add(
            b"--repetitions",
            b"N",
            b"Minimum benchmark repetitions (default: 10)",
            Kind::Unsigned32,
        ),
        add(
            b"--duration-ms",
            b"MS",
            b"Minimum duration per bandwidth path in ms (default: 2000)",
            Kind::Unsigned32,
        ),
        add(
            b"--working-set-mib",
            b"CSV",
            b"Allocation diagnostic sizes in MiB (default: 64)",
            Kind::Bytes,
        ),
        add(b"--output", b"PATH", b"Write command output to specified file", Kind::Bytes),
        add(
            b"--section",
            b"NAME",
            b"Diagnostic section to run: all, inventory, platform, gpu, npu, rdma, extensions",
            Kind::Bytes,
        ),
    ];
    (parser, indices)
}

/// The request `args` give, the help (`Ok(None)`), or clap's error.
pub(crate) fn parse(args: &[&[u8]]) -> Result<Option<Request>, Vec<u8>> {
    let (parser, indices) = parser();
    let [
        json,
        fingerprint,
        validate,
        benchmark,
        backends,
        warmup,
        repetitions,
        duration,
        sizes,
        output,
        section,
    ] = indices;
    let parsed = parser.parse(args, &|_| None)?;
    if parsed.help {
        return Ok(None);
    }
    let number = |index, default| {
        parsed.unsigned(index).and_then(|value| u32::try_from(value).ok()).unwrap_or(default)
    };
    Ok(Some(Request {
        json: parsed.flag(json),
        fingerprint: parsed.flag(fingerprint),
        validate_artifact: parsed.bytes(validate).unwrap_or_default(),
        benchmark: parsed.bytes(benchmark).unwrap_or_default(),
        backends: parsed.bytes(backends).unwrap_or_else(|| b"cpu,hip".to_vec()),
        warmup: number(warmup, 3),
        repetitions: number(repetitions, 10),
        duration_ms: number(duration, 2000),
        working_set_mib: parsed.bytes(sizes).unwrap_or_else(|| b"64".to_vec()),
        output: parsed.bytes(output).unwrap_or_default(),
        section: parsed.bytes(section).unwrap_or_else(|| b"all".to_vec()),
    }))
}

/// Runs `gufo diagnose` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    match parse(args) {
        Err(message) => {
            error(&[&message]);
            2
        }
        Ok(None) => {
            print(&parser().0.help());
            0
        }
        Ok(Some(request)) => {
            if !request.json {
                host.print_banner(&[]);
            }
            host.diagnose(&request)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_text(args: &[&str]) -> Result<Option<Request>, String> {
        let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
        parse(&args).map_err(|error| String::from_utf8(error).unwrap())
    }

    #[test]
    fn defaults_and_values() {
        let request = parse_text(&[]).unwrap().unwrap();
        assert_eq!(request.backends, b"cpu,hip");
        assert_eq!((request.warmup, request.repetitions, request.duration_ms), (3, 10, 2000));
        assert_eq!(request.working_set_mib, b"64");
        assert_eq!(request.section, b"all");
        let request = parse_text(&["--json", "--warmup=0", "--section", "gpu", "--output", "o"])
            .unwrap()
            .unwrap();
        assert!(request.json);
        assert_eq!(request.warmup, 0);
        assert_eq!(request.section, b"gpu");
        assert_eq!(request.output, b"o");
        assert_eq!(parse_text(&["--help", "--bogus"]), Ok(None));
    }

    #[test]
    fn rejects_bad_command_lines() {
        assert!(parse_text(&["--warmup", "x"]).unwrap_err().contains("'--warmup <N>'"));
        assert!(parse_text(&["--warmup", "4294967296"]).is_err());
        assert!(parse_text(&["--bogus"]).unwrap_err().starts_with("error: unexpected argument"));
        assert!(parse_text(&["--section"]).unwrap_err().starts_with("error: a value is required"));
    }
}
