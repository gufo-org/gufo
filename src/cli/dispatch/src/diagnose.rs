//! `gufo diagnose`: the command line, parsed with clap, the check of its
//! values and the choice between the report (`machine`), the extensions
//! (`extensions`), the benchmarks (`benchmark`) and the artifact validator.

use crate::crt::text_output;
use crate::dispatch::{Host, error, print};
use crate::parser::{Kind, Parser};

/// The parsed command line.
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

/// The section names the diagnostics know; anything else is a usage error.
const SECTIONS: [&[u8]; 7] = [
    b"all".as_slice(),
    b"inventory".as_slice(),
    b"platform".as_slice(),
    b"gpu".as_slice(),
    b"npu".as_slice(),
    b"rdma".as_slice(),
    b"extensions".as_slice(),
];

/// The benchmark suite names the diagnostics know.
const BENCHMARKS: [&[u8]; 3] =
    [b"bandwidth".as_slice(), b"allocation".as_slice(), b"hip-allocation".as_slice()];

/// The modes, in the order they are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    /// `--validate-artifact PATH`.
    ValidateArtifact,
    /// `--benchmark NAME`.
    Benchmark,
    /// `--fingerprint`.
    Fingerprint,
    /// `--section extensions`.
    Extensions,
    /// The default diagnostics report.
    Report,
}

/// The mode `request` selects, or its usage error. The section is checked
/// first, also for modes that do not read it.
pub(crate) fn validate(request: &Request) -> Result<Mode, Vec<u8>> {
    if !SECTIONS.contains(&request.section.as_slice()) {
        let mut message = b"Error: unknown diagnostic section '".to_vec();
        message.extend_from_slice(&request.section);
        message.push(b'\'');
        message.push(b'\n');
        return Err(message);
    }
    if !request.validate_artifact.is_empty() {
        return Ok(Mode::ValidateArtifact);
    }
    if !request.benchmark.is_empty() {
        if !BENCHMARKS.contains(&request.benchmark.as_slice()) {
            let mut message = b"Error: unsupported benchmark '".to_vec();
            message.extend_from_slice(&request.benchmark);
            message.extend_from_slice(b"'. Supported: bandwidth, allocation\n");
            return Err(message);
        }
        if request.benchmark == *b"bandwidth" {
            let mut backends = Vec::new();
            let mut start = 0;
            while start < request.backends.len() {
                let end = request.backends[start..]
                    .iter()
                    .position(|&b| b == b',')
                    .map_or(request.backends.len(), |offset| start + offset);
                backends.push(&request.backends[start..end]);
                start = end + 1;
            }
            if backends.is_empty() {
                return Err(b"Error: --backends requires at least one backend\n".to_vec());
            }
            for backend in backends {
                if backend != b"cpu" && backend != b"hip" {
                    let mut message = b"Error: unknown bandwidth backend '".to_vec();
                    message.extend_from_slice(backend);
                    message.extend_from_slice(b"'\n");
                    return Err(message);
                }
            }
        }
        let allocation =
            request.benchmark == *b"allocation" || request.benchmark == *b"hip-allocation";
        if allocation && request.repetitions == 0 {
            return Err(
                b"Error: --repetitions must be at least 1 for the allocation diagnostic\n".to_vec()
            );
        }
        return Ok(Mode::Benchmark);
    }
    if request.fingerprint {
        return Ok(Mode::Fingerprint);
    }
    if request.section == *b"extensions" {
        return Ok(Mode::Extensions);
    }
    Ok(Mode::Report)
}

/// Writes `content` to the output file when one was asked for, and always to
/// stdout. A file that cannot be opened warns on stderr, as before.
pub(crate) fn write_output(content: &[u8], output: &[u8]) {
    let content = text_output(content);
    print(&content);
    if output.is_empty() {
        return;
    }
    if std::fs::write(crate::args::os_string(output), &content).is_err() {
        error(&[b"Warning: could not write output to file: ", output, b"\n"]);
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

    fn base_request() -> Request {
        parse_text(&[]).unwrap().unwrap()
    }

    #[test]
    fn validate_selects_modes_in_priority_order() {
        let mut request = base_request();
        assert_eq!(validate(&request), Ok(Mode::Report));

        request.fingerprint = true;
        assert_eq!(validate(&request), Ok(Mode::Fingerprint));

        request.benchmark = b"bandwidth".to_vec();
        assert_eq!(validate(&request), Ok(Mode::Benchmark));

        request.validate_artifact = b"artifact".to_vec();
        assert_eq!(validate(&request), Ok(Mode::ValidateArtifact));

        request.validate_artifact.clear();
        request.benchmark.clear();
        request.fingerprint = false;
        request.section = b"extensions".to_vec();
        assert_eq!(validate(&request), Ok(Mode::Extensions));
    }

    #[test]
    fn validate_rejects_unknown_sections_and_benchmarks() {
        let mut request = base_request();
        request.section = b"unknown".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: unknown diagnostic section"));

        request.section = b"all".to_vec();
        request.benchmark = b"invalid".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: unsupported benchmark"));
    }

    #[test]
    fn bandwidth_validation_checks_backends() {
        let mut request = base_request();
        request.benchmark = b"bandwidth".to_vec();
        request.backends = b"cpu,hip".to_vec();
        assert_eq!(validate(&request), Ok(Mode::Benchmark));

        request.backends = b"cuda".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: unknown bandwidth backend"));

        request.backends = b"".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: --backends requires"));
    }

    #[test]
    fn allocation_requires_nonzero_repetitions() {
        for benchmark in [b"allocation".as_slice(), b"hip-allocation".as_slice()] {
            let mut request = base_request();
            request.benchmark = benchmark.to_vec();
            request.repetitions = 0;
            assert!(
                validate(&request)
                    .unwrap_err()
                    .starts_with(b"Error: --repetitions must be at least 1"),
                "benchmark {} must reject zero repetitions",
                String::from_utf8_lossy(benchmark)
            );

            request.repetitions = 1;
            assert_eq!(validate(&request), Ok(Mode::Benchmark));
        }
    }

    #[test]
    fn write_output_prints_and_writes_file() {
        let content = b"test output\n";

        // A unique path keeps parallel or repeated runs from colliding.
        let unique =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir()
            .join(format!("gufo_test_output_{}_{unique}.txt", std::process::id()));

        // The real branch: write_output must create the file with the content,
        // in text mode as the old `std::ofstream` wrote it (CRLF on Windows).
        write_output(content, path.to_string_lossy().as_bytes());
        let expected: &[u8] = if cfg!(windows) { b"test output\r\n" } else { content };
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        std::fs::remove_file(&path).unwrap();

        // An empty output path writes no file and must not panic.
        write_output(content, b"");
    }
}
