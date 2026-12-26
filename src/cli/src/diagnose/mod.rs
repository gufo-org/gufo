//! `gufo diagnose`: the command line, parsed with clap, the check of its
//! values and the choice between the report (`machine`), the extensions
//! (`extensions`), the benchmarks (`benchmark`) and the artifact validator.

pub(crate) mod benchmark;
pub(crate) mod extensions;
pub(crate) mod machine;
pub(crate) mod probe;

use crate::dispatch::{Host, error, print};
use crate::host::crt::text_output;
use crate::options::command::{self, Bytes, path, text};

/// The parsed command line.
#[derive(Debug, Clone, PartialEq, Eq, clap::Parser)]
#[command(
    name = "gufo diagnose",
    about = "Run non-interactive system, hardware, and benchmark diagnostics for AMD RDNA 3.5 APUs."
)]
pub(crate) struct Request {
    /// Emit structured JSON output conforming to diagnostics schema v1.0.0
    #[arg(long)]
    pub json: bool,
    /// Generate canonical machine fingerprint and SHA-256 ID
    #[arg(long)]
    pub fingerprint: bool,
    /// Validate a diagnostic/benchmark artifact against schema & fingerprint
    #[arg(long, value_name = "PATH", value_parser = path())]
    pub validate_artifact: Option<Bytes>,
    /// Run benchmark suite: bandwidth, allocation
    #[arg(long, value_name = "NAME", value_parser = text())]
    pub benchmark: Option<Bytes>,
    /// Backends to benchmark (default: cpu,hip)
    #[arg(long, value_name = "CSV", value_parser = text(), default_value = "cpu,hip")]
    pub backends: Bytes,
    /// Number of warmup iterations (default: 3)
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub warmup: u32,
    /// Minimum benchmark repetitions (default: 10)
    #[arg(long, value_name = "N", default_value_t = 10)]
    pub repetitions: u32,
    /// Minimum duration per bandwidth path in ms (default: 2000)
    #[arg(long, value_name = "MS", default_value_t = 2000)]
    pub duration_ms: u32,
    /// Allocation diagnostic sizes in MiB (default: 64)
    #[arg(long, value_name = "CSV", value_parser = text(), default_value = "64")]
    pub working_set_mib: Bytes,
    /// Write command output to specified file
    #[arg(long, value_name = "PATH", value_parser = path())]
    pub output: Option<Bytes>,
    /// Diagnostic section to run: all, inventory, platform, gpu, npu, rdma, extensions
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "all")]
    pub section: Bytes,
}

/// Runs `gufo diagnose` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    match command::parse::<Request>(command::command::<Request>(&[]), &[], args) {
        Err(refused) => command::refuse(&refused),
        Ok((request, _)) => {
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
    if request.validate_artifact.is_some() {
        return Ok(Mode::ValidateArtifact);
    }
    // An empty name runs no benchmark.
    if let Some(benchmark) = request.benchmark.as_deref().filter(|name| !name.is_empty()) {
        if !BENCHMARKS.contains(&benchmark) {
            let mut message = b"Error: unsupported benchmark '".to_vec();
            message.extend_from_slice(benchmark);
            message.extend_from_slice(b"'. Supported: bandwidth, allocation\n");
            return Err(message);
        }
        if benchmark == b"bandwidth" {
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
        if request.repetitions == 0 {
            return Err(b"Error: --repetitions must be at least 1\n".to_vec());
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
pub(crate) fn write_output(content: &[u8], output: Option<&[u8]>) {
    let content = text_output(content);
    print(&content);
    let Some(output) = output else { return };
    if std::fs::write(crate::args::os_string(output), &content).is_err() {
        error(&[b"Warning: could not write output to file: ", output, b"\n"]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_text(args: &[&str]) -> Result<Request, String> {
        let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
        let parsed = command::parse::<Request>(command::command::<Request>(&[]), &[], &args);
        parsed.map(|(request, _)| request).map_err(|error| error.to_string())
    }

    #[test]
    fn defaults_and_values() {
        let request = parse_text(&[]).unwrap();
        assert_eq!(request.backends, b"cpu,hip");
        assert_eq!((request.warmup, request.repetitions, request.duration_ms), (3, 10, 2000));
        assert_eq!(request.working_set_mib, b"64");
        assert_eq!(request.section, b"all");
        let request =
            parse_text(&["--json", "--warmup=0", "--section", "gpu", "--output", "o"]).unwrap();
        assert!(request.json);
        assert_eq!(request.warmup, 0);
        assert_eq!(request.section, b"gpu");
        assert_eq!(request.output, Some(b"o".to_vec()));
        let help = parse_text(&["--help", "--bogus"]).unwrap_err();
        assert!(help.starts_with("Run non-interactive system"), "{help}");
    }

    #[test]
    fn rejects_bad_command_lines() {
        assert!(parse_text(&["--warmup", "x"]).unwrap_err().contains("'--warmup <N>'"));
        assert!(parse_text(&["--warmup", "4294967296"]).is_err());
        assert!(parse_text(&["--output="]).unwrap_err().starts_with("error: a value is required"));
        assert!(parse_text(&["--bogus"]).unwrap_err().starts_with("error: unexpected argument"));
        assert!(parse_text(&["--section"]).unwrap_err().starts_with("error: a value is required"));
    }

    fn base_request() -> Request {
        parse_text(&[]).unwrap()
    }

    #[test]
    fn validate_selects_modes_in_priority_order() {
        let mut request = base_request();
        assert_eq!(validate(&request), Ok(Mode::Report));

        request.fingerprint = true;
        assert_eq!(validate(&request), Ok(Mode::Fingerprint));

        request.benchmark = Some(b"bandwidth".to_vec());
        assert_eq!(validate(&request), Ok(Mode::Benchmark));

        request.validate_artifact = Some(b"artifact".to_vec());
        assert_eq!(validate(&request), Ok(Mode::ValidateArtifact));

        request.validate_artifact = None;
        request.benchmark = None;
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
        request.benchmark = Some(b"invalid".to_vec());
        assert!(validate(&request).unwrap_err().starts_with(b"Error: unsupported benchmark"));
    }

    #[test]
    fn bandwidth_validation_checks_backends() {
        let mut request = base_request();
        request.benchmark = Some(b"bandwidth".to_vec());
        request.backends = b"cpu,hip".to_vec();
        assert_eq!(validate(&request), Ok(Mode::Benchmark));

        request.backends = b"cuda".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: unknown bandwidth backend"));

        request.backends = b"".to_vec();
        assert!(validate(&request).unwrap_err().starts_with(b"Error: --backends requires"));
    }

    #[test]
    fn benchmarks_require_nonzero_repetitions() {
        for benchmark in [b"bandwidth".as_slice(), b"allocation", b"hip-allocation"] {
            let mut request = base_request();
            request.benchmark = Some(benchmark.to_vec());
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
        write_output(content, Some(path.to_string_lossy().as_bytes()));
        let expected: &[u8] = if cfg!(windows) { b"test output\r\n" } else { content };
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        std::fs::remove_file(&path).unwrap();

        // Without an output path it writes no file and must not panic.
        write_output(content, None);
    }
}
