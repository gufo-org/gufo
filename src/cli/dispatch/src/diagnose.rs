//! `gufo diagnose`: the command line, parsed with clap; src/cli/diagnose
//! checks the values and runs the diagnostics.

use std::ffi::c_void;

use crate::abi::{GufoCliBytes, GufoCliDiagnoseCollectFn};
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

/// The shim's verdict for one collection request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Collected {
    /// The diagnostic ran and its report is healthy.
    Ok,
    /// The diagnostic ran but reported a failure.
    Fail,
    /// The request was rejected; `message` is the shim's reason.
    Error(Vec<u8>),
}

/// One collected diagnostic: rendered content plus its verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Collection {
    pub content: Vec<u8>,
    pub status: Collected,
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

/// The modes, in the order the old `RunDiagnose` tried them.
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

/// The mode `request` selects, or the usage error the old `RunDiagnose`
/// printed for it. Validation precedes mode selection, exactly as before.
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

/// Builds the shim's request from `request`, leaving file output to Rust.
pub(crate) fn collect_request(request: &Request) -> GufoCliDiagnoseRequest {
    let mut ffi = request.ffi();
    ffi.output = GufoCliBytes::EMPTY;
    ffi
}

/// Copies a collection result into Rust-owned storage during the callback.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_collection_result(
    context: *mut c_void,
    content: GufoCliBytes,
    status: i32,
) {
    // SAFETY: the caller provides a valid result slot for the duration of the call.
    let slot = unsafe { &mut *context.cast::<Option<(Vec<u8>, i32)>>() };
    // SAFETY: the callback's byte range is readable for the duration of the call.
    let content = unsafe { content.get() }.unwrap_or_default().to_vec();
    *slot = Some((content, status));
}

/// Runs `collection` through the shim and renders its verdict.
#[allow(unsafe_code)]
pub(crate) fn run_collection(
    collect: GufoCliDiagnoseCollectFn,
    request: &Request,
) -> Result<Collection, Vec<u8>> {
    let Some(collect) = collect else {
        return Err(b"diagnose: missing collection callback\n".to_vec());
    };
    let ffi = collect_request(request);
    let mut result: Option<(Vec<u8>, i32)> = None;
    // SAFETY: the host's callback; `ffi` and `result` outlive the call, and the
    // result callback copies all borrowed data before returning.
    unsafe { collect((&raw mut result).cast(), &ffi, Some(receive_collection_result)) };
    let Some((content, status)) = result else {
        return Err(b"diagnose: missing collection result\n".to_vec());
    };
    let status = match status {
        0 => Collected::Ok,
        1 => Collected::Fail,
        2 => Collected::Error(content.clone()),
        other => {
            return Err(format!("diagnose: unexpected collection status {}\n", other).into_bytes());
        }
    };
    Ok(Collection { content, status })
}

#[cfg(any(windows, test))]
fn crt_text_output_bytes(content: &[u8]) -> Vec<u8> {
    let end = content.iter().position(|&byte| byte == 0x1A).unwrap_or(content.len());
    let mut output = Vec::with_capacity(end.saturating_mul(2));
    for &byte in &content[..end] {
        if byte == b'\n' {
            output.push(b'\r');
        }
        output.push(byte);
    }
    output
}

#[cfg(windows)]
fn text_output_bytes(content: &[u8]) -> Vec<u8> {
    crt_text_output_bytes(content)
}

#[cfg(not(windows))]
fn text_output_bytes(content: &[u8]) -> Vec<u8> {
    content.to_vec()
}

/// Writes `content` to the output file when one was asked for, and always to
/// stdout. A file that cannot be opened warns on stderr, as before.
pub(crate) fn write_output(content: &[u8], output: &[u8]) {
    let content = text_output_bytes(content);
    print(&content);
    if output.is_empty() {
        return;
    }
    match std::fs::write(crate::args::os_string(output), &content) {
        Ok(()) => {}
        Err(error) => {
            let mut message = b"Warning: could not write output to file: ".to_vec();
            message.extend_from_slice(output);
            message.push(b'\n');
            let _ = error;
            eprint!("{}", String::from_utf8_lossy(&message));
        }
    }
}

pub(crate) fn write_collection_output(collection: &Collection, output: &[u8]) {
    if matches!(&collection.status, Collected::Error(_)) {
        return;
    }
    write_output(&collection.content, output);
}

/// The exit code `collection` earns.
pub(crate) fn exit_code(collection: &Collection) -> i32 {
    match &collection.status {
        Collected::Ok => 0,
        Collected::Fail => 1,
        Collected::Error(_) => 2,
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

    #[allow(unsafe_code)]
    #[test]
    fn collect_request_copies_all_fields() {
        let mut request = base_request();
        request.json = true;
        request.fingerprint = true;
        request.section = b"gpu".to_vec();
        request.validate_artifact = b"art".to_vec();
        request.benchmark = b"bandwidth".to_vec();
        request.backends = b"cpu".to_vec();
        request.warmup = 5;
        request.repetitions = 20;
        request.duration_ms = 3000;
        request.working_set_mib = b"128".to_vec();

        let ffi = collect_request(&request);
        assert!(ffi.json);
        assert!(ffi.fingerprint);
        // SAFETY: `ffi` and its byte ranges are owned by `request` and outlive this assertion.
        assert_eq!(unsafe { ffi.section.get() }.unwrap(), b"gpu");
        // SAFETY: `ffi` and its byte ranges are owned by `request` and outlive this assertion.
        assert_eq!(unsafe { ffi.validate_artifact.get() }.unwrap(), b"art");
        // SAFETY: `ffi` and its byte ranges are owned by `request` and outlive this assertion.
        assert_eq!(unsafe { ffi.benchmark.get() }.unwrap(), b"bandwidth");
        // SAFETY: `ffi` and its byte ranges are owned by `request` and outlive this assertion.
        assert_eq!(unsafe { ffi.backends.get() }.unwrap(), b"cpu");
        assert_eq!(ffi.warmup, 5);
        assert_eq!(ffi.repetitions, 20);
        assert_eq!(ffi.duration_ms, 3000);
        // SAFETY: `ffi` and its byte ranges are owned by `request` and outlive this assertion.
        assert_eq!(unsafe { ffi.working_set_mib.get() }.unwrap(), b"128");
    }

    #[test]
    fn exit_code_maps_status_to_i32() {
        let ok = Collection { content: vec![], status: Collected::Ok };
        assert_eq!(exit_code(&ok), 0);

        let fail = Collection { content: vec![], status: Collected::Fail };
        assert_eq!(exit_code(&fail), 1);

        let error = Collection { content: vec![], status: Collected::Error(b"msg".to_vec()) };
        assert_eq!(exit_code(&error), 2);
    }

    #[test]
    fn write_output_prints_and_writes_file() {
        let content = b"test output\n";

        // A unique path keeps parallel or repeated runs from colliding.
        let unique =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir()
            .join(format!("gufo_test_output_{}_{unique}.txt", std::process::id()));

        // The real branch: write_output must create the file with the content.
        write_output(content, path.to_string_lossy().as_bytes());
        assert_eq!(std::fs::read(&path).unwrap(), content);
        std::fs::remove_file(&path).unwrap();

        let rejected =
            Collection { content: Vec::new(), status: Collected::Error(b"invalid".to_vec()) };
        std::fs::write(&path, b"keep").unwrap();
        write_collection_output(&rejected, path.to_string_lossy().as_bytes());
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        std::fs::remove_file(&path).unwrap();

        // An empty output path writes no file and must not panic.
        write_output(content, b"");
    }

    #[test]
    fn crt_text_output_translates_newlines_and_stops_at_ctrl_z() {
        assert_eq!(crt_text_output_bytes(b"one\ntwo\x1aignored"), b"one\r\ntwo");
        assert_eq!(crt_text_output_bytes(b"one\r\n"), b"one\r\r\n");
    }

    #[allow(unsafe_code)]
    unsafe extern "C" fn collect_for_test(
        context: *mut c_void,
        _: *const GufoCliDiagnoseRequest,
        result: crate::abi::GufoCliDiagnoseCollectResultFn,
    ) {
        let content = GufoCliBytes::new(b"report");
        // SAFETY: the result callback and context are valid for this test call.
        unsafe { result.unwrap()(context, content, 0) };
    }

    #[test]
    fn run_collection_copies_callback_content() {
        let collection = run_collection(Some(collect_for_test), &base_request()).unwrap();
        assert_eq!(collection.content, b"report");
        assert_eq!(collection.status, Collected::Ok);
    }
}
