//! `gufo decide`: command-line parsing, JSONL input and request execution in
//! Rust; the loaded decision service stays behind the host C ABI.

use std::ffi::c_void;
use std::io::{BufRead, BufReader, Read};

use crate::args::os_string;
use crate::dispatch::{Host, Registry, error, print, usage_error};
use crate::parser::{Kind, Parser};
use crate::provider::ProviderOptions;

/// The parsed command line (`GufoCliDecideRequest`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub request: Vec<u8>,
    pub context: u64,
    pub jsonl: bool,
    pub provider_options: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecisionError {
    pub message: Vec<u8>,
    pub code: i32,
}

/// The C++ service result plus the timing captured before JSON dumping.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DecisionResponse {
    pub result: Result<Vec<u8>, DecisionError>,
    pub milliseconds: f64,
    pub report_timing: bool,
}

/// An opaque C++ decision service, owned by the Rust command.
pub(crate) struct DecisionService(pub(crate) *mut c_void);

fn validate_request(request: &Request) -> Result<(), ()> {
    if request.model.is_empty() || request.context == 0 {
        return Err(());
    }
    Ok(())
}

fn crlf_to_lf(input: Vec<u8>) -> Vec<u8> {
    let mut output = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if input[index] == b'\r' && input.get(index + 1) == Some(&b'\n') {
            index += 1;
        }
        output.push(input[index]);
        index += 1;
    }
    output
}

fn crt_text_input(input: Vec<u8>) -> Vec<u8> {
    let end = input.iter().position(|&byte| byte == 0x1A).unwrap_or(input.len());
    crlf_to_lf(input[..end].to_vec())
}

/// Strips `getline`'s newline and, in CRT text mode, handles CRLF and Ctrl-Z.
/// The return value is false when Ctrl-Z ends the input after this line.
fn normalize_line(line: &mut Vec<u8>, crt: bool) -> bool {
    if crt && let Some(end) = line.iter().position(|&byte| byte == 0x1A) {
        line.truncate(end);
        return false;
    }
    if line.last() == Some(&b'\n') {
        line.pop();
        if crt && line.last() == Some(&b'\r') {
            line.pop();
        }
    }
    true
}

fn format_milliseconds(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let scientific = format!("{:.5e}", value);
    let (mantissa, exponent) = scientific.split_once('e').expect("scientific float");
    let exponent: i32 = exponent.parse().expect("float exponent");
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut output = String::new();
    if negative {
        output.push('-');
    }
    if !(-4..6).contains(&exponent) {
        output.push(digits.as_bytes()[0] as char);
        let fraction = digits[1..].trim_end_matches('0');
        if !fraction.is_empty() {
            output.push('.');
            output.push_str(fraction);
        }
        output.push('e');
        output.push(if exponent < 0 { '-' } else { '+' });
        output.push_str(&format!("{:02}", exponent.abs()));
        return output;
    }
    let decimal = exponent + 1;
    if decimal <= 0 {
        output.push_str("0.");
        output.push_str(&"0".repeat((-decimal) as usize));
        output.push_str(&digits);
    } else if decimal as usize >= digits.len() {
        output.push_str(&digits);
        output.push_str(&"0".repeat(decimal as usize - digits.len()));
    } else {
        let split = decimal as usize;
        output.push_str(&digits[..split]);
        output.push('.');
        output.push_str(&digits[split..]);
    }
    if output.contains('.') {
        while output.ends_with('0') {
            output.pop();
        }
        if output.ends_with('.') {
            output.pop();
        }
    }
    output
}

fn report_error(error_value: &DecisionError) {
    error(&[&b"Error: "[..], &error_value.message, b"\n"]);
}

fn run_body(
    decide: &mut impl FnMut(&[u8]) -> DecisionResponse,
    body: &[u8],
) -> Result<(), DecisionError> {
    let response = decide(body);
    if response.report_timing {
        let timing = format_milliseconds(response.milliseconds);
        error(&[&b"Decision: "[..], timing.as_bytes(), b" ms\n"]);
    }
    match response.result {
        Ok(output) => {
            let mut line = output;
            line.push(b'\n');
            print(&line);
            Ok(())
        }
        Err(error_value) => Err(error_value),
    }
}

/// Answers every body in the request input; `crt` applies the Windows CRT
/// text-mode input rules (CRLF and Ctrl-Z).
fn run_requests(
    decide: &mut impl FnMut(&[u8]) -> DecisionResponse,
    request: &Request,
    crt: bool,
) -> i32 {
    let mut input_reader: Box<dyn BufRead> = if request.request.is_empty() {
        Box::new(BufReader::new(std::io::stdin()))
    } else {
        match std::fs::File::open(os_string(&request.request)) {
            Ok(file) => Box::new(BufReader::new(file)),
            Err(_) => {
                return report_error_and_code(DecisionError {
                    message: b"cannot open request file".to_vec(),
                    code: 2,
                });
            }
        }
    };

    if request.jsonl {
        let mut line_buffer = Vec::new();
        loop {
            line_buffer.clear();
            let bytes_read = match input_reader.read_until(b'\n', &mut line_buffer) {
                Ok(n) => n,
                // The old istream loops stopped on a read error without
                // turning it into a new command error.
                Err(_) => break,
            };
            if bytes_read == 0 {
                break;
            }

            let more = normalize_line(&mut line_buffer, crt);

            if !line_buffer.is_empty()
                && let Err(error_value) = run_body(decide, &line_buffer)
            {
                report_error(&error_value);
                return error_value.code;
            }
            if !more {
                break;
            }
        }
    } else {
        let mut input = Vec::new();
        // istreambuf_iterator keeps the bytes read before a stream error.
        let _ = input_reader.read_to_end(&mut input);
        let input = if crt { crt_text_input(input) } else { input };
        if let Err(error_value) = run_body(decide, &input) {
            report_error(&error_value);
            return error_value.code;
        }
    }

    0
}

fn report_error_and_code(error_value: DecisionError) -> i32 {
    report_error(&error_value);
    error_value.code
}

fn execute(host: &impl Host, registry: &Registry, request: Request) -> i32 {
    if validate_request(&request).is_err() {
        error(&[b"Error: decide needs --model and a positive --context\n"]);
        return 2;
    }
    let service = match host.decide_create(registry, &request) {
        Ok(service) => service,
        Err(error_value) => return report_error_and_code(error_value),
    };
    let code = run_requests(&mut |body| host.decide(&service, body), &request, cfg!(windows));
    host.decide_close(service);
    code
}

/// Runs `gufo decide` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let mut parser = Parser::new(
        b"gufo decide [OPTIONS]",
        b"Answer typed decision questions about text, images and audio with a decision model.",
    );
    let model =
        parser.add(b"-m", b"--model", b"PATH", b"Decision model artifact", b"Model", Kind::Bytes);
    let mmproj = parser.add(
        b"",
        b"--mmproj",
        b"GGUF",
        b"Image/audio projector sidecar of models that take one",
        b"Model",
        Kind::Bytes,
    );
    let context = parser.add(
        b"-c",
        b"--context",
        b"N",
        b"Longest complete decision prompt (default: 8192)",
        b"Model",
        Kind::Unsigned,
    );
    let request = parser.add(
        b"-f",
        b"--request",
        b"JSON",
        b"Request file (default: standard input)",
        b"Input",
        Kind::Bytes,
    );
    let jsonl = parser.add(
        b"",
        b"--jsonl",
        b"",
        b"Read and answer one JSON request per line, keeping the model loaded",
        b"Input",
        Kind::Flag,
    );
    let declared = host.provider_options(&registry, b"decide");
    let provider = ProviderOptions::register(&mut parser, &declared);
    let code = match parser.parse(args, &|text| host.parse_float(text)) {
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
        Ok(parsed) => {
            if !parsed.flag(jsonl) {
                host.print_banner(&[]);
            }
            execute(
                host,
                &registry,
                Request {
                    model: parsed.bytes(model).unwrap_or_default(),
                    mmproj: parsed.bytes(mmproj).unwrap_or_default(),
                    request: parsed.bytes(request).unwrap_or_default(),
                    context: parsed.unsigned(context).unwrap_or(8192),
                    jsonl: parsed.flag(jsonl),
                    provider_options: provider.tokens(&parsed),
                },
            )
        }
    };
    host.close_registry(registry);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_and_positive_context_are_required() {
        let mut request = Request {
            model: vec![],
            mmproj: vec![],
            request: vec![],
            context: 0,
            jsonl: false,
            provider_options: vec![],
        };
        assert!(validate_request(&request).is_err());
        request.model = b"model".to_vec();
        request.context = 8192;
        assert_eq!(validate_request(&request), Ok(()));
    }

    #[test]
    fn timing_uses_cpp_defaultfloat_formatting() {
        let cases = [
            (0.0, "0"),
            (1.0, "1"),
            (1.23, "1.23"),
            (0.001234567, "0.00123457"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (100000.0, "100000"),
            (999999.9, "1e+06"),
            (1000000.0, "1e+06"),
            (0.000001234567, "1.23457e-06"),
        ];
        for (value, expected) in cases {
            assert_eq!(format_milliseconds(value), expected, "{value}");
        }
    }

    #[test]
    fn text_mode_normalizes_crlf_like_cpp_streams() {
        assert_eq!(crlf_to_lf(b"one\r\ntwo\r\n".to_vec()), b"one\ntwo\n");
        assert_eq!(crt_text_input(b"one\r\ntwo\x1aignored".to_vec()), b"one\ntwo");
    }

    #[test]
    fn line_normalization_matches_posix_and_crt_text_mode() {
        let mut posix = b"one\r\n".to_vec();
        assert!(normalize_line(&mut posix, false));
        assert_eq!(posix, b"one\r");

        let mut windows = b"one\r\n".to_vec();
        assert!(normalize_line(&mut windows, true));
        assert_eq!(windows, b"one");

        let mut windows = b"one\x1aignored".to_vec();
        assert!(!normalize_line(&mut windows, true));
        assert_eq!(windows, b"one");
    }

    /// Runs `run_requests` over `input` as a request file and returns the
    /// exit code and the bodies the service saw. A body `bad` fails with 2.
    fn answer(input: &[u8], jsonl: bool, crt: bool) -> (i32, Vec<Vec<u8>>) {
        // Tests run on parallel threads; the counter keeps their files apart.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("gufo_decide_test_{}_{unique}.jsonl", std::process::id()));
        std::fs::write(&path, input).unwrap();
        let request = Request {
            model: b"model".to_vec(),
            mmproj: vec![],
            request: path.to_string_lossy().as_bytes().to_vec(),
            context: 8192,
            jsonl,
            provider_options: vec![],
        };
        let mut seen = Vec::new();
        let code = run_requests(
            &mut |body: &[u8]| {
                seen.push(body.to_vec());
                let result = if body == b"bad" {
                    Err(DecisionError { message: b"rejected".to_vec(), code: 2 })
                } else {
                    Ok(b"{}".to_vec())
                };
                DecisionResponse { result, milliseconds: 1.0, report_timing: true }
            },
            &request,
            crt,
        );
        std::fs::remove_file(&path).unwrap();
        (code, seen)
    }

    #[test]
    fn jsonl_answers_each_nonempty_line_and_stops_at_the_first_error() {
        let bodies = |items: &[&[u8]]| items.iter().map(|item| item.to_vec()).collect::<Vec<_>>();
        assert_eq!(answer(b"one\n\ntwo", true, false), (0, bodies(&[b"one", b"two"])));
        assert_eq!(answer(b"one\nbad\ntwo\n", true, false), (2, bodies(&[b"one", b"bad"])));
        assert_eq!(answer(b"", true, false), (0, vec![]));
        // POSIX getline keeps the CR; CRT text mode drops it and ends at Ctrl-Z.
        assert_eq!(answer(b"one\r\n", true, false), (0, bodies(&[b"one\r"])));
        assert_eq!(
            answer(b"one\r\n\r\ntwo\x1athree\n", true, true),
            (0, bodies(&[b"one", b"two"]))
        );
    }

    #[test]
    fn whole_input_is_one_body() {
        assert_eq!(answer(b"a\r\nb\n", false, false), (0, vec![b"a\r\nb\n".to_vec()]));
        assert_eq!(answer(b"a\r\nb\x1ac", false, true), (0, vec![b"a\nb".to_vec()]));
        assert_eq!(answer(b"", false, false), (0, vec![vec![]]));
    }

    #[test]
    fn missing_request_file_is_a_usage_error() {
        let request = Request {
            model: b"model".to_vec(),
            mmproj: vec![],
            request: b"/nonexistent/gufo/request.json".to_vec(),
            context: 8192,
            jsonl: false,
            provider_options: vec![],
        };
        let mut called = false;
        let code = run_requests(
            &mut |_: &[u8]| {
                called = true;
                DecisionResponse { result: Ok(vec![]), milliseconds: 0.0, report_timing: false }
            },
            &request,
            false,
        );
        assert_eq!((code, called), (2, false));
    }
}
