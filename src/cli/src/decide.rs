//! `gufo decide`: command-line parsing, JSONL input and request execution in
//! Rust; the loaded model stays behind the host C ABI.

use std::io::{BufRead, BufReader, Read};

use crate::args::os_string;
use crate::dispatch::{Host, Registry, error, print};
use crate::host::crt::{crt_text_input, general, normalize_line};
use crate::options::command::{self, Bytes, path};
use crate::options::provider::provider_tokens;
use gufo_api::Decided;

/// The parsed command line (`GufoCliDecideRequest`).
#[derive(Debug, Clone, PartialEq, Eq, clap::Parser)]
#[command(
    name = "gufo decide",
    about = "Answer typed decision questions about text, images and audio with a decision model."
)]
pub(crate) struct Request {
    /// Decision model artifact
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Image/audio projector sidecar of models that take one
    #[arg(long, value_name = "GGUF", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Longest complete decision prompt (default: the model's, usually 8192)
    #[arg(short, long, value_name = "N", help_heading = "Model")]
    pub context: Option<u64>,
    /// Request file (default: standard input)
    #[arg(short = 'f', long, value_name = "JSON", value_parser = path(), help_heading = "Input")]
    pub request: Option<Bytes>,
    /// Read and answer one JSON request per line, keeping the model loaded
    #[arg(long, help_heading = "Input")]
    pub jsonl: bool,
    #[arg(skip)]
    pub provider_options: Vec<Bytes>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecisionError {
    pub message: Vec<u8>,
    pub code: i32,
}

/// Reads the requests, given what answers one, and returns the exit code.
pub(crate) type Run<'a> = dyn FnMut(&mut dyn FnMut(&[u8]) -> Decided) -> i32 + 'a;

fn validate_request(request: &Request) -> Result<(), ()> {
    if request.model.is_none() || request.context == Some(0) {
        return Err(());
    }
    Ok(())
}

fn report_error(error_value: &DecisionError) {
    error(&[&b"Error: "[..], &error_value.message, b"\n"]);
}

fn run_body(decide: &mut dyn FnMut(&[u8]) -> Decided, body: &[u8]) -> Result<(), DecisionError> {
    let decided = decide(body);
    if let Some(milliseconds) = decided.milliseconds {
        let timing = general(milliseconds);
        error(&[&b"Decision: "[..], timing.as_bytes(), b" ms\n"]);
    }
    let mut line = decided.result.map_err(|reason| DecisionError {
        message: reason.message,
        code: if reason.invalid_request { 2 } else { 1 },
    })?;
    line.push(b'\n');
    print(&line);
    Ok(())
}

/// Answers every body in the request input; `crt` applies the Windows CRT
/// text-mode input rules (CRLF and Ctrl-Z).
fn run_requests(decide: &mut dyn FnMut(&[u8]) -> Decided, request: &Request, crt: bool) -> i32 {
    let mut input_reader: Box<dyn BufRead> = match &request.request {
        None => Box::new(BufReader::new(std::io::stdin())),
        Some(path) => match std::fs::File::open(os_string(path)) {
            Ok(file) => Box::new(BufReader::new(file)),
            Err(_) => {
                return report_error_and_code(DecisionError {
                    message: b"cannot open request file".to_vec(),
                    code: 2,
                });
            }
        },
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
    host.decide(registry, &request, &mut |decide| run_requests(decide, &request, cfg!(windows)))
        .unwrap_or_else(report_error_and_code)
}

/// Runs `gufo decide` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let declared = host.provider_options(&registry, b"decide");
    let code = match command::parse::<Request>(command::command::<Request>(&declared), args) {
        Err(refused) => command::refuse(&refused),
        Ok((mut request, matches)) => {
            request.provider_options = provider_tokens(&matches, &declared);
            if !request.jsonl {
                host.print_banner(&[]);
            }
            execute(host, &registry, request)
        }
    };
    host.close_registry(registry);
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_api::DecideError;

    #[test]
    fn model_and_positive_context_are_required() {
        let mut request = Request {
            model: None,
            mmproj: None,
            request: None,
            context: Some(0),
            jsonl: false,
            provider_options: vec![],
        };
        assert!(validate_request(&request).is_err());
        request.model = Some(b"model".to_vec());
        for context in [Some(1), None] {
            request.context = context;
            assert_eq!(validate_request(&request), Ok(()));
        }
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
            assert_eq!(general(value), expected, "{value}");
        }
    }

    #[test]
    fn text_mode_normalizes_crlf_like_cpp_streams() {
        assert_eq!(crt_text_input(b"one\r\ntwo\r\n".to_vec()), b"one\ntwo\n");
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
            model: Some(b"model".to_vec()),
            mmproj: None,
            request: Some(path.to_string_lossy().as_bytes().to_vec()),
            context: None,
            jsonl,
            provider_options: vec![],
        };
        let mut seen = Vec::new();
        let code = run_requests(
            &mut |body: &[u8]| {
                seen.push(body.to_vec());
                let result = if body == b"bad" {
                    Err(DecideError { message: b"rejected".to_vec(), invalid_request: true })
                } else {
                    Ok(b"{}".to_vec())
                };
                Decided { result, milliseconds: Some(1.0) }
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
            model: Some(b"model".to_vec()),
            mmproj: None,
            request: Some(b"/nonexistent/gufo/request.json".to_vec()),
            context: None,
            jsonl: false,
            provider_options: vec![],
        };
        let mut called = false;
        let code = run_requests(
            &mut |_: &[u8]| {
                called = true;
                Decided { result: Ok(vec![]), milliseconds: None }
            },
            &request,
            false,
        );
        assert_eq!((code, called), (2, false));
    }
}
