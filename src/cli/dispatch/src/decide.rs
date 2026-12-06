//! `gufo decide`: the command line; src/cli/decide runs the request.

use crate::dispatch::{Host, error, print, usage_error};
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
            host.decide(
                &registry,
                &Request {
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
