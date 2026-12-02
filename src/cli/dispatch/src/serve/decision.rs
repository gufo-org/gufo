//! `gufo serve decision` (`DecisionServeConfig`).

use super::{
    Command, GufoCliServeUnsigned, Outcome, ServedNames, add_served_model_names, parse_modality,
    texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

#[repr(C)]
pub struct GufoCliServeDecision {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    pub context: GufoCliServeUnsigned,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub context: Option<u64>,
}

/// The arrays a `GufoCliServeDecision` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeDecision, Ffi) {
        let names = texts(&self.served_model_names);
        let config = GufoCliServeDecision {
            model: GufoCliBytes::new(&self.model),
            mmproj: GufoCliBytes::new(&self.mmproj),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            context: unsigned(self.context),
        };
        (config, Ffi { _names: names })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    mmproj: usize,
    names: usize,
    context: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser =
            Parser::new(b"gufo serve decision", b"Serve decision models (/v1/systemone).");
        let model = parser.add(
            b"-m",
            b"--model",
            b"PATH",
            b"Decision model artifact",
            b"Model",
            Kind::Bytes,
        );
        let mmproj = parser.add(
            b"",
            b"--mmproj",
            b"GGUF",
            b"Image/audio projector sidecar of models that take one",
            b"Model",
            Kind::Bytes,
        );
        let names = add_served_model_names(&mut parser);
        let context = parser.add(
            b"-c",
            b"--context",
            b"N",
            b"Longest complete decision prompt (default: 8192)",
            b"Model",
            Kind::Unsigned,
        );
        Self { parser, model, mmproj, names, context }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(b"decision");
    let mut names = ServedNames::default();
    let names_index = options.names;
    let parsed = parse_modality(
        &mut options.parser,
        false,
        declared,
        args,
        float,
        &mut |index, _, value| {
            if index == names_index { names.add(value) } else { Ok(()) }
        },
    )?;
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = Config {
            model: parsed.bytes(options.model).unwrap_or_default(),
            mmproj: parsed.bytes(options.mmproj).unwrap_or_default(),
            served_model_names: names.0,
            context: parsed.unsigned(options.context),
        };
        (server, tokens, config)
    }))
}
