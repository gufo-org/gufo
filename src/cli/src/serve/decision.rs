//! `gufo serve decision`.

use super::{Command, Outcome, ServedNames, add_served_model_names, parse_modality};
use crate::options::parser::{Kind, Parser};
use crate::options::provider::Declared;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub context: Option<u64>,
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
