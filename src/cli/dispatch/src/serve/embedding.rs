//! `gufo serve embedding` (`EmbeddingServeConfig`).

use super::{Command, Outcome, ServedNames, add_served_model_names, parse_modality, texts};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

#[repr(C)]
pub struct GufoCliServeEmbedding {
    pub model: GufoCliBytes,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    pub default_prompt_name: GufoCliBytes,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub default_prompt_name: Vec<u8>,
}

/// The arrays a `GufoCliServeEmbedding` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeEmbedding, Ffi) {
        let names = texts(&self.served_model_names);
        let config = GufoCliServeEmbedding {
            model: GufoCliBytes::new(&self.model),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            default_prompt_name: GufoCliBytes::new(&self.default_prompt_name),
        };
        (config, Ffi { _names: names })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    names: usize,
    default_prompt_name: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"gufo serve embedding",
            b"Serve EmbeddingGemma 2 text, image, audio and video embeddings.",
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"DIR",
            b"EmbeddingGemma 2 model directory",
            b"Model",
            Kind::Bytes,
        );
        let names = add_served_model_names(&mut parser);
        let default_prompt_name = parser.add(
            b"",
            b"--default-prompt-name",
            b"NAME",
            b"Checkpoint prompt for text inputs without prompt_name (default: none)",
            b"Model",
            Kind::Bytes,
        );
        Self { parser, model, names, default_prompt_name }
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
    let mut options = Options::new(b"embedding");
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
            served_model_names: names.0,
            default_prompt_name: parsed.bytes(options.default_prompt_name).unwrap_or_default(),
        };
        (server, tokens, config)
    }))
}
