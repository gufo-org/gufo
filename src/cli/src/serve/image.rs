//! `gufo serve image`.

use super::{
    Command, Outcome, ServedNames, add_served_model_names, parse_modality, split_name_value,
};
use crate::options::parser::{self, Kind, Parser};
use crate::options::provider::Declared;

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub loras: Vec<(Vec<u8>, Vec<u8>)>,
    pub lora_defaults: Vec<(Vec<u8>, f32)>,
    pub steps_default: Option<u64>,
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    names: usize,
    lora: usize,
    lora_default: usize,
    steps_default: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"gufo serve image",
            b"Serve image generation and editing (Qwen-Image-2.1 or an image extension provider).",
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"DIR",
            b"Image model directory (Diffusers layout)",
            b"Model",
            Kind::Bytes,
        );
        let names = add_served_model_names(&mut parser);
        let lora = parser.add(
            b"",
            b"--lora",
            b"NAME=PATH",
            b"Register a LoRA adapter for the Qwen-Image-2.1 transformer; requests select it by \
name (repeatable)",
            b"Model",
            Kind::Custom,
        );
        let lora_default = parser.add(
            b"",
            b"--lora-default",
            b"NAME:SCALE",
            b"Apply a registered --lora to requests that omit 'loras' (repeatable)",
            b"Model",
            Kind::Custom,
        );
        let steps_default = parser.add(
            b"",
            b"--steps-default",
            b"N",
            b"Denoising steps for requests that omit 'steps' (2-100)",
            b"Model",
            Kind::Custom,
        );
        Self { parser, model, names, lora, lora_default, steps_default }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

/// `--lora-default NAME:SCALE`: the scale after the last `:`, read whole by
/// `std::from_chars` (`chars`).
fn lora_default(
    value: &[u8],
    chars: &dyn Fn(&[u8]) -> Option<f32>,
) -> Result<(Vec<u8>, f32), Vec<u8>> {
    let invalid = || b"--lora-default expects NAME:SCALE".to_vec();
    let separator = match value.iter().rposition(|&byte| byte == b':') {
        Some(separator) if separator != 0 => separator,
        _ => return Err(invalid()),
    };
    let text = &value[separator + 1..];
    if text.is_empty() {
        return Err(invalid());
    }
    let scale = chars(text).ok_or_else(invalid)?;
    Ok((value[..separator].to_vec(), scale))
}

/// `--steps-default N`, in the request field's range.
fn steps_default(value: &[u8]) -> Result<u64, Vec<u8>> {
    parser::unsigned(value)
        .filter(|steps| (2..=100).contains(steps))
        .ok_or_else(|| b"--steps-default must be an integer from 2 to 100".to_vec())
}

pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
    chars: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(b"image");
    let mut names = ServedNames::default();
    let mut loras = Vec::new();
    let mut defaults = Vec::new();
    let mut steps = None;
    let (names_index, lora_index, default_index, steps_index) =
        (options.names, options.lora, options.lora_default, options.steps_default);
    let parsed = parse_modality(
        &mut options.parser,
        false,
        declared,
        args,
        float,
        &mut |index, _, value| {
            if index == names_index {
                names.add(value)
            } else if index == lora_index {
                loras.push(split_name_value(value, b"--lora")?);
                Ok(())
            } else if index == default_index {
                defaults.push(lora_default(value, chars)?);
                Ok(())
            } else if index == steps_index {
                steps = Some(steps_default(value)?);
                Ok(())
            } else {
                Ok(())
            }
        },
    )?;
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = Config {
            model: parsed.bytes(options.model).unwrap_or_default(),
            served_model_names: names.0,
            loras,
            lora_defaults: defaults,
            steps_default: steps,
        };
        (server, tokens, config)
    }))
}
