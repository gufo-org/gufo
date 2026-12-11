//! `gufo serve image` (`ImageServeConfig`).

use super::{
    Command, GufoCliServePair, GufoCliUnsigned, Outcome, ServedNames, add_served_model_names,
    pairs, parse_modality, split_name_value, texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::parser::{self, Kind, Parser};
use crate::provider::Declared;

/// `--lora-default NAME:SCALE`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliServeLoraDefault {
    pub name: GufoCliBytes,
    pub scale: f32,
}

#[repr(C)]
pub struct GufoCliServeImage {
    pub model: GufoCliBytes,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    /// `--lora NAME=PATH`, in command-line order.
    pub loras: *const GufoCliServePair,
    pub lora_count: usize,
    pub lora_defaults: *const GufoCliServeLoraDefault,
    pub lora_default_count: usize,
    pub steps_default: GufoCliUnsigned,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub served_model_names: Vec<Vec<u8>>,
    pub loras: Vec<(Vec<u8>, Vec<u8>)>,
    pub lora_defaults: Vec<(Vec<u8>, f32)>,
    pub steps_default: Option<u64>,
}

/// The arrays a `GufoCliServeImage` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
    _loras: Vec<GufoCliServePair>,
    _defaults: Vec<GufoCliServeLoraDefault>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeImage, Ffi) {
        let names = texts(&self.served_model_names);
        let loras = pairs(&self.loras);
        let defaults: Vec<_> = self
            .lora_defaults
            .iter()
            .map(|(name, scale)| GufoCliServeLoraDefault {
                name: GufoCliBytes::new(name),
                scale: *scale,
            })
            .collect();
        let config = GufoCliServeImage {
            model: GufoCliBytes::new(&self.model),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            loras: loras.as_ptr(),
            lora_count: loras.len(),
            lora_defaults: defaults.as_ptr(),
            lora_default_count: defaults.len(),
            steps_default: unsigned(self.steps_default),
        };
        (config, Ffi { _names: names, _loras: loras, _defaults: defaults })
    }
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
    Ok(parsed.map(|(mut server, tokens, parsed)| {
        // Edits accept up to 20 MiB of reference images; the 8 MiB default
        // rejected an 8-reference edit with 413. A given --max-request-bytes
        // keeps its value.
        server.max_request_bytes.get_or_insert(32 << 20);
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
