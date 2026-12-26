//! `gufo serve image`.

use super::{Modality, Pair, pair};
use crate::args::into_bytes;
use crate::options::command::{Bytes, path, text};
use clap::builder::{OsStringValueParser, TypedValueParser};

#[derive(Debug, Clone, Default, PartialEq, clap::Args)]
pub(crate) struct Config {
    /// Image model directory (Diffusers layout)
    #[arg(short, long, value_name = "DIR", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
    /// Register a LoRA adapter for the Qwen-Image-2.1 transformer; requests select it by name
    /// (repeatable)
    #[arg(long = "lora", value_name = "NAME=PATH", value_parser = pair())]
    #[arg(help_heading = "Model")]
    pub loras: Vec<Pair>,
    /// Apply a registered --lora to requests that omit 'loras' (repeatable)
    #[arg(long = "lora-default", value_name = "NAME:SCALE", value_parser = lora_default())]
    #[arg(help_heading = "Model")]
    pub lora_defaults: Vec<(Bytes, f32)>,
    /// Denoising steps for requests that omit 'steps' (2-100)
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(2..=100))]
    #[arg(help_heading = "Model")]
    pub steps_default: Option<u64>,
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn modality(self) -> Modality {
        Modality::Image(self)
    }
}

/// Reads `NAME:SCALE`, with the scale after the last `:`.
fn lora_default() -> impl TypedValueParser<Value = (Bytes, f32)> {
    OsStringValueParser::new().try_map(|value| {
        let mut name = into_bytes(value);
        let separator = name.iter().rposition(|&byte| byte == b':').filter(|&at| at != 0);
        let scale = separator.and_then(|separator| {
            std::str::from_utf8(&name[separator + 1..]).ok()?.parse::<f32>().ok()
        });
        name.truncate(separator.unwrap_or_default());
        scale.map(|scale| (name, scale)).ok_or("must be NAME:SCALE")
    })
}
