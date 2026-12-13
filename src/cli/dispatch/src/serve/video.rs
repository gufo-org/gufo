//! `gufo serve video` (`VideoServeConfig`); it takes no provider options.

use super::{
    Command, GufoCliString, GufoCliUnsigned, ServedNames, Server, add_served_model_names,
    parse_modality, string, texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};

#[repr(C)]
pub struct GufoCliServeVideo {
    pub model: GufoCliBytes,
    pub root: GufoCliString,
    /// Without it, the pinned source manifest.
    pub manifest: GufoCliString,
    pub ttl_seconds: GufoCliUnsigned,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    pub loras: *const GufoCliBytes,
    pub lora_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub root: Option<Vec<u8>>,
    pub manifest: Option<Vec<u8>>,
    pub ttl_seconds: Option<u64>,
    pub served_model_names: Vec<Vec<u8>>,
    pub loras: Vec<Vec<u8>>,
}

/// The arrays a `GufoCliServeVideo` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
    _loras: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeVideo, Ffi) {
        let names = texts(&self.served_model_names);
        let loras = texts(&self.loras);
        let config = GufoCliServeVideo {
            model: GufoCliBytes::new(&self.model),
            root: string(&self.root),
            manifest: string(&self.manifest),
            ttl_seconds: unsigned(self.ttl_seconds),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            loras: loras.as_ptr(),
            lora_count: loras.len(),
        };
        (config, Ffi { _names: names, _loras: loras })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    root: usize,
    manifest: usize,
    ttl: usize,
    names: usize,
    lora: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"gufo serve video",
            b"Start the MiniMax H3 text-to-video HTTP generation server.",
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"DIR",
            b"Operator-supplied MiniMax H3 directory",
            b"Model",
            Kind::Bytes,
        );
        let root = parser.add(
            b"",
            b"--root",
            b"DIR",
            b"Storage root for persistent video jobs (default: video-jobs)",
            b"Storage",
            Kind::Bytes,
        );
        let manifest = parser.add(
            b"",
            b"--manifest",
            b"PATH",
            b"Pinned H3 manifest override",
            b"Storage",
            Kind::Bytes,
        );
        let ttl = parser.add(
            b"",
            b"--ttl",
            b"SEC",
            b"Completed-artifact TTL in seconds (default: 3600)",
            b"Storage",
            Kind::Unsigned,
        );
        let names = add_served_model_names(&mut parser);
        let lora = parser.add(
            b"",
            b"--lora",
            b"PATH[:SCALE]",
            b"Fold a MiniMax H3 LoRA safetensors adapter into transformer weights (repeatable)",
            b"Model",
            Kind::Custom,
        );
        Self { parser, model, root, manifest, ttl, names, lora }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

/// `None` when help was requested.
pub(crate) fn parse(
    args: &[&[u8]],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Result<Option<(Server, Config)>, Vec<u8>> {
    let mut options = Options::new(b"video");
    let mut names = ServedNames::default();
    let mut loras: Vec<Vec<u8>> = Vec::new();
    let names_index = options.names;
    let lora_index = options.lora;
    let parsed =
        parse_modality(&mut options.parser, true, &[], args, float, &mut |index, _, value| {
            if index == names_index {
                names.add(value)
            } else if index == lora_index {
                loras.push(value.to_vec());
                Ok(())
            } else {
                Ok(())
            }
        })?;
    Ok(parsed.map(|(server, _, parsed)| {
        let config = Config {
            model: parsed.bytes(options.model).unwrap_or_default(),
            root: parsed.bytes(options.root),
            manifest: parsed.bytes(options.manifest),
            ttl_seconds: parsed.unsigned(options.ttl),
            served_model_names: names.0,
            loras,
        };
        (server, config)
    }))
}
