//! `gufo serve audio-generation`, `gufo serve frame-postprocess` and
//! `gufo serve object-generation` (`MediaServeConfig`): the experimental
//! media modalities, one parser for the three.

use super::{
    Command, GufoCliString, GufoCliUnsigned, Outcome, ServedNames, add_served_model_names,
    parse_modality, string, texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

/// The media subcommands and their help summaries.
pub(crate) const SUBCOMMANDS: &[(&[u8], &[u8])] = &[
    (
        b"audio-generation",
        b"Serve an audio generation model (experimental: /v1/audio/music, /v1/audio/sound-effects).",
    ),
    (
        b"frame-postprocess",
        b"Serve an upscaling or frame interpolation model (experimental: /v1/images/upscale, /v1/videos/upscale, /v1/videos/interpolate).",
    ),
    (
        b"object-generation",
        b"Serve a 3D object generation model (experimental: /v1/3d/generations).",
    ),
];

#[repr(C)]
pub struct GufoCliServeMedia {
    /// The subcommand: `audio-generation`, `frame-postprocess` or
    /// `object-generation`.
    pub modality: GufoCliBytes,
    pub model: GufoCliBytes,
    pub root: GufoCliString,
    pub ttl_seconds: GufoCliUnsigned,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub modality: Vec<u8>,
    pub model: Vec<u8>,
    pub root: Option<Vec<u8>>,
    pub ttl_seconds: Option<u64>,
    pub served_model_names: Vec<Vec<u8>>,
}

/// The arrays a `GufoCliServeMedia` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeMedia, Ffi) {
        let names = texts(&self.served_model_names);
        let config = GufoCliServeMedia {
            modality: GufoCliBytes::new(&self.modality),
            model: GufoCliBytes::new(&self.model),
            root: string(&self.root),
            ttl_seconds: unsigned(self.ttl_seconds),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
        };
        (config, Ffi { _names: names })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    root: usize,
    ttl: usize,
    names: usize,
}

impl Command for Options {
    fn new(modality: &[u8]) -> Self {
        let summary = SUBCOMMANDS
            .iter()
            .find(|(name, _)| *name == modality)
            .map_or(&b""[..], |(_, summary)| summary);
        let usage = [&b"gufo serve "[..], modality].concat();
        let mut parser = Parser::new(&usage, summary);
        let model =
            parser.add(b"-m", b"--model", b"DIR", b"Model directory", b"Model", Kind::Bytes);
        let root = parser.add(
            b"",
            b"--root",
            b"DIR",
            b"Storage root for media jobs (default: media-jobs)",
            b"Storage",
            Kind::Bytes,
        );
        let ttl = parser.add(
            b"",
            b"--ttl",
            b"SEC",
            b"Completed-job TTL in seconds (default: 3600)",
            b"Storage",
            Kind::Unsigned,
        );
        let names = add_served_model_names(&mut parser);
        Self { parser, model, root, ttl, names }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

pub(crate) fn parse(
    modality: &[u8],
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(modality);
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
            modality: modality.to_vec(),
            model: parsed.bytes(options.model).unwrap_or_default(),
            root: parsed.bytes(options.root),
            ttl_seconds: parsed.unsigned(options.ttl),
            served_model_names: names.0,
        };
        (server, tokens, config)
    }))
}
