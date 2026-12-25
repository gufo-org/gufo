//! Decodes image request bodies (OpenAI `/v1/images/generations` and
//! `/v1/images/edits`, A1111 `/sdapi/v1/txt2img` and `img2img`) into the
//! values C++ builds `ext::ImageRequest` from, with the checks, check order
//! and error messages of the C++ decoders it replaces (src/cli/serve/
//! image_api.cpp and sdapi.cpp at Gufo 0.37).
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod fields;
mod form;
mod loras;
mod openai;
mod sdapi;
mod size;

use gufo_json::{Limits, Value, ValueError, parse_value};
use std::borrow::Cow;

/// The route a body belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Generation = 0,
    Edit = 1,
    Txt2img = 2,
    Img2img = 3,
}

/// `GufoImageSource` of `gufo/image_service.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Upload = 0,
    Inline = 1,
    MaskUpload = 2,
    MaskInline = 3,
}

/// In: the defaults of an `ext::ImageRequest`. Out: the decoded values. Flags
/// are 0 or 1.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ImageOptions {
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub seed: u64,
    pub strength: f64,
    pub guidance_scale: f64,
    pub count: usize,
    pub has_guidance: u8,
    pub random_seed: u8,
    pub default_loras: u8,
    pub init_from_upload: u8,
    pub background: u8,
    pub mask_invert: u8,
}

/// An index into [`Loras`] and its scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageLora {
    pub index: usize,
    pub scale: f64,
}

/// Why a body has no request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// 400, or 404 for a model the service does not serve.
    Rejected(i32, Cow<'static, [u8]>),
    NoMemory,
    Stopped,
    MultipartInternal,
    Internal,
}

pub type Outcome<T> = Result<T, Failure>;

fn rejected<T>(status: i32, message: impl Into<Cow<'static, [u8]>>) -> Outcome<T> {
    Err(Failure::Rejected(status, message.into()))
}

pub fn bad_request<T>(message: &'static str) -> Outcome<T> {
    rejected(400, message.as_bytes())
}

/// A 400 naming a member; member names are short constants.
fn named<T>(message: String) -> Outcome<T> {
    rejected(400, message.into_bytes())
}

/// A 400 whose message ends with client bytes, reserved before it is built.
pub fn bad_request_with<T>(prefix: &str, tail: &[u8]) -> Outcome<T> {
    rejected(400, concat(&[prefix.as_bytes(), tail])?)
}

/// `parts` in one buffer, reserved before it is built.
fn concat(parts: &[&[u8]]) -> Outcome<Vec<u8>> {
    let mut out = Vec::new();
    let size = parts.iter().map(|part| part.len()).sum();
    out.try_reserve_exact(size).map_err(|_| Failure::NoMemory)?;
    parts.iter().for_each(|part| out.extend_from_slice(part));
    Ok(out)
}

/// `json::parse`, with the message of the exception it throws after `prefix`.
fn parse_json(text: &[u8], prefix: &str) -> Outcome<Value> {
    parse_value(text, Limits::NONE).or_else(|error| match error {
        ValueError::Rejected(reason) => {
            bad_request_with(&format!("{prefix}JSON parse error: "), reason.as_bytes())
        }
        ValueError::NoMemory => bad_request_with(prefix, b"std::bad_alloc"),
        ValueError::TooLarge | ValueError::Internal => {
            bad_request_with(prefix, b"JSON parser failed")
        }
    })
}

/// The registered adapters, parallel arrays; `paths` is empty for OpenAI.
#[derive(Clone, Copy)]
pub struct Loras<'a> {
    pub names: &'a [&'a [u8]],
    pub paths: &'a [&'a [u8]],
}

/// What the decoder asks of its caller.
pub trait Host {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool>;
    /// The decoded image's width and height, or `None` for inline text that
    /// is not base64.
    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>>;
    /// Takes the strings, borrowed from the body, and the chosen adapters.
    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[ImageLora]) -> Outcome<()>;
}

/// Decodes `body` for `api` with `options` holding the defaults; on success
/// `options` holds the decoded values and `host` has accepted the strings.
pub fn decode(
    api: Api,
    content_type: &[u8],
    body: &[u8],
    loras: &Loras<'_>,
    options: &mut ImageOptions,
    host: &mut impl Host,
) -> Outcome<()> {
    match api {
        Api::Generation => {
            let root = parse_json(body, "")?;
            let Value::Object(object) = &root else {
                return bad_request("request must be a JSON object");
            };
            openai::decode(fields::Fields::Json(object), None, loras, options, host)
        }
        Api::Edit => {
            let form = form::read(content_type, body, host)?;
            let fields = fields::Fields::Form(&form.fields);
            let uploads = openai::Uploads { images: &form.uploads, mask: form.mask };
            openai::decode(fields, Some(uploads), loras, options, host)
        }
        Api::Txt2img | Api::Img2img => {
            sdapi::decode(body, api == Api::Img2img, loras, options, host)
        }
    }
}

#[cfg(test)]
mod tests;
