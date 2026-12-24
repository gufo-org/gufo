//! Reads a rerank request: llama-server's, Jina's and vLLM's form with
//! `documents`, and TEI's with `texts`.

use crate::ffi::{
    GUFO_API_PART_AUDIO, GUFO_API_PART_IMAGE, GUFO_API_PART_TEXT, GUFO_API_PART_VIDEO,
};
use crate::host::Raised;
use crate::memory::{no_memory, text};
use crate::reply::Answer;
use gufo_json::{Limits, Object, Value, ValueError, parse_value};
use std::fmt::Display;

/// Most documents one request may carry, as `RerankService::kMaxDocuments`.
pub const MAX_DOCUMENTS: usize = crate::ffi::GUFO_API_MAX_DOCUMENTS;

/// Why a request ends before its scores.
#[derive(Debug)]
pub enum Stop {
    Refused(Box<Answer>),
    Raised(Raised),
}

impl From<Box<Answer>> for Stop {
    fn from(answer: Box<Answer>) -> Self {
        Self::Refused(answer)
    }
}

impl From<Raised> for Stop {
    fn from(raised: Raised) -> Self {
        Self::Raised(raised)
    }
}

type Checked<T> = Result<T, Stop>;

fn refuse<T>(message: impl Display, code: &'static str) -> Checked<T> {
    let answer = Answer::service_error_from(400, &text(message)?, code)?;
    Err(Stop::Refused(Box::new(answer)))
}

pub fn parse(body: &[u8]) -> Checked<Value> {
    match parse_value(body, Limits::NONE) {
        Ok(value) => Ok(value),
        Err(ValueError::Rejected(reason)) => {
            refuse(format_args!("JSON parse error: {reason}"), "parse_error")
        }
        Err(_) => refuse("std::bad_alloc", "parse_error"),
    }
}

/// A part of a query or document; its value is `prefix` and `value`.
#[derive(Debug, PartialEq)]
pub struct Part<'a> {
    pub kind: u32,
    pub prefix: &'static str,
    pub value: &'a str,
}

impl<'a> Part<'a> {
    fn new(kind: u32, value: &'a str) -> Self {
        Self { kind, prefix: "", value }
    }
}

/// The parts of a query or document. Nearly all have one, which is kept here
/// to spare a block for each of up to `MAX_DOCUMENTS` documents.
#[derive(Debug, Default)]
pub struct Input<'a> {
    first: Option<Part<'a>>,
    more: Vec<Part<'a>>,
}

impl<'a> Input<'a> {
    pub fn parts(&self) -> impl Iterator<Item = &Part<'a>> {
        self.first.iter().chain(&self.more)
    }

    fn add(&mut self, part: Part<'a>) -> Result<(), Raised> {
        if self.first.is_none() {
            self.first = Some(part);
            return Ok(());
        }
        self.more.try_reserve(1).map_err(|_| no_memory())?;
        self.more.push(part);
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.parts().all(|part| part.prefix.is_empty() && part.value.is_empty())
    }
}

/// The text parts of `input`; joined, TEI's `return_text` returns them.
pub fn texts_of<'a>(input: &'a Input<'_>) -> impl Iterator<Item = &'a [u8]> {
    let texts = input.parts().filter(|part| part.kind == GUFO_API_PART_TEXT);
    texts.map(|part| part.value.as_bytes())
}

/// The member's value, or `None` when it is absent or null.
fn optional<'a>(object: &'a Object, name: &str) -> Option<&'a Value> {
    object.get(name).filter(|value| !matches!(value, Value::Null))
}

/// The source of an `input_video` or `input_audio` part: its `data`, else its
/// `url`, both strings; `format` is also allowed for audio and ignored, as in
/// `/v1/embeddings`. `None` when the part is malformed.
fn media_source<'a>(part: &'a Object, key: &str, allow_format: bool) -> Option<&'a str> {
    let media = part.get(key).and_then(Value::as_object).filter(|_| part.len() == 2)?;
    let known = |name: &str| matches!(name, "data" | "url") || (allow_format && name == "format");
    if !media.members().iter().all(|(name, value)| known(name) && value.as_str().is_some()) {
        return None;
    }
    let source = media.get("data").or_else(|| media.get("url"))?;
    source.as_str().filter(|source| !source.is_empty())
}

fn content_part<'a>(part: &'a Value) -> Checked<Part<'a>> {
    let kind = "invalid_parameter_type";
    let Value::Object(part) = part else {
        return refuse("content parts must be objects", kind);
    };
    match part.get("type").and_then(Value::as_str).unwrap_or("") {
        "text" => match part.get("text").and_then(Value::as_str) {
            Some(text) if part.len() == 2 => Ok(Part::new(GUFO_API_PART_TEXT, text)),
            _ => refuse("text parts require a 'text' string", kind),
        },
        // `video_url` is vLLM's spelling for Qwen3-VL-Reranker videos.
        name @ ("image_url" | "video_url") => {
            let (medium, value) = if name == "image_url" {
                ("image", GUFO_API_PART_IMAGE)
            } else {
                ("video", GUFO_API_PART_VIDEO)
            };
            let media = part.get(name).and_then(Value::as_object);
            let url = media
                .filter(|media| media.len() == 1 && part.len() == 2)
                .and_then(|media| media.get("url"))
                .and_then(Value::as_str)
                .filter(|url| !url.is_empty());
            match url {
                Some(url) => Ok(Part::new(value, url)),
                None => {
                    refuse(format_args!("{medium} parts require '{name}': {{'url': '...'}}"), kind)
                }
            }
        }
        "input_video" => match media_source(part, "input_video", false) {
            Some(source) => Ok(Part::new(GUFO_API_PART_VIDEO, source)),
            None => refuse("video parts require 'input_video': {'data' or 'url': '...'}", kind),
        },
        "input_audio" => match media_source(part, "input_audio", true) {
            Some(source) => Ok(Part::new(GUFO_API_PART_AUDIO, source)),
            None => refuse("audio parts require 'input_audio': {'data' or 'url': '...'}", kind),
        },
        other => {
            refuse(format_args!("unsupported rerank content type: {other}"), "unsupported_input")
        }
    }
}

/// The parts of a `{"content": [...]}` query or document, in order: the text,
/// `image_url`, `input_video` and `input_audio` parts `/v1/embeddings` takes,
/// and vLLM's `video_url` parts. The runner decides which kinds it scores.
fn parts_of<'a>(content: &'a Value, what: &str) -> Checked<Input<'a>> {
    let Some(items) = content.as_array().filter(|items| !items.is_empty()) else {
        return refuse(
            format_args!("{what} 'content' must be a non-empty array"),
            "invalid_parameter_type",
        );
    };
    let mut input = Input::default();
    for item in items {
        input.add(content_part(item)?)?;
    }
    if input.is_empty() {
        return refuse(format_args!("{what} 'content' must not be empty"), "empty_input");
    }
    Ok(input)
}

fn text_part(value: &str) -> Option<Part<'_>> {
    Some(Part::new(GUFO_API_PART_TEXT, value))
}

/// An image given as llama-server's and Jina's `image` member: a URL, a data
/// URL, or raw base64, which becomes a data URL as in `/v1/embeddings`'
/// `multimodal_data` (the image reader identifies the format by its bytes).
fn image_part(value: &str) -> Option<Part<'_>> {
    let raw = !value.starts_with("data:") && !value.contains("://");
    let prefix = if raw { "data:image/jpeg;base64," } else { "" };
    (!value.is_empty()).then_some(Part { kind: GUFO_API_PART_IMAGE, prefix, value })
}

/// Appends the strings of llama-server's `text` or `image` member, a string or
/// an array of strings; false when it is neither.
fn append_strings<'a>(
    member: &'a Value,
    part: fn(&'a str) -> Option<Part<'a>>,
    input: &mut Input<'a>,
) -> Result<bool, Raised> {
    let items = match member {
        Value::Array(items) => items.as_slice(),
        item => std::slice::from_ref(item),
    };
    for item in items {
        let Some(part) = item.as_str().and_then(part) else { return Ok(false) };
        input.add(part)?;
    }
    Ok(!items.is_empty())
}

/// A query or document: a string; llama-server's `{"text": ..., "image": ...}`
/// object, where each member is a string or an array of strings and the
/// images follow the text, as llama-server orders them; or a
/// `{"content": [...]}` object of parts (see `parts_of`). Any other member,
/// such as `video`, is rejected.
fn input_of<'a>(value: &'a Value, what: &str) -> Checked<Input<'a>> {
    let kind = "invalid_parameter_type";
    let mut input = Input::default();
    if let Value::String(text) = value {
        input.add(Part::new(GUFO_API_PART_TEXT, text))?;
        return Ok(input);
    }
    if let Value::Object(object) = value {
        let set = || object.members().iter().filter(|(_, member)| !matches!(member, Value::Null));
        if let Some(content) = optional(object, "content") {
            if set().any(|(key, _)| key != "content") {
                return refuse(
                    format_args!("{what} takes 'text' and 'image' or 'content', not both"),
                    kind,
                );
            }
            return parts_of(content, what);
        }
        if let Some((key, _)) = set().find(|(key, _)| key != "text" && key != "image") {
            return refuse(
                format_args!(
                    "{what} member '{key}' is not supported; send videos and audio as 'content' parts"
                ),
                "unsupported_input",
            );
        }
        let (text, image) = (optional(object, "text"), optional(object, "image"));
        if let Some(text) = text
            && !append_strings(text, text_part, &mut input)?
        {
            return refuse(
                format_args!("{what} 'text' must be a string or a non-empty array of strings"),
                kind,
            );
        }
        if let Some(image) = image
            && !append_strings(image, image_part, &mut input)?
        {
            return refuse(
                format_args!(
                    "{what} 'image' must be a non-empty string or a non-empty array of them"
                ),
                kind,
            );
        }
        if text.is_some() || image.is_some() {
            return Ok(input);
        }
    }
    refuse(
        format_args!(
            "{what} must be a string or an object with 'text' and 'image' members or a 'content' array"
        ),
        kind,
    )
}

#[derive(Debug)]
pub struct Request<'a> {
    /// The request has TEI's form.
    pub tei: bool,
    pub query: Input<'a>,
    pub documents: Vec<Input<'a>>,
    /// The documents as sent.
    pub sent: &'a [Value],
    pub top_n: usize,
    pub return_text: bool,
    pub return_documents: bool,
    pub instruction: &'a str,
    pub truncate: bool,
}

fn boolean(root: &Object, name: &str) -> Checked<bool> {
    match optional(root, name) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => refuse(format_args!("'{name}' must be a boolean"), "invalid_parameter_type"),
    }
}

/// `serves` tells whether a name is one of the loaded model's. As in
/// llama.cpp, unknown members are ignored.
pub fn read<'a>(root: &'a Value, serves: impl FnOnce(&str) -> bool) -> Checked<Request<'a>> {
    let Value::Object(root) = root else {
        return refuse("request body must be a JSON object", "invalid_request_body");
    };
    match optional(root, "model") {
        None => {}
        // An empty name selects the loaded model, as a missing one does.
        Some(Value::String(model)) => {
            if !model.is_empty() && !serves(model) {
                let message = b"requested rerank model is not loaded";
                return Err(Box::new(Answer::service_error(404, message, "model_not_found")).into());
            }
        }
        Some(_) => return refuse("'model' must be a string", "invalid_parameter_type"),
    }
    read_inputs(root)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn read_inputs(root: &Object) -> Checked<Request<'_>> {
    // llama.cpp tells the TEI form by the presence of `texts`, whatever else
    // the body holds.
    let tei = root.get("texts").is_some();
    let Some(query) = optional(root, "query") else {
        return refuse("\"query\" must be provided", "missing_query");
    };
    let query = input_of(query, "'query'")?;
    if query.is_empty() {
        return refuse("'query' must not be empty", "empty_query");
    }
    let sent = optional(root, "documents").or_else(|| optional(root, "texts"));
    let Some(sent) = sent.and_then(Value::as_array).filter(|sent| !sent.is_empty()) else {
        return refuse(
            "\"documents\" must be a non-empty array of strings or objects",
            "invalid_documents",
        );
    };
    if sent.len() > MAX_DOCUMENTS {
        return refuse(
            format_args!("a request takes at most {MAX_DOCUMENTS} documents"),
            "too_many_documents",
        );
    }
    let mut documents = Vec::new();
    documents.try_reserve_exact(sent.len()).map_err(|_| no_memory())?;
    for item in sent {
        documents.push(input_of(item, "each document")?);
    }
    let mut top_n = documents.len();
    if let Some(value) = optional(root, "top_n") {
        let Some(number) =
            value.as_number().map(gufo_json::Number::value).filter(|number| number.fract() == 0.0)
        else {
            return refuse("\"top_n\" must be an integer", "invalid_parameter_type");
        };
        if number < 0.0 {
            return refuse("\"top_n\" must be >= 0", "invalid_top_n");
        }
        top_n = top_n.min(number as usize);
    }
    // `return_text` belongs to the TEI form only, as in llama.cpp, and
    // `return_documents` to the Jina form, as in vLLM and Jina; off by
    // default, as llama-server returns no documents.
    let return_text = tei && boolean(root, "return_text")?;
    let return_documents = !tei && boolean(root, "return_documents")?;
    // Gufo's own members: the instruction of an instruction-following
    // reranker, and TEI's `truncate`.
    let instruction = match optional(root, "instruction") {
        None => "",
        Some(Value::String(instruction)) => instruction,
        Some(_) => return refuse("'instruction' must be a string", "invalid_parameter_type"),
    };
    let truncate = boolean(root, "truncate")?;
    Ok(Request {
        tei,
        query,
        documents,
        sent,
        top_n,
        return_text,
        return_documents,
        instruction,
        truncate,
    })
}
