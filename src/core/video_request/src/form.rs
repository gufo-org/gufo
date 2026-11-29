//! The body's members, from a multipart form or JSON, as `ParseMultipartBody`
//! and `json::parse` in src/cli/serve/video_api.cpp read them.

use crate::{Failure, Outcome, bad_request, reject};
use gufo_http::multipart::{self, Failure as Parse, Field, Limits};
use gufo_json::{Object, Value, parse_value};

const INVALID_FORM: &str = "invalid_multipart_form";

/// One member: JSON, form text, or a keyframe file part.
#[derive(Clone, Copy)]
pub enum Item<'a, J = &'a Value> {
    Json(J),
    Text(&'a [u8]),
    Upload(&'a [u8]),
}

/// A form field's value; only the `gufo` field holds JSON.
pub type Entry<'b> = Item<'b, Value>;

/// The form's fields by name, in order.
pub type Form<'b> = Vec<(Vec<u8>, Entry<'b>)>;

#[derive(Clone, Copy)]
pub enum Fields<'a> {
    Json(&'a Object),
    Form(&'a [(Vec<u8>, Entry<'a>)]),
}

impl<'a> Fields<'a> {
    /// The member named `name`; null counts as present.
    pub fn find(self, name: &str) -> Option<Item<'a>> {
        let fields = match self {
            Self::Json(object) => return object.get(name).map(Item::Json),
            Self::Form(fields) => fields,
        };
        let (_, entry) = fields.iter().find(|(key, _)| key == name.as_bytes())?;
        Some(match entry {
            Entry::Json(value) => Item::Json(value),
            &Entry::Text(bytes) => Item::Text(bytes),
            &Entry::Upload(bytes) => Item::Upload(bytes),
        })
    }
}

/// A form field: the `gufo` text is a JSON object, keyframe file parts keep
/// their bytes, and other file parts read as "".
fn entry<'b>(field: &Field<'_, 'b>) -> Outcome<Entry<'b>> {
    let (name, content) = (field.name, field.content);
    if name == b"gufo" && !field.has_filename {
        let message = match parse_value(content, gufo_json::Limits::NONE) {
            Ok(value @ Value::Object(_)) => return Ok(Entry::Json(value)),
            Ok(_) => "multipart 'gufo' field must contain a JSON object",
            Err(_) => "multipart 'gufo' field must contain valid JSON",
        };
        return bad_request(INVALID_FORM, message);
    }
    Ok(match field.has_filename {
        true if name == b"first_frame" || name == b"last_frame" => Entry::Upload(content),
        true => Entry::Text(b""),
        false => Entry::Text(content),
    })
}

/// The form's fields, at most 16 with unique names, or `None` when the body
/// is not a form.
pub fn read<'b>(content_type: &[u8], body: &'b [u8]) -> Outcome<Option<Form<'b>>> {
    let (mut fields, mut failure) = (Vec::new(), None);
    let limits = Limits {
        max_fields: 16,
        unique_names: true,
    };
    let result = multipart::parse(content_type, body, limits, &mut |field| {
        let taken = entry(&field).and_then(|entry| {
            let name = crate::body::copy(field.name)?;
            fields.try_reserve(1).map_err(|_| Failure::NoMemory)?;
            fields.push((name, entry));
            Ok(())
        });
        taken.map_err(|error| failure = Some(error)).is_ok()
    });
    let message = match (failure, result) {
        (Some(failure), _) => return Err(failure),
        (_, Ok(())) => return Ok(Some(fields)),
        (_, Err(Parse::NotFormData)) => return Ok(None),
        (_, Err(Parse::Boundary)) => "multipart video request has an invalid boundary",
        (_, Err(Parse::TooManyFields)) => "multipart video request contains too many fields",
        (_, Err(Parse::Duplicate(_))) => "multipart video request repeats a field",
        (_, Err(Parse::Malformed(message))) => message,
        (_, Err(Parse::NoMemory)) => return Err(Failure::MultipartInternal),
        (_, Err(Parse::Stopped)) => return Err(Failure::Internal),
    };
    bad_request(INVALID_FORM, message)
}

/// `TrimAscii`: C `isspace` in the C locale, which includes `\v` and `\f`.
fn trim(text: &[u8]) -> &[u8] {
    let space = |byte: &u8| matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let start = text.iter().position(|b| !space(b)).unwrap_or(text.len());
    let end = text
        .iter()
        .rposition(|b| !space(b))
        .map_or(start, |at| at + 1);
    &text[start..end]
}

/// The JSON body, after the media type check that a non-form body passes.
pub fn json(content_type: &[u8], body: &[u8]) -> Outcome<Value> {
    let media = content_type.split(|&byte| byte == b';').next();
    let media = trim(media.unwrap_or(b""));
    if !content_type.is_empty() && !media.eq_ignore_ascii_case(b"application/json") {
        let message = "video requests must use application/json or multipart/form-data";
        return reject(415, "unsupported_media_type", message.as_bytes());
    }
    // `catch (const std::exception&)` took std::bad_alloc too.
    parse_value(body, gufo_json::Limits::NONE)
        .or_else(|_| bad_request("parse_error", "request body must be valid JSON"))
}
