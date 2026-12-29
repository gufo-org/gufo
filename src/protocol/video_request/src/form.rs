//! The body's members, from a multipart form or JSON, as `ParseMultipartBody`
//! and `json::parse` read them in C++.

use crate::{Failure, MAX_REFERENCES, Outcome, bad_request, reject};
use gufo_http::multipart::{self, Failure as Parse, Field, Limits};
use gufo_json::{Object, Value, parse_value};

const INVALID_FORM: &str = "invalid_multipart_form";

/// One member: JSON, form text, or a keyframe or reference file part.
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
        Some(entry.item())
    }

    /// The form's fields named `name`, in order; none for a JSON body.
    pub fn all(self, name: &str) -> impl Iterator<Item = Item<'a>> {
        let fields = match self {
            Self::Json(_) => &[][..],
            Self::Form(fields) => fields,
        };
        let named = fields.iter().filter(move |(key, _)| key == name.as_bytes());
        named.map(|(_, entry)| entry.item())
    }
}

impl<'b> Entry<'b> {
    fn item(&self) -> Item<'_> {
        match self {
            Self::Json(value) => Item::Json(value),
            Self::Text(bytes) => Item::Text(bytes),
            Self::Upload(bytes) => Item::Upload(bytes),
        }
    }
}

/// The file parts that keep their bytes.
const UPLOADS: [&[u8]; 3] = [b"first_frame", b"last_frame", REFERENCES];
/// The one field a form may repeat.
const REFERENCES: &[u8] = b"references";
/// Fields beside the references.
const MAX_FIELDS: usize = 16;

/// A form field: the `gufo` text is a JSON object, keyframe and reference file
/// parts keep their bytes, and other file parts read as "".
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
        true if UPLOADS.contains(&name) => Entry::Upload(content),
        true => Entry::Text(b""),
        false => Entry::Text(content),
    })
}

/// The form's fields, at most 16 with unique names beside the references, or
/// `None` when the body is not a form.
pub fn read<'b>(content_type: &[u8], body: &'b [u8]) -> Outcome<Option<Form<'b>>> {
    const REPEATED: &str = "multipart video request repeats a field";
    const TOO_MANY: &str = "multipart video request contains too many fields";
    let (mut fields, mut failure) = (Form::new(), None);
    let mut others = 0;
    // One more than the references allowed, which the decoder then refuses.
    let limits = Limits { max_fields: MAX_FIELDS + MAX_REFERENCES + 1, unique_names: false };
    let result = multipart::parse(content_type, body, limits, &mut |field| {
        let repeats = fields.iter().any(|(name, _)| name == field.name);
        let taken = if field.name == REFERENCES {
            Ok(())
        } else if others == MAX_FIELDS {
            bad_request(INVALID_FORM, TOO_MANY)
        } else if repeats {
            bad_request(INVALID_FORM, REPEATED)
        } else {
            others += 1;
            Ok(())
        };
        let taken = taken.and_then(|()| entry(&field)).and_then(|entry| {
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
        (_, Err(Parse::TooManyFields)) => TOO_MANY,
        (_, Err(Parse::Duplicate(_))) => REPEATED,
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
    let end = text.iter().rposition(|b| !space(b)).map_or(start, |at| at + 1);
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
