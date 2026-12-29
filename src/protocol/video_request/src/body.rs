//! The request's members in the order `CreateVideo` checked them, up to the
//! provider's preset lookup.

use crate::form::{Fields, Item};
use crate::{
    Accepted, Attachment, Failure, Host, MAX_REFERENCES, Outcome, bad_request, options, reject,
};
use gufo_json::{Numbers, Value, dump};

impl<'a> Item<'a> {
    /// The string a C++ `json::Value` held: form text, "" for an upload.
    pub fn text(self) -> Option<&'a [u8]> {
        match self {
            Self::Json(Value::String(text)) => Some(text.as_bytes()),
            Self::Json(_) => None,
            Self::Text(bytes) => Some(bytes),
            Self::Upload(_) => Some(b""),
        }
    }
}

/// `bytes` in a buffer reserved before it is copied.
pub fn copy(bytes: &[u8]) -> Outcome<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| Failure::NoMemory)?;
    out.extend_from_slice(bytes);
    Ok(out)
}

fn attachment(item: Item<'_>) -> Attachment<'_> {
    match (item, item.text()) {
        (Item::Upload(bytes), _) => Attachment::Upload(bytes),
        (_, Some(text)) if text.starts_with(b"data:") => Attachment::DataUrl(text),
        _ => Attachment::Invalid,
    }
}

fn keyframe(item: Option<Item<'_>>) -> Attachment<'_> {
    item.map_or(Attachment::None, attachment)
}

/// The members of a JSON array, or the repeated parts of a form.
fn references<'a>(fields: Fields<'a>) -> Outcome<Vec<Attachment<'a>>> {
    let mut found = Vec::new();
    let mut take = |item: Item<'a>| {
        if found.len() == MAX_REFERENCES {
            return bad_request("invalid_references", "'references' can have at most 12 files");
        }
        found.try_reserve(1).map_err(|_| Failure::NoMemory)?;
        found.push(attachment(item));
        Ok(())
    };
    match fields {
        Fields::Json(object) => match object.get("references") {
            None => {}
            Some(Value::Array(values)) => values.iter().map(Item::Json).try_for_each(&mut take)?,
            Some(_) => {
                let message = "'references' must be an array of base64 data URLs";
                return bad_request("invalid_references", message);
            }
        },
        Fields::Form(_) => fields.all("references").try_for_each(&mut take)?,
    }
    Ok(found)
}

const MODEL_PRESETS: [(&[u8], &[u8]); 8] = [
    (b"minimax-h3-exact", b"exact"),
    (b"minimax-h3-fast", b"fast"),
    (b"minimax-h3-aggressive", b"aggressive"),
    (b"minimax-h3-dev", b"dev"),
    (b"minimax-h3-fullres", b"exact-1344x768"),
    (b"minimax-h3-turbo", b"turbo"),
    (b"minimax-h3-turbo-544", b"turbo-960x544"),
    (b"minimax-h3-turbo-fullres", b"turbo-1344x768"),
];

pub fn decode(fields: Fields<'_>, host: &mut impl Host) -> Outcome<()> {
    // Unknown members are ignored; known conditioning fields are refused.
    if fields.find("input_reference").is_some() {
        let message =
            "use 'first_frame', 'last_frame' or 'references' instead of 'input_reference'";
        return bad_request("unsupported_input_reference", message);
    }
    let text = |name| fields.find(name).map(Item::text);
    let (Some(Some(model)), Some(Some(prompt)), size @ (Some(Some(_)) | None)) =
        (text("model"), text("prompt"), text("size"))
    else {
        let message = "'model', 'prompt', and optional 'size' must be strings";
        return bad_request("invalid_parameter_type", message);
    };
    let root: &[u8] = b"minimax-h3";
    let model = if host.is_alias(model)? { root } else { model };
    let size = size.flatten().unwrap_or(b"512x512");
    let dumped;
    let seconds = match fields.find("seconds") {
        Some(Item::Json(value @ Value::Number(_))) => {
            dumped = dump(value, Numbers::Canonical).map_err(|_| Failure::NoMemory)?;
            dumped.as_bytes()
        }
        item => item.and_then(Item::text).unwrap_or(b""),
    };
    // The sound of a reference can give the length instead.
    let omitted = matches!(fields.find("seconds"), None | Some(Item::Json(Value::Null)));
    if model.is_empty()
        || prompt.is_empty()
        || (seconds.is_empty() && (!omitted || references(fields)?.is_empty()))
    {
        let message = "'model', 'prompt', and 'seconds' are required";
        return bad_request("missing_required_parameter", message);
    }
    let duration_frames = if omitted {
        None
    } else {
        let frames = host.duration_frames(seconds)?;
        Some(frames.or_else(|message| reject(400, "invalid_seconds", message))?)
    };
    let model_preset = MODEL_PRESETS.iter().find(|p| p.0 == model).map(|p| p.1);
    if model_preset.is_none() && model != root {
        return bad_request("invalid_model", "unsupported video model");
    }
    let preset: &[u8] = match size {
        b"1344x768" => b"exact-1344x768",
        b"960x544" => b"turbo-960x544",
        _ => b"exact",
    };
    let mut accepted = Accepted {
        model,
        prompt,
        size,
        seconds,
        preset: model_preset.unwrap_or(preset),
        output_format: b"mp4",
        first_frame: keyframe(fields.find("first_frame")),
        last_frame: keyframe(fields.find("last_frame")),
        references: references(fields)?,
        seed: 42,
        duration_frames,
        frames: None,
        selected_frame: None,
        steps: None,
        aspect_ratio: b"",
    };
    options::read(fields.find("gufo"), &mut accepted, model_preset)?;
    let has_keyframe =
        (accepted.first_frame, accepted.last_frame) != (Attachment::None, Attachment::None);
    if has_keyframe && !accepted.references.is_empty() {
        let message = "'references' can't be combined with 'first_frame' or 'last_frame'";
        return bad_request("invalid_references", message);
    }
    if has_keyframe && !accepted.aspect_ratio.is_empty() {
        let message = "the keyframes set the aspect ratio; leave 'gufo.aspect_ratio' out";
        return bad_request("invalid_aspect_ratio", message);
    }
    host.accept(&accepted)
}
