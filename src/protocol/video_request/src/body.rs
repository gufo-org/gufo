//! The request's members in the order `CreateVideo` checked them, up to the
//! provider's preset lookup.

use crate::form::{Fields, Item};
use crate::{
    Failure, GufoVideoAccepted, GufoVideoText, Host, Outcome, bad_request, options, reject,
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

/// A keyframe's `GufoVideoKeyframe` and bytes; C++ loads it.
fn keyframe(item: Option<Item<'_>>) -> (u8, GufoVideoText) {
    match (item, item.and_then(Item::text)) {
        (None, _) => (0, GufoVideoText::new(b"")),
        (Some(Item::Upload(bytes)), _) => (1, GufoVideoText::new(bytes)),
        (_, Some(text)) if text.starts_with(b"data:") => (2, GufoVideoText::new(text)),
        _ => (3, GufoVideoText::new(b"")),
    }
}

const MODEL_PRESETS: [(&[u8], &[u8]); 8] = [
    (b"minimax-h3-exact", b"exact"),
    (b"minimax-h3-fast", b"fast"),
    (b"minimax-h3-aggressive", b"aggressive"),
    (b"minimax-h3-dev", b"dev"),
    (b"minimax-h3-fullres", b"exact-1344x768"),
    (b"minimax-h3-turbo", b"turbo-512"),
    (b"minimax-h3-turbo-544", b"turbo-960x544"),
    (b"minimax-h3-turbo-fullres", b"turbo-1344x768"),
];

pub fn decode(fields: Fields<'_>, host: &mut impl Host) -> Outcome<()> {
    // Unknown members are ignored; known conditioning fields are refused.
    if fields.find("input_reference").is_some() || fields.find("references").is_some() {
        let message = "ordered-reference conditioning is not supported";
        return bad_request("unsupported_input_reference", message);
    }
    let text = |name| fields.find(name).map(Item::text);
    let (Some(Some(model)), Some(Some(prompt)), size @ (Some(Some(_)) | None)) =
        (text("model"), text("prompt"), text("size"))
    else {
        let message = "'model', 'prompt', and optional 'size' must be strings";
        return bad_request("invalid_parameter_type", message);
    };
    let (root, normalized): (&[u8], _) = (b"minimax-h3", host.normalize_model(model)?);
    let model = if normalized { root } else { model };
    let size = size.flatten().unwrap_or(b"512x512");
    let dumped;
    let seconds = match fields.find("seconds") {
        Some(Item::Json(value @ Value::Number(_))) => {
            dumped = dump(value, Numbers::Canonical).map_err(|_| Failure::NoMemory)?;
            dumped.as_bytes()
        }
        item => item.and_then(Item::text).unwrap_or(b""),
    };
    if model.is_empty() || prompt.is_empty() || seconds.is_empty() {
        let message = "'model', 'prompt', and 'seconds' are required";
        return bad_request("missing_required_parameter", message);
    }
    let duration_frames = host
        .duration_frames(seconds)?
        .or_else(|message| reject(400, "invalid_seconds", message))?;
    let model_preset = MODEL_PRESETS.iter().find(|p| p.0 == model).map(|p| p.1);
    if model_preset.is_none() && model != root {
        return bad_request("invalid_model", "unsupported video model");
    }
    let preset: &[u8] = match size {
        b"1344x768" => b"exact-1344x768",
        b"960x544" => b"turbo-960x544",
        _ => b"exact",
    };
    let first = keyframe(fields.find("first_frame"));
    let last = keyframe(fields.find("last_frame"));
    let mut accepted = GufoVideoAccepted {
        model: GufoVideoText::new(model),
        prompt: GufoVideoText::new(prompt),
        size: GufoVideoText::new(size),
        seconds: GufoVideoText::new(seconds),
        preset: GufoVideoText::new(model_preset.unwrap_or(preset)),
        output_format: GufoVideoText::new(b"mp4"),
        first_frame: first.1,
        last_frame: last.1,
        seed: 42,
        duration_frames,
        frames: -1,
        selected_frame: -1,
        steps: -1,
        first_frame_source: first.0,
        last_frame_source: last.0,
    };
    options::read(fields.find("gufo"), &mut accepted, model_preset)?;
    // The bytes `accepted` points to live until the end of this function.
    host.accept(&accepted)
}
