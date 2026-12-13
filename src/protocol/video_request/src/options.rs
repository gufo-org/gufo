//! The `gufo` member's video options, checked as `CreateVideo` checked them.

use crate::form::Item;
use crate::{GufoVideoAccepted as Accepted, GufoVideoText, Outcome, bad_request};
use gufo_json::Value;
use gufo_json::access::number;

/// 2^53 - 1, the largest integer every JSON reader keeps exactly.
const MAXIMUM_EXACT_INTEGER: f64 = 9007199254740991.0;

/// `JsonUnsigned`: a finite, integral number from 0 to 2^53 - 1.
pub fn json_unsigned(value: &Value) -> Option<u64> {
    let number = number(value)?;
    let exact = number.is_finite() && (0.0..=MAXIMUM_EXACT_INTEGER).contains(&number);
    (exact && number.floor() == number).then_some(number as u64)
}

/// `JsonFrame`: `json_unsigned` up to `INT_MAX`.
pub fn json_frame(value: &Value) -> Option<i32> {
    json_unsigned(value).and_then(|number| i32::try_from(number).ok())
}

/// `value`, or a 400 with `code` and `message`.
fn or<T>(value: Option<T>, code: &'static str, message: &'static str) -> Outcome<T> {
    value.map_or_else(|| bad_request(code, message), Ok)
}

/// A string member's bytes.
fn text(value: &Value) -> Option<GufoVideoText> {
    value.as_str().map(|t| GufoVideoText::new(t.as_bytes()))
}

fn known((key, _): &(String, Value)) -> bool {
    matches!(
        key.as_str(),
        "preset" | "seed" | "frames" | "output_format" | "selected_frame" | "steps"
    )
}

/// Reads `gufo` into `out`, which holds the defaults, then checks that an
/// explicit preset matches the model's.
pub fn read(gufo: Option<Item<'_>>, out: &mut Accepted, model: Option<&[u8]>) -> Outcome<()> {
    let message = "'gufo' must contain only supported video options";
    let gufo = match gufo {
        None => return Ok(()),
        Some(Item::Json(Value::Object(gufo))) if gufo.members().iter().all(known) => gufo,
        Some(_) => return bad_request("invalid_strix_options", message),
    };
    let preset = gufo.get("preset");
    if let Some(preset) = preset {
        let message = "'gufo.preset' must be a string";
        out.preset = or(text(preset), "invalid_preset", message)?;
    }
    if let Some(format) = gufo.get("output_format") {
        let message = "'gufo.output_format' must be a string";
        out.output_format = or(text(format), "invalid_output_format", message)?;
    }
    if let Some(seed) = gufo.get("seed") {
        let message = "'gufo.seed' must be a non-negative exact integer";
        out.seed = or(json_unsigned(seed), "invalid_seed", message)?;
    }
    if let Some(frames) = gufo.get("frames") {
        let message = "'gufo.frames' must be a positive legal frame count";
        out.frames = or(json_frame(frames), "invalid_frames", message)?;
    }
    if let Some(selected) = gufo.get("selected_frame") {
        let message = "'gufo.selected_frame' must be a non-negative integer";
        out.selected_frame = or(json_frame(selected), "invalid_selected_frame", message)?;
    }
    if let Some(steps) = gufo.get("steps") {
        let message = "'gufo.steps' must be an integer between 2 and 100";
        let value = or(json_frame(steps), "invalid_steps", message)?;
        if !(2..=100).contains(&value) {
            return bad_request("invalid_steps", message);
        }
        out.steps = value;
    }
    let chosen = preset.and_then(Value::as_str).map(str::as_bytes);
    if model.is_some_and(|model| chosen.is_some_and(|chosen| chosen != model)) {
        let message = "model alias and 'gufo.preset' must select the same preset";
        return bad_request("preset_model_mismatch", message);
    }
    Ok(())
}
