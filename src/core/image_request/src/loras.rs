//! The adapters a request selects: OpenAI `loras` by name, sdapi `lora` by
//! listing path. Each returns true for the server defaults.

use crate::fields::{Fields, Item};
use crate::sdapi::{real, text};
use crate::{Failure, GufoImageLora, Loras, Outcome, bad_request, bad_request_with};
use gufo_json::Value;
use gufo_json::access::{non_null, number};

const MAX_SCALE: f64 = 10.0;

/// `ParseLoras` in image_api.cpp.
pub fn openai(
    fields: Fields<'_>,
    loras: &Loras<'_>,
    out: &mut Vec<GufoImageLora>,
) -> Outcome<bool> {
    let Some(item) = fields.find("loras") else {
        return Ok(true);
    };
    let Item::Json(Value::Array(entries)) = item else {
        return bad_request("loras must be an array");
    };
    out.try_reserve_exact(entries.len())
        .map_err(|_| Failure::NoMemory)?;
    for entry in entries {
        let Value::Object(object) = entry else {
            return bad_request("loras entries must be objects");
        };
        let other = object
            .members()
            .iter()
            .find(|(key, _)| key != "name" && key != "scale");
        if let Some((key, _)) = other {
            return bad_request_with("unsupported LoRA parameter: ", key.as_bytes());
        }
        let Some(Value::String(name)) = object.get("name") else {
            return bad_request("LoRA name must be a string");
        };
        let Some(index) = loras
            .names
            .iter()
            .position(|known| *known == name.as_bytes())
        else {
            return bad_request_with("unknown LoRA adapter: ", name.as_bytes());
        };
        let scale = match object.get("scale").map(number) {
            None => 1.0,
            Some(None) => return bad_request("LoRA scale must be a number"),
            // Converting an out-of-range double to float is undefined.
            Some(Some(scale)) if !scale.is_finite() || scale.abs() > MAX_SCALE => {
                return bad_request("LoRA scale must be finite and at most 10 in magnitude");
            }
            Some(Some(scale)) => scale,
        };
        out.push(GufoImageLora { index, scale });
    }
    Ok(false)
}

/// `Loras` in sdapi.cpp, as in stable-diffusion.cpp: an array (even empty)
/// replaces the defaults, non-object entries are skipped and repeated paths
/// sum their multipliers. High-noise entries are checked, then skipped.
pub fn sdapi(body: &Value, loras: &Loras<'_>, out: &mut Vec<GufoImageLora>) -> Outcome<bool> {
    let Some(Value::Array(entries)) = body.get("lora") else {
        return Ok(true);
    };
    // One sum per adapter; adapter names are unique.
    out.try_reserve_exact(loras.names.len())
        .map_err(|_| Failure::NoMemory)?;
    for entry in entries
        .iter()
        .filter(|entry| matches!(entry, Value::Object(_)))
    {
        let path = text(entry, "path")?;
        if path.is_empty() {
            return bad_request("lora.path required");
        }
        let Some(index) = loras
            .paths
            .iter()
            .position(|known| *known == path.as_bytes())
        else {
            return bad_request_with("invalid lora path: ", path.as_bytes());
        };
        let multiplier = real(entry, "multiplier")?.unwrap_or(1.0);
        match non_null(entry, "is_high_noise") {
            None | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => continue,
            Some(_) => return bad_request("lora.is_high_noise must be a boolean"),
        }
        match out.iter_mut().find(|lora| lora.index == index) {
            Some(lora) => lora.scale += multiplier,
            None => out.push(GufoImageLora {
                index,
                scale: multiplier,
            }),
        }
    }
    if out
        .iter()
        .any(|lora| !lora.scale.is_finite() || lora.scale.abs() > MAX_SCALE)
    {
        return bad_request("lora multiplier must be finite and at most 10 in magnitude");
    }
    Ok(false)
}
