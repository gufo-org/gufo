//! Reads the server's responses: the model list, a chat completion and an
//! API error.

use crate::client::HttpResult;
use crate::dataset::parse_error;
use crate::json::{object, set};
use gufo_json::{Limits, Number, Value, access, parse_value};

/// The served model and the identity it reports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub owned_by: String,
    pub artifact_id: String,
    pub revision: String,
}

/// The parts of a completion the report keeps.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCompletion {
    pub content: String,
    pub reasoning_content: String,
    pub finish_reason: String,
    pub usage: Value,
    pub timings: Value,
    pub metrics: Value,
}

fn parse(body: &[u8]) -> Result<Value, String> {
    parse_value(body, Limits::NONE).map_err(parse_error)
}

/// The single model of `GET /models`.
pub fn parse_single_model(response: &HttpResult) -> Result<ModelInfo, String> {
    if !response.transport_ok {
        return Err(format!("model discovery transport failed ({})", response.transport_code));
    }
    if !(200..300).contains(&response.status_code) {
        return Err(format!("model discovery returned HTTP {}", response.status_code));
    }
    let malformed = |reason: &str| format!("malformed model discovery response: {reason}");
    let root = parse(&response.body).map_err(|error| malformed(&error))?;
    let Some(data) = root.get("data").and_then(Value::as_array) else {
        return Err(malformed("response has no data array"));
    };
    if data.len() != 1 {
        return Err(format!(
            "expected exactly one model from GET /v1/models, found {}; start a single-model server",
            data.len()
        ));
    }
    let model = &data[0];
    let id = match model.get("id").and_then(Value::as_str) {
        Some(id) if !id.is_empty() => id,
        _ => return Err(malformed("sole model has no string id")),
    };
    let mut info = ModelInfo {
        id: id.to_owned(),
        owned_by: access::member_str(model, "owned_by").to_owned(),
        revision: access::member_str(model, "revision").to_owned(),
        artifact_id: String::new(),
    };
    if info.revision.is_empty() {
        info.revision = access::member_str(model, "model_revision").to_owned();
    }
    if let Some(gufo) = model.get("gufo").filter(|gufo| matches!(gufo, Value::Object(_))) {
        info.artifact_id = access::member_str(gufo, "artifact_id").to_owned();
        if info.revision.is_empty() {
            info.revision = access::member_str(gufo, "repository_revision").to_owned();
        }
    }
    Ok(info)
}

/// The numbers and booleans of `source`, in nested objects up to 8 levels
/// deep, as doubles. Objects are visited breadth first, and a nested object's
/// key is added when its members are visited, so after its parent's leaves.
pub fn copy_numeric_telemetry(source: Option<&Value>) -> Value {
    let mut result = object();
    let Some(source @ Value::Object(_)) = source else {
        return result;
    };
    let mut pending: Vec<(&Value, Vec<&str>)> = vec![(source, Vec::new())];
    let mut index = 0;
    while index < pending.len() {
        let (current, path) = pending[index].clone();
        index += 1;
        let Value::Object(members) = current else { continue };
        for (key, value) in members.members() {
            let mut destination = &mut result;
            for component in &path {
                destination = set(destination, component, None);
            }
            match value {
                Value::Number(number) => {
                    let copy = Number::new(number.value()).map_or(Value::Null, Value::Number);
                    set(destination, key, Some(copy));
                }
                Value::Bool(flag) => {
                    set(destination, key, Some(Value::Bool(*flag)));
                }
                Value::Object(_) if path.len() < 8 => {
                    let mut nested = path.clone();
                    nested.push(key);
                    pending.push((value, nested));
                }
                _ => {}
            }
        }
    }
    result
}

/// The single choice of a chat completion.
pub fn parse_completion(response: &HttpResult) -> Result<ParsedCompletion, String> {
    let root = parse(&response.body)?;
    let choice = match root.get("choices").and_then(Value::as_array) {
        Some([choice]) => choice,
        _ => return Err("response must contain exactly one choice".to_owned()),
    };
    let message = choice.get("message").filter(|message| matches!(message, Value::Object(_)));
    let finish_reason = choice.get("finish_reason").and_then(Value::as_str);
    let (Some(message), Some(finish_reason)) = (message, finish_reason) else {
        return Err("choice has no message or finish_reason".to_owned());
    };
    let Some(content) = message.get("content").and_then(Value::as_str) else {
        return Err("assistant message content is not a string".to_owned());
    };
    let reasoning_content = match message.get("reasoning_content") {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => return Err("reasoning_content is not a string".to_owned()),
    };
    Ok(ParsedCompletion {
        content: content.to_owned(),
        reasoning_content,
        finish_reason: finish_reason.to_owned(),
        usage: copy_numeric_telemetry(root.get("usage")),
        timings: copy_numeric_telemetry(root.get("timings")),
        metrics: copy_numeric_telemetry(root.get("metrics")),
    })
}

/// `error.code` of an error body, or "".
pub fn api_error_code(response: &HttpResult) -> String {
    parse(&response.body)
        .ok()
        .and_then(|root| {
            root.get("error").filter(|error| matches!(error, Value::Object(_))).cloned()
        })
        .map(|error| access::member_str(&error, "code").to_owned())
        .unwrap_or_default()
}

/// Whether an error response says the prompt did not fit the context.
pub fn is_context_rejection(response: &HttpResult, error_code: &str) -> bool {
    let mut combined = response.body.clone();
    combined.push(b' ');
    combined.extend_from_slice(error_code.as_bytes());
    combined.make_ascii_lowercase();
    let has = |needle: &[u8]| combined.windows(needle.len()).any(|window| window == needle);
    has(b"context") && (has(b"length") || has(b"window") || has(b"token"))
}

#[cfg(test)]
#[path = "response_tests.rs"]
mod tests;
