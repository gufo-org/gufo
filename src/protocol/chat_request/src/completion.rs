//! The bodies of `/v1/completions` and of llama-server's `/completion` and
//! `/tokenize`, and the options that these endpoints refuse.

use crate::chat::parse_body;
use crate::error::{Failure, Outcome, bad_request, compatibility, until_nul};
use crate::fields::{copy, take_text};
use crate::sampling::{GufoChatSampling, Members};
use crate::{lora, stops};
use gufo_json::Value;

/// What a body needs from the server.
pub trait Server {
    fn serves_model(&mut self, name: &str) -> Outcome<bool>;
    /// Checks the options together with the server's defaults.
    fn check_sampling(&mut self, options: &GufoChatSampling) -> Outcome<()>;
    fn lora_count(&self) -> usize;
}

/// A checked `/completion` body.
#[derive(Debug, Clone)]
pub struct Completion {
    /// The name the client asked for, unless empty.
    pub model: Option<String>,
    pub prompt: String,
    /// `None`: the server's default.
    pub max_tokens: Option<u32>,
    pub sampling: GufoChatSampling,
    pub stops: Vec<String>,
    pub cache_prompt: bool,
    pub cache_persist: bool,
    pub cache_capture: bool,
    pub lora: Vec<(u32, f32)>,
    pub streaming: Streaming,
}

/// The members that only `/v1/completions` has.
#[derive(Debug, Clone, Default)]
pub struct Streaming {
    pub stream: bool,
    pub include_usage: bool,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub logprobs: Option<u32>,
}

/// Whose completion a body asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Api {
    /// llama-server's `/completion`.
    LlamaServer,
    /// `/v1/completions`.
    OpenAi,
}

impl Api {
    /// The members only `/v1/completions` reads.
    fn reads(self, field: &str) -> bool {
        self == Self::OpenAi && matches!(field, "stream_options" | "ignore_eos" | "logprobs")
    }

    fn token_field(self) -> &'static str {
        match self {
            Self::LlamaServer => "n_predict",
            Self::OpenAi => "max_tokens",
        }
    }
}

/// Members whose effect `/completion` does not have.
const UNSUPPORTED: [&str; 22] = [
    "stream_options",
    "ignore_eos",
    "stop_sequences",
    "logprobs",
    "top_logprobs",
    "suffix",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "output_config",
    "text",
    "reasoning",
    "reasoning_effort",
    "thinking",
    "chat_template_kwargs",
    "previous_response_id",
    "conversation",
    "include",
    "truncation",
    "modalities",
    "audio",
];

/// Refuses a client's request rather than answer another one. Returns the
/// token limit and the sampling options.
fn check(
    body: &Value,
    api: Api,
    server: &mut impl Server,
) -> Outcome<(Option<u32>, GufoChatSampling)> {
    if body.as_object().is_none() {
        return Err(compatibility("request body must be an object"));
    }
    if let Some(model) = body.get("model") {
        let Some(name) = model.as_str() else {
            return Err(compatibility("'model' must be a string"));
        };
        // An empty name selects the primary model, as a missing one does.
        if !name.is_empty() && !server.serves_model(name)? {
            let message = "requested model is not loaded";
            return Err(bad_request("model_not_found", message).with_status(404));
        }
    }
    for field in ["stream", "echo", "store", "background"] {
        if field == "stream" && api == Api::OpenAi {
            if !matches!(body.get(field), None | Some(Value::Null | Value::Bool(_))) {
                return Err(compatibility("'stream' must be a boolean"));
            }
            continue;
        }
        // An explicit null leaves the flag unset, as on Chat Completions.
        if !matches!(body.get(field), None | Some(Value::Null | Value::Bool(false))) {
            return Err(compatibility(format!("'{field}' must be false")));
        }
    }
    for field in ["n", "best_of"] {
        if body.get(field).is_some_and(|value| gufo_json::access::number(value) != Some(1.0)) {
            return Err(compatibility(format!("only '{field}=1' is supported")));
        }
    }
    if let Some(field) =
        UNSUPPORTED.iter().find(|field| !api.reads(field) && body.get(field).is_some())
    {
        let message = format!("request field '{field}' is not supported on this endpoint");
        return Err(compatibility(message));
    }
    let token_field = api.token_field();
    for field in ["max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict"] {
        if field != token_field && body.get(field).is_some() {
            return Err(compatibility(format!("use '{token_field}' on this endpoint")));
        }
    }
    let max_tokens = match body.get(token_field) {
        None => None,
        Some(value) => match gufo_json::access::number(value) {
            Some(number)
                if number.floor() == number && (1.0..=f64::from(u32::MAX)).contains(&number) =>
            {
                Some(number as u32)
            }
            _ => {
                let maximum = u32::MAX;
                let message = format!("'{token_field}' must be an integer between 1 and {maximum}");
                return Err(compatibility(message));
            }
        },
    };
    let sampling = Members::of(body).sampling().map_err(until_nul)?;
    server.check_sampling(&sampling).map_err(until_nul)?;
    Ok((max_tokens, sampling))
}

fn flag(body: &Value, field: &str, default: bool) -> Outcome<bool> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(compatibility(format!("'{field}' must be a boolean"))),
    }
}

impl Streaming {
    fn read(body: &Value) -> Outcome<Self> {
        let logprobs = Members::of(body)
            .completion_logprobs()
            // This endpoint has one code for all of its own members.
            .map_err(|failure| match failure {
                Failure::Rejected(rejection) => compatibility(rejection.message),
                other => other,
            })?;
        let stream = body.get("stream") == Some(&Value::Bool(true));
        let mut include_usage = false;
        if let Some(options) = body.get("stream_options") {
            let Some(options) = options.as_object().filter(|_| stream) else {
                let message = "'stream_options' requires streaming and must be an object";
                return Err(compatibility(message));
            };
            for (key, value) in options {
                match value {
                    Value::Bool(value) if key == "include_usage" => include_usage = *value,
                    _ => {
                        let message = "only boolean 'stream_options.include_usage' is supported";
                        return Err(compatibility(message));
                    }
                }
            }
        }
        let ignore_eos = match body.get("ignore_eos") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err(compatibility("'ignore_eos' must be a boolean")),
        };
        let return_progress = flag(body, "return_progress", false)?;
        Ok(Self { stream, include_usage, return_progress, ignore_eos, logprobs })
    }
}

fn take_stops(body: &mut Value) -> Outcome<Vec<String>> {
    stops::take(stops::Format::OpenAi, body.get_mut("stop"))
        .map_err(|failure| failure.with(400, "invalid_request"))
}

impl Completion {
    /// The two APIs look at the members in an order of their own, which
    /// decides the error of a body with several.
    pub fn decode(body: &[u8], api: Api, server: &mut impl Server) -> Outcome<Self> {
        let mut body = parse_body(body)?;
        let (max_tokens, sampling) = check(&body, api, server)?;
        let model = match body.get("model").and_then(Value::as_str) {
            Some(name) if !name.is_empty() => Some(copy(name)?),
            _ => None,
        };
        let streaming = match api {
            Api::LlamaServer => Streaming::default(),
            Api::OpenAi => {
                let streaming = Streaming::read(&body)?;
                for field in ["cache_prompt", "cache_persist", "cache_capture"] {
                    flag(&body, field, true)?;
                }
                streaming
            }
        };
        let mut stops = None;
        if api == Api::OpenAi {
            stops = Some(take_stops(&mut body)?);
        }
        let prompt = match (body.get_mut("prompt"), api) {
            (Some(prompt @ Value::String(_)), Api::OpenAi) => match take_text(prompt) {
                prompt if prompt.is_empty() => {
                    return Err(bad_request("missing_prompt", "'prompt' is required"));
                }
                prompt => prompt,
            },
            (_, Api::OpenAi) => return Err(compatibility("'prompt' must be a single string")),
            (prompt, Api::LlamaServer) => match prompt.map(take_text) {
                Some(prompt) if !prompt.is_empty() => prompt,
                _ => return Err(compatibility("'prompt' must be a nonempty string")),
            },
        };
        let stops = stops.map_or_else(|| take_stops(&mut body), Ok)?;
        Ok(Self {
            model,
            prompt,
            max_tokens,
            sampling,
            stops,
            cache_prompt: flag(&body, "cache_prompt", true)?,
            cache_persist: flag(&body, "cache_persist", true)?,
            cache_capture: flag(&body, "cache_capture", true)?,
            lora: match body.get("lora") {
                None | Some(Value::Null) => Vec::new(),
                Some(entries) => lora::read(entries, server.lora_count())?,
            },
            streaming,
        })
    }
}

/// The text of a `/tokenize` body. It is tokenized raw: spellings of control
/// tokens are parsed and nothing is prepended, as `/completion` tokenizes a
/// prompt. Options that would change that are refused rather than ignored.
pub fn tokenize(body: &[u8]) -> Outcome<String> {
    let body = parse_body(body)?;
    let Some(content) = body.get("content").and_then(Value::as_str) else {
        return Err(compatibility("'content' must be a string"));
    };
    for (field, supported) in
        [("add_special", false), ("parse_special", true), ("with_pieces", false)]
    {
        match body.get(field) {
            None | Some(Value::Null) => {}
            Some(Value::Bool(value)) if *value == supported => {}
            Some(Value::Bool(_)) => {
                let message = format!("'{field}' is supported only as {supported}");
                return Err(compatibility(message));
            }
            Some(_) => return Err(compatibility(format!("'{field}' must be a boolean"))),
        }
    }
    copy(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Plain;

    impl Server for Plain {
        fn serves_model(&mut self, _: &str) -> Outcome<bool> {
            Ok(true)
        }
        fn check_sampling(&mut self, _: &GufoChatSampling) -> Outcome<()> {
            Ok(())
        }
        fn lora_count(&self) -> usize {
            0
        }
    }

    #[test]
    fn n_predict_is_a_positive_integer() {
        let limit = |count: &str| {
            let body = format!(r#"{{"prompt":"hi","n_predict":{count}}}"#);
            Completion::decode(body.as_bytes(), Api::LlamaServer, &mut Plain)
                .map(|request| request.max_tokens)
        };
        for (count, tokens) in [("1", 1), ("2.0", 2), ("4294967295", u32::MAX)] {
            assert_eq!(limit(count).ok(), Some(Some(tokens)), "{count}");
        }
        for count in ["0", "-1", "1.5", "4294967295.5", "4294967296", "null", r#""1""#] {
            assert!(limit(count).is_err(), "{count}");
        }
    }
}
