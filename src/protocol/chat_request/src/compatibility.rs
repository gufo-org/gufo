//! The options that the text subset of an API does not support. A body with one
//! is refused, so that a client never gets an answer to a different request.
//! Chat Completions reads its body in an order of its own (`chat`).

use crate::error::{Outcome, bad_request, compatibility, until_nul};
use crate::sampling::{GufoChatSampling, Members};
use gufo_json::Value;

/// Whose body it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    /// llama-server's `/completion`.
    LlamaServer,
    /// `/v1/completions`.
    Completions,
    /// `/v1/responses`.
    Responses,
    /// `/v1/messages`.
    Messages,
}

/// Members that change the answer in a way not every endpoint supports.
const OPTIONS: [&str; 23] = [
    "stream_options",
    "ignore_eos",
    "stop",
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

impl Endpoint {
    /// Which of `OPTIONS` the endpoint reads.
    fn reads(self, option: &str) -> bool {
        match self {
            Self::LlamaServer => option == "stop",
            Self::Completions => {
                matches!(option, "stop" | "stream_options" | "ignore_eos" | "logprobs")
            }
            Self::Responses => matches!(
                option,
                "text"
                    | "reasoning"
                    | "tools"
                    | "tool_choice"
                    | "parallel_tool_calls"
                    | "include"
                    | "top_logprobs"
            ),
            Self::Messages => matches!(
                option,
                "stop_sequences" | "thinking" | "output_config" | "tools" | "tool_choice"
            ),
        }
    }

    fn token_field(self) -> &'static str {
        match self {
            Self::LlamaServer => "n_predict",
            Self::Completions | Self::Messages => "max_tokens",
            Self::Responses => "max_output_tokens",
        }
    }
}

/// Refuses a client's request rather than answer another one. The order of
/// the checks decides the error of a body with several. Returns the token
/// limit and the sampling options.
pub fn check(
    body: &Value,
    endpoint: Endpoint,
    serves_model: impl FnOnce(&str) -> Outcome<bool>,
) -> Outcome<(Option<u32>, GufoChatSampling)> {
    if body.as_object().is_none() {
        return Err(compatibility("request body must be an object"));
    }
    if let Some(model) = body.get("model") {
        let Some(name) = model.as_str() else {
            return Err(compatibility("'model' must be a string"));
        };
        // An empty name selects the primary model, as a missing one does.
        if !name.is_empty() && !serves_model(name)? {
            let message = "requested model is not loaded";
            return Err(bad_request("model_not_found", message).with_status(404));
        }
    }
    for field in ["stream", "echo", "store", "background"] {
        if field == "stream" && endpoint != Endpoint::LlamaServer {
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
        OPTIONS.iter().find(|option| !endpoint.reads(option) && body.get(option).is_some())
    {
        let message = format!("request field '{field}' is not supported on this endpoint");
        return Err(compatibility(message));
    }
    let token_field = endpoint.token_field();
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
    Ok((max_tokens, sampling))
}
