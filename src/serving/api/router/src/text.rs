//! The text routes whose reply is one JSON document: llama-server's
//! completion, tokenizer, template and adapter routes, and the token counts of
//! the chat APIs.

use crate::app::Call;
use crate::ffi::{
    GUFO_API_CHAT_COUNT, GUFO_API_CHAT_COUNT_MESSAGES, GUFO_API_CHAT_COUNT_RESPONSES,
    GUFO_API_CHAT_RENDER, GufoApiCompleted,
};
use crate::host::{Host, Raised, bytes};
use crate::json;
use crate::memory::{copy, no_memory};
use crate::reply::Answer;
use crate::text_model::{Caller, Refusal, Stop, TextModel};
use gufo_chat_request::completion::{self, Api, Completion, Server};
use gufo_chat_request::{Failure, GufoChatSampling, Outcome, Rejection, lora};
use gufo_model_record::ModelRecord;

const CLIENT: &str = "invalid_request_error";
const INTERNAL: &str = "internal_error";

pub fn missing() -> Answer {
    let message = b"endpoint not implemented on this text model";
    Answer::error(501, message, "server_error", "not_implemented")
}

/// What a request that the C++ side threw out as `std::exception` gets.
fn internal() -> Raised {
    Raised(b"chat request decoding failed".to_vec())
}

/// Runs a POST route unless the device is lost.
fn posted(
    host: &Host,
    route: impl FnOnce(TextModel<'_>) -> Result<Answer, Raised>,
) -> Result<Answer, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    host.text().map_or_else(|| Ok(missing()), route)
}

/// The routes of models that the server does not have.
pub fn unavailable(host: &Host, _: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |_| Ok(missing()))
}

/// As `unavailable`, for a GET, which a lost device does not change.
pub fn unavailable_list(_: &Host, _: &Call<'_>) -> Result<Answer, Raised> {
    Ok(missing())
}

fn rejected(failure: Failure) -> Result<Answer, Raised> {
    match failure {
        Failure::Rejected(Rejection { status, code, message }) => {
            let status = u16::try_from(status).unwrap_or(400);
            Answer::error_from(status, message.as_bytes(), CLIENT, code)
        }
        Failure::NoMemory => Err(no_memory()),
        Failure::Invalid(_) | Failure::HostRejected | Failure::Stopped | Failure::Internal => {
            Err(internal())
        }
    }
}

/// The routes that render a chat replace bytes that are not UTF-8.
pub fn lossy(bytes: &[u8]) -> Result<String, Raised> {
    gufo_ffi::try_lossy(bytes).map_err(|_| no_memory())
}

/// The scheduler's refusal, as every text route words it.
pub fn refused(refusal: &Refusal) -> Result<Answer, Raised> {
    let Refusal { status, code, message, required_bytes, remaining_bytes, .. } = refusal;
    let sizes = [("required_bytes", *required_bytes), ("remaining_bytes", *remaining_bytes)];
    let message = lossy(message)?;
    let add_sizes = |object: &mut json::Json| {
        for (key, value) in sizes {
            if let Some(value) = value {
                object.key(key).number(value as f64);
            }
        }
    };
    let body = json::object(|o| {
        o.key("error").object(|error| {
            error.key("message").string(message.as_bytes());
            error.key("type").string(b"server_error");
            error.key("code").string(code.as_bytes());
            add_sizes(error);
        });
        if sizes.iter().any(|(_, value)| value.is_some()) {
            o.key("usage").object(|usage| {
                usage.key("gufo").object(|gufo| {
                    gufo.key("code").string(code.as_bytes());
                    add_sizes(gufo);
                });
            });
        }
    })?;
    let mut answer = Answer::ok(body);
    answer.status = *status;
    answer.error_code = Some(code.clone().into());
    if refusal.retryable {
        answer.headers.push(("Retry-After", b"1".to_vec()));
    }
    Ok(answer)
}

/// The answer to a call that ended without a result. A route that reads its
/// own prompt calls a bad one the client's error.
pub fn stopped(stop: Stop) -> Result<Answer, Raised> {
    match stop {
        Stop::Missing => Ok(missing()),
        Stop::Streams => {
            Answer::error_from(400, b"'stream' must be false", CLIENT, "invalid_request")
        }
        Stop::Rejected { status, code, text } => {
            let mut answer = Answer::ok(text);
            answer.status = status;
            answer.error_code = Some(code.into());
            Ok(answer)
        }
        Stop::TooLong(message) => {
            Answer::error_from(400, &message, CLIENT, "context_length_exceeded")
        }
        Stop::Invalid(message) => Answer::error_from(400, &message, CLIENT, "invalid_prompt"),
        Stop::Generation(refusal) => Ok(Answer { failed: true, ..refused(&refusal)? }),
        Stop::Threw(raised) => Err(raised),
        Stop::Unknown => {
            let answer = Answer::error(500, b"unknown server error", INTERNAL, "server_exception");
            Ok(Answer { failed: true, ..answer })
        }
    }
}

/// As `stopped`, for the routes that share the Chat Completions errors.
pub fn stopped_openai(stop: Stop) -> Result<Answer, Raised> {
    stopped(match stop {
        Stop::TooLong(message) => Stop::TooLong(lossy(&message)?.into_bytes()),
        Stop::Invalid(message) => Stop::Invalid(lossy(&message)?.into_bytes()),
        stop => stop,
    })
}

pub fn caller<'a>(call: &Call<'a>) -> Caller<'a> {
    Caller { id: call.id, client: call.client }
}

/// What reading a body asks of the server. An exception waits in `raised`.
struct Checks<'a> {
    model: TextModel<'a>,
    served: &'a ModelRecord,
    stop: Option<Stop>,
}

impl Server for Checks<'_> {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(self.served.names.serves(name.as_bytes()))
    }

    fn check_sampling(&mut self, options: &GufoChatSampling) -> Outcome<()> {
        self.model.check_sampling(options).map_err(|stop| {
            self.stop = Some(stop);
            Failure::Stopped
        })
    }

    fn lora_count(&self) -> usize {
        self.served.settings.lora_count
    }
}

fn completed(request: &Completion, result: &GufoApiCompleted) -> Result<Answer, Raised> {
    let GufoApiCompleted { limited, matched, cancelled, .. } = *result;
    let body = json::object(|o| {
        o.key("content").string(bytes(&result.text));
        o.key("stop").bool(true);
        o.key("stopped_eos").bool(!limited && !cancelled && !matched);
        o.key("stopped_length").bool(limited);
        o.key("stopped_word").bool(matched);
        o.key("stopped_limit").bool(limited);
        o.key("stopping_word").string(bytes(&result.stop_sequence));
        o.key("tokens_predicted").number(result.completion_tokens as f64);
        o.key("tokens_evaluated").number(result.prompt_tokens as f64);
        o.key("tokens_cached").number(result.cached_prompt_tokens as f64);
        o.key("timings").raw(bytes(&result.timings));
        o.key("usage").raw(bytes(&result.usage));
        o.key("cache_persist").bool(request.cache_persist);
    })?;
    let mut answer = Answer::ok(body);
    let timing = format!(
        "ttft;dur={:.3}, inter_token;dur={:.3}, max_inter_token;dur={:.3}",
        result.ttft_ms, result.mean_inter_token_ms, result.max_inter_token_ms
    );
    answer.headers.push(("Server-Timing", timing.into_bytes()));
    answer.details = copy(bytes(&result.log_details))?;
    Ok(answer)
}

/// A completion's body, or the answer that refuses it.
pub fn read_completion(
    model: TextModel<'_>,
    served: &ModelRecord,
    api: Api,
    body: &[u8],
) -> Result<Completion, Box<Result<Answer, Raised>>> {
    let mut checks = Checks { model, served, stop: None };
    Completion::decode(body, api, &mut checks).map_err(|failure| {
        Box::new(match checks.stop {
            Some(Stop::Rejected { status, code, text }) => {
                Answer::error_from(status, &text, CLIENT, code)
            }
            Some(stop) => stopped(stop),
            None => rejected(failure),
        })
    })
}

/// llama-server's `/completion`: a raw prompt, continued.
pub fn completion(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |model| {
        let served = model.served()?;
        let request = match read_completion(model, &served, Api::LlamaServer, call.body) {
            Ok(request) => request,
            Err(refusal) => return *refusal,
        };
        model
            .complete(caller(call), &request, &served, call.cancel, |result| {
                completed(&request, result)
            })
            .or_else(stopped)
    })
}

/// llama-server's `/tokenize` at its defaults.
pub fn tokenize(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |model| {
        let text = match completion::tokenize(call.body) {
            Ok(text) => text,
            Err(failure) => return rejected(failure),
        };
        let answer = model.tokenize(caller(call), &text, |tokens| {
            json::object(|o| {
                o.key("tokens").array(|ids| {
                    // Up to ten digits and a comma each.
                    ids.reserve(tokens.len().saturating_mul(6));
                    for &token in tokens {
                        ids.count(token as usize);
                    }
                });
            })
            .map(Answer::ok)
        });
        answer.or_else(raised_prompt)
    })
}

/// For the routes that let an exception about the prompt through.
fn raised_prompt(stop: Stop) -> Result<Answer, Raised> {
    match stop {
        Stop::TooLong(message) | Stop::Invalid(message) => Err(Raised(message)),
        stop => stopped(stop),
    }
}

/// `/apply-template`: the prompt a chat request makes. As in llama-server,
/// `stream` is ignored.
pub fn apply_template(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |model| {
        model
            .chat(caller(call), GUFO_API_CHAT_RENDER, call.body, |prompt, _| {
                let prompt = lossy(prompt)?;
                json::object(|o| {
                    o.key("prompt").string(prompt.as_bytes());
                })
                .map(Answer::ok)
            })
            .or_else(stopped_openai)
    })
}

fn count(call: &Call<'_>, model: TextModel<'_>, chat_use: u32) -> Result<Answer, Stop> {
    model.chat(caller(call), chat_use, call.body, |_, tokens| {
        json::object(|o| {
            if chat_use != GUFO_API_CHAT_COUNT_MESSAGES {
                o.key("object").string(b"response.input_tokens");
            }
            o.key("input_tokens").number(tokens as f64);
        })
        .map(Answer::ok)
    })
}

/// The scheduler's refusal is an ordinary answer here.
fn count_openai(host: &Host, call: &Call<'_>, chat_use: u32) -> Result<Answer, Raised> {
    posted(host, |model| {
        count(call, model, chat_use).or_else(|stop| match stop {
            Stop::Generation(refusal) => refused(&refusal),
            stop => stopped_openai(stop),
        })
    })
}

/// The prompt size a Chat Completions request would have.
pub fn count_chat(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    count_openai(host, call, GUFO_API_CHAT_COUNT)
}

pub fn count_responses(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    count_openai(host, call, GUFO_API_CHAT_COUNT_RESPONSES)
}

pub fn count_messages(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |model| count(call, model, GUFO_API_CHAT_COUNT_MESSAGES).or_else(stopped))
}

/// The adapters of the server, or their new default scales.
pub fn lora_adapters(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    if call.method == "GET" {
        return host.text().map_or_else(|| Ok(missing()), list_lora);
    }
    posted(host, |model| {
        let entries = match lora::decode(call.body, model.served()?.settings.lora_count) {
            Ok(entries) => entries,
            Err(failure) => return rejected(failure),
        };
        match model.replace_lora(&entries) {
            Ok(()) => json::object(|o| {
                o.key("success").bool(true);
            })
            .map(Answer::ok),
            Err(Stop::Invalid(message)) => {
                Answer::error_from(400, &message, CLIENT, "invalid_request")
            }
            Err(stop) => raised_prompt(stop),
        }
    })
}

fn list_lora(model: TextModel<'_>) -> Result<Answer, Raised> {
    let (mut body, mut listed) = (json::Json::default(), Ok(()));
    body.array(|list| {
        listed = model.list_lora(&mut |adapter| {
            list.object(|item| {
                item.key("id").number(adapter.id as f64);
                item.key("path").string(bytes(&adapter.path));
                item.key("scale").number(f64::from(adapter.scale));
                item.key("task_name").string(bytes(&adapter.task_name));
                item.key("prompt_prefix").string(bytes(&adapter.prompt_prefix));
                if adapter.steering.len > 0 {
                    item.key("steering").string(bytes(&adapter.steering));
                }
            });
        });
    });
    match listed {
        Ok(()) => body.into_bytes().map(Answer::ok),
        Err(stop) => raised_prompt(stop),
    }
}
