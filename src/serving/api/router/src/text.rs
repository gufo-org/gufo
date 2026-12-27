//! The text routes whose reply is one JSON document: llama-server's
//! completion, tokenizer, template and adapter routes, and the token counts of
//! the chat APIs.

use crate::app::{Call, text_cancel};
use crate::chat::timing;
use crate::generation::{lend, token_limit};
use crate::host::{Host, Raised};
use crate::json;
use crate::memory::no_memory;
use crate::reply::Answer;
use crate::utf8::Decoder;
use gufo_chat_request::completion::{self, Api, Completion, Server};
use gufo_chat_request::{Failure, GufoChatSampling, Outcome, Rejection, lora};
use gufo_chat_response::GufoChatFinishReason;
use gufo_model_record::ModelRecord;
use gufo_text_backend::{Adapter, Backend, Caller, Chat, ChatApi, Generated, Refusal, Start, Stop};
use std::sync::Arc;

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
    route: impl FnOnce(&Backend) -> Result<Answer, Raised>,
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
    let Refusal { code, message, required_bytes, remaining_bytes } = refusal;
    let name = code.name();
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
            error.key("code").string(name.as_bytes());
            add_sizes(error);
        });
        if sizes.iter().any(|(_, value)| value.is_some()) {
            o.key("usage").object(|usage| {
                usage.key("gufo").object(|gufo| {
                    gufo.key("code").string(name.as_bytes());
                    add_sizes(gufo);
                });
            });
        }
    })?;
    let mut answer = Answer::ok(body);
    answer.status = code.status();
    answer.error_code = Some(name.into());
    if code.retryable() {
        answer.headers.push(("Retry-After", b"1".to_vec()));
    }
    Ok(answer)
}

/// The answer to a call that ended without a result. A route that reads its
/// own prompt calls a bad one the client's error.
pub fn stopped(stop: Stop) -> Result<Answer, Raised> {
    match stop {
        Stop::Missing => Ok(missing()),
        Stop::Rejected { status, code, text } => {
            let mut answer = Answer::ok(text);
            answer.status = status;
            answer.error_code = Some(code.into());
            Ok(answer)
        }
        Stop::TooLong { message, .. } => {
            Answer::error_from(400, &message, CLIENT, "context_length_exceeded")
        }
        Stop::Invalid(message) => Answer::error_from(400, &message, CLIENT, "invalid_prompt"),
        Stop::Generation(refusal) => Ok(Answer { failed: true, ..refused(&refusal)? }),
        Stop::Threw(message) => Err(Raised(message)),
        Stop::Unknown => {
            let answer = Answer::error(500, b"unknown server error", INTERNAL, "server_exception");
            Ok(Answer { failed: true, ..answer })
        }
    }
}

/// As `stopped`, for the routes that share the Chat Completions errors.
pub fn stopped_openai(stop: Stop) -> Result<Answer, Raised> {
    stopped(match stop {
        Stop::TooLong { message, sizes } => {
            Stop::TooLong { message: lossy(&message)?.into_bytes(), sizes }
        }
        Stop::Invalid(message) => Stop::Invalid(lossy(&message)?.into_bytes()),
        stop => stop,
    })
}

pub fn caller<'a>(call: &Call<'a>) -> Caller<'a> {
    Caller { id: call.id, client: call.client }
}

/// What reading a body asks of the server. An exception waits in `raised`.
struct Checks<'a> {
    backend: &'a Backend,
    served: &'a ModelRecord,
    stop: Option<Stop>,
}

impl Server for Checks<'_> {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(self.served.names.serves(name.as_bytes()))
    }

    fn check_sampling(&mut self, options: &GufoChatSampling) -> Outcome<()> {
        self.backend.model.check_sampling(options).map_err(|stop| {
            self.stop = Some(stop);
            Failure::Stopped
        })
    }

    fn lora_count(&self) -> usize {
        self.served.settings.lora_count
    }
}

/// Counts a result in the server's metrics, unless the scheduler did.
pub fn record(generated: &Generated) {
    if !generated.recorded {
        gufo_text_scheduler::TextMetrics::get().record_generated(&generated.numbers);
    }
}

/// The record of the model as it is now.
pub fn served(backend: &Backend) -> Result<Arc<ModelRecord>, Raised> {
    backend.model.served().map_err(raised)
}

/// An error of a call that has no wording of its own.
fn raised(stop: Stop) -> Raised {
    match stop {
        Stop::TooLong { message, .. } | Stop::Invalid(message) | Stop::Threw(message) => {
            Raised(message)
        }
        Stop::Generation(refusal) => Raised(refusal.message),
        Stop::Missing | Stop::Rejected { .. } | Stop::Unknown => {
            Raised(b"the text model has no record".to_vec())
        }
    }
}

fn completed(request: &Completion, result: &Generated) -> Result<Answer, Raised> {
    let (finish, cancelled) = (result.finish(), result.cancelled());
    let limited = finish == GufoChatFinishReason::Length;
    let matched = finish == GufoChatFinishReason::StopSequence;
    let text = Decoder::default().text(&result.text, true)?;
    let body = json::object(|o| {
        o.key("content").string(&text);
        o.key("stop").bool(true);
        o.key("stopped_eos").bool(!limited && !cancelled && !matched);
        o.key("stopped_length").bool(limited);
        o.key("stopped_word").bool(matched);
        o.key("stopped_limit").bool(limited);
        o.key("stopping_word").string(&result.stop_sequence);
        o.key("tokens_predicted").number(result.numbers.completion_tokens as f64);
        o.key("tokens_evaluated").number(result.numbers.prompt_tokens as f64);
        o.key("tokens_cached").number(result.numbers.cached_prompt_tokens as f64);
        o.key("timings").raw(result.timings_json().as_bytes());
        o.key("usage").raw(result.usage_json().as_bytes());
        o.key("cache_persist").bool(request.cache_persist);
    })?;
    let mut answer = Answer::ok(body);
    answer.headers.push(("Server-Timing", timing(&result.metrics())));
    answer.details = result.log_details().into_bytes();
    Ok(answer)
}

/// A completion's body, or the answer that refuses it.
pub fn read_completion(
    backend: &Backend,
    served: &ModelRecord,
    api: Api,
    body: &[u8],
) -> Result<Completion, Box<Result<Answer, Raised>>> {
    let mut checks = Checks { backend, served, stop: None };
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
    posted(host, |backend| {
        let served = served(backend)?;
        let request = match read_completion(backend, &served, Api::LlamaServer, call.body) {
            Ok(request) => request,
            Err(refusal) => return *refusal,
        };
        let start = Start {
            max_tokens: token_limit(request.max_tokens, &served),
            observe: false,
            return_progress: false,
            cancel: text_cancel(&call.cancel),
        };
        let caller = caller(call);
        let generated = lend(&request, |lent| {
            // With adapters an empty prompt is refused, as in a stream.
            if lent.lora.is_empty() {
                backend.source().complete(caller, lent, start)
            } else {
                backend.source().start_completion(caller, lent, start)?.run(None)
            }
        });
        match generated {
            Ok(generated) => {
                record(&generated);
                completed(&request, &generated)
            }
            Err(stop) => stopped(stop),
        }
    })
}

/// llama-server's `/tokenize` at its defaults.
pub fn tokenize(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |backend| {
        let text = match completion::tokenize(call.body) {
            Ok(text) => text,
            Err(failure) => return rejected(failure),
        };
        let tokens = match backend.model.tokenize(caller(call), text.as_bytes()) {
            Ok(tokens) => tokens,
            Err(stop) => return stopped_openai(stop),
        };
        json::object(|o| {
            o.key("tokens").array(|ids| {
                // Up to ten digits and a comma each.
                ids.reserve(tokens.len().saturating_mul(6));
                for token in tokens {
                    ids.count(token as usize);
                }
            });
        })
        .map(Answer::ok)
    })
}

/// For the adapter routes, which read no prompt that could be a bad one. The
/// body is checked before the model call, so a length error in it is Gufo's own
/// fault: 500.
fn raised_lora(stop: Stop) -> Result<Answer, Raised> {
    match stop {
        Stop::TooLong { message, .. } | Stop::Invalid(message) => Err(Raised(message)),
        stop => stopped(stop),
    }
}

/// Reads a chat body whose prompt is only counted or shown.
fn decode(host: &Host, call: &Call<'_>, backend: &Backend, api: ChatApi) -> Result<Chat, Stop> {
    backend.model.decode_chat(caller(call), api, call.body, host.image_budget_bytes())
}

/// `/apply-template`: the prompt a chat request makes. As in llama-server,
/// `stream` is ignored.
pub fn apply_template(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |backend| {
        let prompt =
            decode(host, call, backend, ChatApi::Chat).and_then(|chat| chat.render(caller(call)));
        match prompt {
            Ok(prompt) => {
                let prompt = lossy(&prompt)?;
                json::object(|o| {
                    o.key("prompt").string(prompt.as_bytes());
                })
                .map(Answer::ok)
            }
            Err(stop) => stopped_openai(stop),
        }
    })
}

fn counted(tokens: usize, object: bool) -> Result<Answer, Raised> {
    json::object(|o| {
        if object {
            o.key("object").string(b"response.input_tokens");
        }
        o.key("input_tokens").number(tokens as f64);
    })
    .map(Answer::ok)
}

/// The scheduler's refusal is an ordinary answer here.
fn count_openai(host: &Host, call: &Call<'_>, api: ChatApi) -> Result<Answer, Raised> {
    posted(host, |backend| {
        let tokens = decode(host, call, backend, api).and_then(|chat| chat.count(caller(call)));
        match tokens {
            Ok(tokens) => counted(tokens, true),
            Err(Stop::Generation(refusal)) => refused(&refusal),
            Err(stop) => stopped_openai(stop),
        }
    })
}

/// The prompt size a Chat Completions request would have.
pub fn count_chat(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    count_openai(host, call, ChatApi::Chat)
}

pub fn count_responses(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    count_openai(host, call, ChatApi::Responses)
}

pub fn count_messages(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    posted(host, |backend| {
        let chat = match decode(host, call, backend, ChatApi::Messages) {
            Ok(chat) => chat,
            Err(stop) => return stopped(stop),
        };
        if chat.facts().stream {
            return Answer::error_from(400, b"'stream' must be false", CLIENT, "invalid_request");
        }
        match chat.count(caller(call)) {
            Ok(tokens) => counted(tokens, false),
            Err(stop) => stopped(stop),
        }
    })
}

/// The adapters of the server, or their new default scales.
pub fn lora_adapters(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    if call.method == "GET" {
        return host.text().map_or_else(|| Ok(missing()), list_lora);
    }
    posted(host, |backend| {
        let entries = match lora::decode(call.body, served(backend)?.settings.lora_count) {
            Ok(entries) => entries,
            Err(failure) => return rejected(failure),
        };
        match backend.model.replace_lora(&entries) {
            Ok(()) => json::object(|o| {
                o.key("success").bool(true);
            })
            .map(Answer::ok),
            Err(Stop::Invalid(message)) => {
                Answer::error_from(400, &message, CLIENT, "invalid_request")
            }
            Err(stop) => raised_lora(stop),
        }
    })
}

fn list_lora(backend: &Backend) -> Result<Answer, Raised> {
    let (mut body, mut listed) = (json::Json::default(), Ok(()));
    body.array(|list| {
        listed = backend.model.list_lora(&mut |adapter: &Adapter<'_>| {
            list.object(|item| {
                item.key("id").number(adapter.id as f64);
                item.key("path").string(adapter.path);
                item.key("scale").number(f64::from(adapter.scale));
                item.key("task_name").string(adapter.task_name);
                item.key("prompt_prefix").string(adapter.prompt_prefix);
                if !adapter.steering.is_empty() {
                    item.key("steering").string(adapter.steering);
                }
            });
        });
    });
    match listed {
        Ok(()) => body.into_bytes().map(Answer::ok),
        Err(stop) => raised_lora(stop),
    }
}
