//! The replies the text model writes to a conversation: Chat Completions,
//! Responses and Messages, whole and streamed.

use crate::app::{Call, text_cancel};
use crate::ffi::GUFO_API_LOG_ERROR;
use crate::generation::{Generation, write_progress};
use crate::host::{Host, Raised};
use crate::logprobs::{self, Places};
use crate::memory::{copy, no_memory};
use crate::reply::{Answer, Answered, Broken, Ended, Stream, Write};
use crate::text::{caller, lossy, missing, record, refused, stopped, stopped_openai};
use gufo_chat_response::Metrics;
use gufo_chat_response::anthropic::AnthropicOutput;
use gufo_chat_response::chat::{
    ChatStream, NonStreamingInput, ToolCall, ToolDelta, non_streaming_response, stream_error_sse,
};
use gufo_chat_response::responses::{ResponsesConfig, ResponsesOutput};
use gufo_generation_parse::{Event, Sink, Span};
use gufo_text_backend::{ChatApi, Generated, Listener, Logprob, Output, Parser, Stop};
use gufo_text_scheduler::Progress;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now() -> i64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    i64::try_from(now.as_secs()).unwrap_or(0)
}

/// `prefix` and 20 random letters and digits.
pub fn random_id(prefix: &str) -> String {
    let mut id = short_id(prefix);
    id.push_str(&short_id("")[..8]);
    id
}

/// `prefix` and 12 random letters and digits.
pub fn short_id(prefix: &str) -> String {
    const CHARACTERS: &[u8; 36] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut id = String::with_capacity(prefix.len() + 20);
    id.push_str(prefix);
    // Every `RandomState` has keys of its own.
    let mut left = RandomState::new().build_hasher().finish();
    for _ in 0..12 {
        let index = usize::try_from(left % 36).unwrap_or(0);
        id.push(char::from(CHARACTERS[index]));
        left /= 36;
    }
    id
}

/// What the client gets of the text, in the API's own form.
enum Form {
    Chat {
        stream: ChatStream,
        /// The probabilities of a token whose text is not sent yet.
        pending: String,
    },
    Responses {
        output: ResponsesOutput,
        /// Whether the open item is reasoning.
        open: Option<bool>,
        places: Option<Places>,
    },
    Messages(AnthropicOutput),
}

impl Form {
    fn new(generation: &Generation, api: ChatApi, streaming: bool) -> Result<Self, Stop> {
        let model = lossy(generation.model())?;
        Ok(match api {
            ChatApi::Responses => {
                let mut tools = Vec::new();
                let chat = generation.chat()?;
                for tool in chat.tools() {
                    let tool = lossy(tool)?;
                    tools.try_reserve(1).map_err(|_| no_memory())?;
                    tools.push(tool);
                }
                let mut namespaces = std::collections::BTreeMap::new();
                for (tool, name) in chat.namespaces() {
                    namespaces.insert(lossy(tool)?, lossy(name)?);
                }
                let choice = match generation.wanted.tool_choice {
                    _ if tools.is_empty() => "none",
                    NONE => "none",
                    REQUIRED => "required",
                    _ => "auto",
                };
                let config = ResponsesConfig {
                    id: random_id("resp_"),
                    created_at: now(),
                    model,
                    parallel_tool_calls: !tools.is_empty() && generation.wanted.parallel_tool_calls,
                    tool_choice: choice.to_owned(),
                    forced_tool_name: lossy(chat.forced_tool())?,
                    tool_definitions_json: tools,
                    namespaces,
                    cache_persist: generation.wanted.cache_persist,
                    top_logprobs: generation.wanted.logprobs,
                };
                Self::Responses {
                    output: ResponsesOutput::new(config, streaming).map_err(Raised::from)?,
                    open: None,
                    places: generation.wanted.logprobs.map(Places::new),
                }
            }
            ChatApi::Messages => Self::Messages(
                AnthropicOutput::new(random_id("msg_"), model, streaming).map_err(Raised::from)?,
            ),
            _ => Self::Chat {
                stream: ChatStream::new(random_id("chatcmpl-"), now(), model)
                    .map_err(Raised::from)?,
                pending: String::new(),
            },
        })
    }
}

/// `GUFO_GENERATION_TOOL_CHOICE_*`.
const NONE: u32 = 1;
const REQUIRED: u32 = 2;

/// Takes the parser's events and sends them on.
struct Reply<'r, 'w> {
    generation: &'r Generation,
    form: Form,
    /// `None` for a whole reply.
    write: Option<&'r mut Write<'w>>,
    /// The reply has begun, so an error becomes part of it.
    started: bool,
    connected: bool,
    calls: usize,
    /// What broke within a callback of the model or the parser.
    failure: Option<Stop>,
}

/// `text` as UTF-8, and `call` with a function that sends a frame.
macro_rules! sender {
    ($self:ident) => {
        &mut |frame: &str| match &mut $self.write {
            Some(write) => write(frame.as_bytes()),
            None => true,
        }
    };
}

impl Reply<'_, '_> {
    /// Keeps what came of sending; a client that has left ends the request.
    fn sent(&mut self, sent: Result<bool, Raised>) -> bool {
        match sent {
            Ok(true) => return true,
            Ok(false) => self.connected = false,
            Err(raised) => self.failure = Some(raised.into()),
        }
        self.generation.cancel();
        false
    }

    fn begin(&mut self) -> bool {
        if self.started {
            return self.connected;
        }
        self.started = true;
        let write = sender!(self);
        let sent = match &mut self.form {
            Form::Chat { stream, .. } => stream.emit_role(write),
            Form::Responses { output, .. } => output.begin(write),
            Form::Messages(output) => output.begin(write),
        };
        self.sent(sent.map_err(Raised::from))
    }

    fn text(&mut self, reasoning: bool, text: &[u8], spans: &[Span]) -> Result<bool, Raised> {
        let text = lossy(text)?;
        let write = sender!(self);
        Ok(match &mut self.form {
            Form::Chat { stream, pending } => {
                if text.is_empty() {
                    return Ok(true);
                }
                let logprobs = std::mem::take(pending);
                stream.emit_text_delta(reasoning, &text, &logprobs, write)?
            }
            Form::Responses { output, open, places } => {
                let taken = match places {
                    Some(places) if !reasoning => places.take(spans)?,
                    _ => None,
                };
                if text.is_empty() {
                    return Ok(true);
                }
                let id = if *open == Some(reasoning) {
                    String::new()
                } else {
                    *open = Some(reasoning);
                    random_id(if reasoning { "rs_" } else { "msg_" })
                };
                let (kept, sent) = match taken {
                    Some((kept, sent)) => (lossy(&kept)?, lossy(&sent)?),
                    None => (String::new(), "[]".to_owned()),
                };
                output.append(&text, reasoning, &id, &kept, &sent, write)?
            }
            Form::Messages(output) => output.append(&text, reasoning, write)?,
        })
    }

    fn tool(
        &mut self,
        (index, begin, complete): (usize, bool, bool),
        name: &[u8],
        arguments: &[u8],
    ) -> Result<bool, Raised> {
        if matches!(self.form, Form::Chat { .. }) && !begin && arguments.is_empty() {
            return Ok(self.connected);
        }
        let id = if begin { random_id("call_") } else { String::new() };
        let (name, arguments) = (lossy(name)?, lossy(arguments)?);
        let call =
            ToolDelta { index, begin, id: &id, name: &name, arguments: &arguments, complete };
        let write = sender!(self);
        match &mut self.form {
            Form::Chat { stream, pending } => {
                let logprobs = std::mem::take(pending);
                Ok(stream.emit_tool_delta(&call, &logprobs, write)?)
            }
            Form::Responses { output, open, .. } => {
                let item = if begin { random_id("fc_") } else { String::new() };
                if begin {
                    *open = None;
                }
                Ok(output.tool(&call, &item, write)?)
            }
            Form::Messages(output) => {
                let sent = output.tool(&call, write)?;
                // Complete arguments become the block's input object.
                match output.take_invalid_arguments() {
                    Some(message) => Err(Raised(message.into_bytes())),
                    None => Ok(sent),
                }
            }
        }
    }

    fn progress(&mut self, progress: Progress) -> Result<bool, Raised> {
        let json = crate::json::object(|json| write_progress(progress, json))?;
        let json = lossy(&json)?;
        let write = sender!(self);
        Ok(match &mut self.form {
            Form::Chat { stream, .. } => stream.emit_progress(&json, write)?,
            Form::Responses { output, .. } => output.progress(&json, write)?,
            Form::Messages(_) => self.connected,
        })
    }

    /// Notes a piece's probabilities before its text is parsed.
    fn note(&mut self, text: &[u8], values: Option<&[Logprob]>) -> Result<(), Raised> {
        match &mut self.form {
            Form::Chat { pending, .. } => {
                if let (Some(count), Some(values)) = (self.generation.wanted.logprobs, values) {
                    *pending = lossy(&logprobs::chat(values, count)?)?;
                }
            }
            Form::Responses { places: Some(places), .. } => places.push(text, values, false)?,
            _ => {}
        }
        Ok(())
    }

    /// Sends probabilities that no text carried.
    fn rest(&mut self) -> bool {
        let write = sender!(self);
        let sent = match &mut self.form {
            Form::Chat { stream, pending } if !pending.is_empty() => {
                stream.emit_empty_delta(&std::mem::take(pending), write)
            }
            _ => Ok(true),
        };
        self.sent(sent.map_err(Raised::from))
    }

    /// Ends the reply; the body of a whole one.
    fn complete(&mut self, generated: &Generated, metrics: &Metrics) -> Result<String, Raised> {
        let finish = generated.finish().into();
        let stop = lossy(&generated.stop_sequence)?;
        let started = self.generation.wanted;
        let calls = self.calls > 0;
        let write = sender!(self);
        Ok(match &mut self.form {
            Form::Chat { stream, .. } => {
                let (usage, persist) = (started.include_usage, started.cache_persist);
                stream.finish(finish, calls, usage, persist, metrics, write)?;
                String::new()
            }
            Form::Responses { output, .. } => output.complete(finish, metrics, write)?.0,
            Form::Messages(output) => output.complete(finish, &stop, metrics, write)?.0,
        })
    }

    /// Tells the client of an error within the stream.
    fn fail(&mut self, message: &str, code: &str) -> bool {
        let write = sender!(self);
        let sent = match &mut self.form {
            Form::Chat { .. } => stream_error_sse(message, code, write),
            Form::Responses { output, .. } => output.fail(message, write),
            Form::Messages(output) => output.fail(message, write),
        };
        // Without memory for the error, too, the stream only ends.
        sent.unwrap_or(false)
    }
}

impl Sink for Reply<'_, '_> {
    fn event(&mut self, event: Event<'_>) -> bool {
        let sent = match event {
            Event::ReasoningDelta { text, spans } => self.text(true, text, spans),
            Event::ContentDelta { text, spans } => self.text(false, text, spans),
            Event::ToolDelta { index, name, arguments, begin, complete } => {
                self.tool((index, begin, complete), name, arguments)
            }
            Event::FinalCall { .. } => {
                self.calls += 1;
                Ok(true)
            }
            _ => Ok(true),
        };
        self.sent(sent)
    }
}

impl Output for Reply<'_, '_> {
    fn stopped(&self) -> bool {
        !self.connected || self.failure.is_some()
    }
}

/// Parses the model's pieces as they come.
struct Follow<'f, 'r, 'w> {
    parser: Parser<'r>,
    reply: &'f mut Reply<'r, 'w>,
}

impl Follow<'_, '_, '_> {
    fn feed(&mut self, text: &[u8]) -> bool {
        self.parser.feed(text, self.reply).unwrap_or_else(|stop| {
            self.reply.failure = Some(stop);
            false
        })
    }
}

impl Listener for Follow<'_, '_, '_> {
    fn start(&mut self) -> bool {
        self.reply.begin()
    }

    fn piece(&mut self, text: &[u8], logprobs: Option<&[Logprob]>) -> bool {
        if let Err(raised) = self.reply.note(text, logprobs) {
            return self.reply.sent(Err(raised));
        }
        self.reply.begin() && self.feed(text) && self.reply.rest()
    }

    fn progress(&mut self, progress: Progress) -> bool {
        if !self.reply.begin() {
            return false;
        }
        let sent = self.reply.progress(progress);
        self.reply.sent(sent)
    }
}

/// What a finished generation leaves for the log and the headers.
#[derive(Default)]
pub struct Facts {
    pub details: Vec<u8>,
    pub timing: Vec<u8>,
}

impl Facts {
    pub fn answer(self, body: Vec<u8>) -> Answer {
        Answer {
            headers: vec![("Server-Timing", self.timing)],
            details: self.details,
            ..Answer::ok(body)
        }
    }
}

pub fn timing(metrics: &Metrics) -> Vec<u8> {
    format!(
        "ttft;dur={:.3}, inter_token;dur={:.3}, max_inter_token;dur={:.3}",
        metrics.ttft_ms, metrics.mean_inter_token_ms, metrics.max_inter_token_ms
    )
    .into_bytes()
}

/// Runs the request and sends its reply. The body of a whole one.
fn follow(reply: &mut Reply<'_, '_>, facts: &mut Facts) -> Result<String, Stop> {
    let generation = reply.generation;
    let whole = reply.write.is_none();
    // Only Responses places probabilities by the pieces of a whole reply.
    let heard = !whole || matches!(reply.form, Form::Responses { places: Some(_), .. });
    let mut follow = Follow { parser: generation.parser()?, reply };
    let generated = if heard { generation.run(Some(&mut follow)) } else { generation.run(None) };
    if let Some(failure) = follow.reply.failure.take() {
        return Err(failure);
    }
    let generated = generated?;
    let metrics = generated.metrics();
    facts.details = generated.log_details().into_bytes();
    record(&generated);
    facts.timing = timing(&metrics);
    if generated.cancelled() || !follow.reply.begin() {
        return follow.reply.failure.take().map_or(Ok(String::new()), Err);
    }
    let end = |follow: &mut Follow<'_, '_, '_>, ended: Result<bool, Stop>| {
        follow.reply.failure.take().map_or(ended, Err)
    };
    if !heard {
        let fed = follow.parser.feed(&generated.text, follow.reply);
        if !end(&mut follow, fed)? {
            return Ok(String::new());
        }
    }
    if let Form::Responses { places: Some(places), .. } = &mut follow.reply.form {
        places.push(b"", None, true).map_err(Stop::from)?;
    }
    let interrupted = generated.finish() != gufo_chat_response::GufoChatFinishReason::Stop;
    let finished = follow.parser.finish(interrupted, follow.reply);
    if !end(&mut follow, finished)? {
        return Ok(String::new());
    }
    follow.reply.complete(&generated, &metrics).map_err(Stop::from)
}

/// The words of an exception; `None` for one without any.
fn words(stop: &Stop) -> Option<&[u8]> {
    match stop {
        Stop::TooLong { message, .. } | Stop::Invalid(message) | Stop::Threw(message) => {
            Some(message)
        }
        Stop::Generation(refusal) => Some(&refusal.message),
        _ => None,
    }
}

/// An error that nothing of the reply precedes: the answer of a whole reply.
pub fn unsent(stop: Stop) -> Broken {
    instead(stopped(stop))
}

fn instead(answer: Result<Answer, Raised>) -> Broken {
    answer.map_or_else(Broken::Raised, |answer| Broken::Instead(Box::new(answer)))
}

/// The message and code of an error within a stream, whose cause the log
/// keeps beside the client's stable code.
pub fn broken_off(host: &Host, stop: Stop) -> Result<(Vec<u8>, String), Broken> {
    let Some(message) = words(&stop) else { return Err(unsent(stop)) };
    let code = match &stop {
        Stop::Generation(refusal) => refusal.code.name().to_owned(),
        _ => {
            host.log(GUFO_API_LOG_ERROR, "chat", message);
            "generation_failed".to_owned()
        }
    };
    let message = copy(if message.is_empty() { b"generation failed" } else { message })?;
    Ok((message, code))
}

fn streamed(
    host: &Host,
    generation: &Generation,
    api: ChatApi,
    write: &mut Write<'_>,
) -> Result<Ended, Broken> {
    let mut reply = Reply {
        generation,
        form: Form::new(generation, api, true).map_err(unsent)?,
        write: Some(write),
        started: false,
        connected: true,
        calls: 0,
        failure: None,
    };
    let mut facts = Facts::default();
    let ended = if generation.wanted.return_progress && !reply.begin() {
        reply.failure.take().map_or(Ok(String::new()), Err)
    } else {
        follow(&mut reply, &mut facts)
    };
    let Facts { details, .. } = facts;
    let stop = match ended {
        Ok(_) => return Ok(Ended { details, ..Ended::default() }),
        Err(stop) if !reply.started && api == ChatApi::Chat => {
            return Err(instead(stopped_openai(stop)));
        }
        Err(stop) if !reply.started => return Err(unsent(stop)),
        Err(stop) => stop,
    };
    let (message, code) = broken_off(host, stop)?;
    let message = lossy(&message)?;
    let error_sent = reply.fail(&message, &code);
    generation.cancel();
    Ok(Ended { details, error_code: Some(code.into()), error_sent })
}

/// Collects the final parse of a whole Chat Completions reply.
#[derive(Default)]
struct Parsed {
    reasoning: String,
    text: String,
    calls: Vec<ToolCall>,
    failure: Option<Raised>,
}

impl Parsed {
    fn add(&mut self, event: Event<'_>) -> Result<(), Raised> {
        match event {
            Event::FinalReasoning { text } => self.reasoning = lossy(text)?,
            Event::FinalContent { text, .. } => self.text = lossy(text)?,
            Event::FinalCall { name, arguments, .. } => {
                let call = ToolCall {
                    id: random_id("call_"),
                    name: lossy(name)?,
                    arguments: lossy(arguments)?,
                };
                self.calls.try_reserve(1).map_err(|_| no_memory())?;
                self.calls.push(call);
            }
            _ => {}
        }
        Ok(())
    }
}

impl Sink for Parsed {
    fn event(&mut self, event: Event<'_>) -> bool {
        self.failure = self.add(event).err();
        self.failure.is_none()
    }
}

fn whole_chat(generation: &Generation) -> Result<(String, Facts), Stop> {
    let generated = generation.run(None)?;
    let metrics = generated.metrics();
    // A cancelled reply has only the text so far; a stream ends before this.
    let enforce = !generated.cancelled()
        && generated.finish() == gufo_chat_response::GufoChatFinishReason::Stop;
    let mut parsed = Parsed::default();
    let ended = generation.chat()?.parse(&generated.text, enforce, &mut parsed);
    if let Some(raised) = parsed.failure {
        return Err(raised.into());
    }
    ended?;
    let logprobs = match generation.wanted.logprobs {
        Some(count) => logprobs::chat_whole(&generated.logprobs, count).and_then(|l| lossy(&l)),
        None => Ok(String::new()),
    };
    let body = non_streaming_response(&NonStreamingInput {
        id: &random_id("chatcmpl-"),
        created: now(),
        model: &lossy(generation.model()).map_err(Stop::from)?,
        reasoning: &parsed.reasoning,
        text: &parsed.text,
        calls: &parsed.calls,
        logprobs_json: &logprobs.map_err(Stop::from)?,
        finish_reason: generated.finish().into(),
        cache_persist: generation.wanted.cache_persist,
        metrics: &metrics,
    })
    .map_err(|error| Stop::from(Raised::from(error)))?;
    record(&generated);
    let details = generated.log_details().into_bytes();
    Ok((body, Facts { details, timing: timing(&metrics) }))
}

fn whole_reply(generation: &Generation, api: ChatApi) -> Result<(String, Facts), Stop> {
    let mut reply = Reply {
        generation,
        form: Form::new(generation, api, false)?,
        write: None,
        started: false,
        connected: true,
        calls: 0,
        failure: None,
    };
    let mut facts = Facts::default();
    let body = follow(&mut reply, &mut facts)?;
    Ok((body, facts))
}

/// The answer to a request that ended without a reply.
fn unanswered(api: ChatApi, stop: Stop) -> Result<Answer, Raised> {
    match stop {
        // Chat Completions calls the scheduler's refusal an answer.
        Stop::Generation(refusal) if api == ChatApi::Chat => refused(&refusal),
        stop if api == ChatApi::Chat => stopped_openai(stop),
        stop => stopped(stop),
    }
}

fn answer<'a>(host: &'a Host, call: &'a Call<'a>, api: ChatApi) -> Result<Answered<'a>, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    let Some(backend) = host.text() else { return Ok(missing()) };
    let started = {
        let cancel = text_cancel(&call.cancel);
        let budget = host.image_budget_bytes();
        Generation::start_chat(backend, caller(call), (api, call.body), budget, cancel)
    };
    let generation = match started {
        Ok(generation) => generation,
        Err(stop) => return unanswered(api, stop),
    };
    if generation.wanted.stream {
        let defer = !generation.wanted.return_progress;
        let run = move |write: &mut Write<'_>| streamed(host, &generation, api, write);
        return Ok(Stream { events: true, defer, run: Box::new(run) }.answer());
    }
    let whole =
        if api == ChatApi::Chat { whole_chat(&generation) } else { whole_reply(&generation, api) };
    match whole {
        Ok((body, facts)) => Ok(facts.answer(body.into_bytes())),
        Err(stop) => unanswered(api, stop),
    }
}

pub fn completions<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    answer(host, call, ChatApi::Chat)
}

pub fn responses<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    answer(host, call, ChatApi::Responses)
}

pub fn messages<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    answer(host, call, ChatApi::Messages)
}
