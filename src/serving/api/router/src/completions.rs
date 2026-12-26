//! `/v1/completions`: a raw prompt, continued, whole and streamed.

use crate::app::Call;
use crate::chat::{Facts, broken_off, now, short_id, timing, unsent};
use crate::ffi::GufoApiLogprob;
use crate::generation::{Generated, Generation, Listener, Progress, entries};
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::logprobs::{self, characters};
use crate::memory::{copy, no_memory};
use crate::reply::{Answer, Answered, Broken, Ended, Stream, Write};
use crate::text::{caller, missing, read_completion, stopped};
use crate::text_model::{Stop, silent};
use crate::utf8::Decoder;
use gufo_chat_request::completion::{Api, Completion};
use gufo_chat_response::{GufoChatFinishReason, Metrics};

/// What every chunk and the whole reply start with.
struct Head<'r> {
    id: String,
    created: i64,
    model: &'r [u8],
}

impl Head<'_> {
    fn write(&self, json: &mut Json) {
        json.key("id").string(self.id.as_bytes());
        json.key("object").string(b"text_completion");
        json.key("created").number(self.created as f64);
        json.key("model").string(self.model);
    }
}

fn choice(json: &mut Json, text: &[u8], logprobs: Option<&[u8]>, finish: Option<&str>) {
    json.object(|json| {
        json.key("text").string(text);
        json.key("index").count(0);
        json.key("logprobs").raw(logprobs.unwrap_or(b"null"));
        match finish {
            Some(finish) => json.key("finish_reason").string(finish.as_bytes()),
            None => json.key("finish_reason").raw(b"null"),
        };
    });
}

fn finish(generated: &Generated<'_>) -> &'static str {
    if generated.finish_reason() == GufoChatFinishReason::Length { "length" } else { "stop" }
}

const DONE: &[u8] = b"data: [DONE]\n\n";

/// A server-sent event with `json` as its data.
fn frame(json: &[u8]) -> Result<Vec<u8>, Raised> {
    let mut frame = Vec::new();
    frame.try_reserve_exact(json.len() + 8).map_err(|_| no_memory())?;
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(json);
    frame.extend_from_slice(b"\n\n");
    Ok(frame)
}

struct Chunks<'r, 'w> {
    /// The start of each event, up to the members that differ.
    start: Vec<u8>,
    write: &'r mut Write<'w>,
    decoder: Decoder,
    logprobs: bool,
    /// The probabilities of the next chunk.
    pending: Option<Vec<u8>>,
    /// Characters sent so far.
    offset: usize,
    /// The reply has begun, so an error becomes part of it.
    started: bool,
    connected: bool,
    failure: Option<Raised>,
}

impl Chunks<'_, '_> {
    fn send(&mut self, members: impl FnOnce(&mut Json)) -> Result<bool, Raised> {
        let mut json = Json::after(&self.start, 160);
        members(&mut json);
        json.close();
        let mut frame = json.into_bytes()?;
        frame.try_reserve(2).map_err(|_| no_memory())?;
        frame.extend_from_slice(b"\n\n");
        self.started = true;
        self.connected = (self.write)(&frame);
        Ok(self.connected)
    }

    fn text(
        &mut self,
        text: &[u8],
        finish: Option<&str>,
        members: impl FnOnce(&mut Json),
    ) -> Result<bool, Raised> {
        let logprobs = self.pending.take();
        self.send(|json| {
            json.key("choices").array(|json| choice(json, text, logprobs.as_deref(), finish));
            members(json);
        })
    }

    fn add(&mut self, piece: &[u8], values: Option<&[GufoApiLogprob]>) -> Result<bool, Raised> {
        if let Some(values) = values.filter(|_| self.logprobs) {
            self.pending = Some(logprobs::completion(std::iter::once(values), self.offset)?);
        }
        let text = self.decoder.text(piece, false)?;
        self.offset += characters(&text);
        self.text(&text, None, |_| {})
    }

    fn keep(&mut self, sent: Result<bool, Raised>) -> bool {
        sent.unwrap_or_else(|raised| {
            self.failure = Some(raised);
            false
        })
    }
}

impl Listener for Chunks<'_, '_> {
    fn start(&mut self) -> bool {
        self.started = true;
        // Sends the headers.
        self.connected = (self.write)(b"");
        self.connected
    }

    fn piece(&mut self, text: &[u8], logprobs: Option<&[GufoApiLogprob]>) -> bool {
        let sent = self.add(text, logprobs);
        self.keep(sent)
    }

    fn progress(&mut self, progress: Progress) -> bool {
        let sent = self.text(b"", None, |json| {
            json.key("prompt_progress").object(|json| progress.write(json));
        });
        self.keep(sent)
    }
}

/// Runs the request and sends its chunks.
fn follow(
    chunks: &mut Chunks<'_, '_>,
    generation: &Generation<'_>,
    include_usage: bool,
    details: &mut Vec<u8>,
) -> Result<(), Stop> {
    let generated = generation.run(Some(chunks));
    if let Some(raised) = chunks.failure.take() {
        return Err(Stop::Threw(raised));
    }
    let generated = generated?;
    let metrics = generated.metrics().ok_or_else(silent)?;
    *details = copy(generated.log_details()).map_err(Stop::Threw)?;
    generation.record();
    if !chunks.connected || generated.cancelled() {
        return Ok(());
    }
    let persist = generation.started.cache_persist;
    let mut end = || -> Result<(), Raised> {
        let rest = chunks.decoder.text(b"", true)?;
        let timed = chunks.text(&rest, Some(finish(&generated)), |json| {
            json.key("timings").raw(metrics.timings_json.as_bytes());
            json.key("cache_persist").bool(persist);
        })?;
        if !timed {
            return Ok(());
        }
        if include_usage
            && !chunks.send(|json| {
                json.key("choices").array(|_| {});
                json.key("usage").raw(generated.usage());
                json.key("cache_persist").bool(persist);
            })?
        {
            return Ok(());
        }
        (chunks.write)(DONE);
        Ok(())
    };
    end().map_err(Stop::Threw)
}

fn streamed(
    host: &Host,
    generation: &Generation<'_>,
    request: &Completion,
    write: &mut Write<'_>,
) -> Result<Ended, Broken> {
    let mut start = Json::after(b"data: ", 160);
    start.open_first();
    head(generation, request).write(&mut start);
    let start = start.into_bytes()?;
    let mut chunks = Chunks {
        start,
        write,
        decoder: Decoder::default(),
        logprobs: request.streaming.logprobs.is_some(),
        pending: None,
        offset: 0,
        started: request.streaming.return_progress,
        connected: true,
        failure: None,
    };
    let mut details = Vec::new();
    match follow(&mut chunks, generation, request.streaming.include_usage, &mut details) {
        Ok(()) => Ok(Ended { details, ..Ended::default() }),
        Err(stop) if !chunks.started => Err(unsent(stop)),
        Err(stop) => {
            let (message, code) = broken_off(host, stop)?;
            let error = json::object(|json| {
                json.key("error").object(|json| {
                    json.key("message").string(&message);
                    json.key("type").string(b"server_error");
                    json.key("code").string(code.as_bytes());
                });
            })?;
            let error_sent = (chunks.write)(&frame(&error)?);
            (chunks.write)(DONE);
            Ok(Ended { details, error_code: Some(code.into()), error_sent })
        }
    }
}

fn head<'r>(generation: &'r Generation<'_>, request: &'r Completion) -> Head<'r> {
    let model = request.model.as_ref().map_or_else(|| generation.model(), String::as_bytes);
    Head { id: short_id("cmpl-"), created: now(), model }
}

fn whole(generation: &Generation<'_>, request: &Completion) -> Result<(Vec<u8>, Facts), Stop> {
    let generated = generation.run(None)?;
    let metrics: Metrics = generated.metrics().ok_or_else(silent)?;
    let body = || {
        let text = Decoder::default().text(generated.text(), true)?;
        let logprobs = match request.streaming.logprobs {
            Some(_) => Some(logprobs::completion(generated.logprobs().iter().map(entries), 0)?),
            None => None,
        };
        json::object(|json| {
            head(generation, request).write(json);
            json.key("choices").array(|json| {
                choice(json, &text, logprobs.as_deref(), Some(finish(&generated)));
            });
            json.key("usage").raw(generated.usage());
            json.key("timings").raw(metrics.timings_json.as_bytes());
            json.key("cache_persist").bool(request.cache_persist);
        })
    };
    let body = body().map_err(Stop::Threw)?;
    generation.record();
    let details = copy(generated.log_details()).map_err(Stop::Threw)?;
    Ok((body, Facts { details, timing: timing(&metrics) }))
}

pub fn completions<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    let Some(model) = host.text() else { return Ok(missing()) };
    let served = model.served()?;
    let request = match read_completion(model, &served, Api::OpenAi, call.body) {
        Ok(request) => request,
        Err(refusal) => return *refusal,
    };
    let started = Generation::start_completion(model, caller(call), &request, &served, call.cancel);
    let generation = match started {
        Ok(generation) => generation,
        Err(stop) => return stopped(stop),
    };
    if request.streaming.stream {
        let defer = !request.streaming.return_progress;
        let run = move |write: &mut Write<'_>| streamed(host, &generation, &request, write);
        return Ok(Stream { events: true, defer, run: Box::new(run) }.answer());
    }
    match whole(&generation, &request) {
        Ok((body, facts)) => Ok(facts.answer(body)),
        Err(stop) => stopped(stop),
    }
}
