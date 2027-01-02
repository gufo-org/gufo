//! `/v1/completions`: a raw prompt, continued, whole and streamed.

use crate::app::{Call, text_cancel};
use crate::chat::{Facts, broken_off, now, short_id, timing, unsent};
use crate::generation::{Generation, write_progress};
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::logprobs::{self, characters};
use crate::memory::no_memory;
use crate::reply::{Answer, Answered, Broken, Ended, Stream, Write};
use crate::text::{caller, missing, read_completion, record, served, stopped};
use crate::utf8::Decoder;
use gufo_chat_request::completion::{Api, Completion};
use gufo_chat_response::GufoChatFinishReason;
use gufo_text_backend::{Generated, Listener, Logprob, Stop};
use gufo_text_scheduler::Progress;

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

fn finish(generated: &Generated) -> &'static str {
    if generated.finish() == GufoChatFinishReason::Length { "length" } else { "stop" }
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
    /// Complete characters held before the next token, not yet in the emitted text.
    held: usize,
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

    fn add(&mut self, piece: &[u8], values: Option<&[Logprob]>) -> Result<bool, Raised> {
        if let Some(values) = values.filter(|_| self.logprobs) {
            let offset = self.offset + self.held;
            self.pending = Some(logprobs::completion(std::iter::once(values), offset)?);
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

    fn piece(&mut self, text: &[u8], logprobs: Option<&[Logprob]>) -> bool {
        self.piece_with_held(text, logprobs, None)
    }

    fn piece_with_held(
        &mut self,
        text: &[u8],
        logprobs: Option<&[Logprob]>,
        held: Option<usize>,
    ) -> bool {
        let sent = self.add(text, logprobs);
        // A stop prefix starts on a character boundary. Any unfinished bytes
        // before it will decode as one replacement character when released.
        self.held = held.map_or(0, |n| n + usize::from(self.decoder.has_pending()));
        self.keep(sent)
    }

    fn progress(&mut self, progress: Progress) -> bool {
        let sent = self.text(b"", None, |json| {
            json.key("prompt_progress").object(|json| write_progress(progress, json));
        });
        self.keep(sent)
    }
}

/// Runs the request and sends its chunks.
fn follow(
    chunks: &mut Chunks<'_, '_>,
    generation: &Generation,
    include_usage: bool,
    details: &mut Vec<u8>,
) -> Result<(), Stop> {
    let generated = generation.run(Some(chunks));
    if let Some(raised) = chunks.failure.take() {
        return Err(raised.into());
    }
    let generated = generated?;
    *details = generated.log_details().into_bytes();
    record(&generated);
    if !chunks.connected || generated.cancelled() {
        return Ok(());
    }
    let persist = generation.wanted.cache_persist;
    let mut end = || -> Result<(), Raised> {
        let rest = chunks.decoder.text(b"", true)?;
        let timed = chunks.text(&rest, Some(finish(&generated)), |json| {
            json.key("timings").raw(generated.timings_json().as_bytes());
            json.key("cache_persist").bool(persist);
        })?;
        if !timed {
            return Ok(());
        }
        if include_usage
            && !chunks.send(|json| {
                json.key("choices").array(|_| {});
                json.key("usage").raw(generated.usage_json().as_bytes());
                json.key("cache_persist").bool(persist);
            })?
        {
            return Ok(());
        }
        (chunks.write)(DONE);
        Ok(())
    };
    end().map_err(Stop::from)
}

fn streamed(
    host: &Host,
    generation: &Generation,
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
        held: 0,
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

fn head<'r>(generation: &'r Generation, request: &'r Completion) -> Head<'r> {
    let model = request.model.as_ref().map_or_else(|| generation.model(), String::as_bytes);
    Head { id: short_id("cmpl-"), created: now(), model }
}

fn whole(generation: &Generation, request: &Completion) -> Result<(Vec<u8>, Facts), Stop> {
    let generated = generation.run(None)?;
    let metrics = generated.metrics();
    let body = || {
        let text = Decoder::default().text(&generated.text, true)?;
        let logprobs = match request.streaming.logprobs {
            Some(_) => Some(logprobs::completion(generated.logprobs.iter().map(Vec::as_slice), 0)?),
            None => None,
        };
        json::object(|json| {
            head(generation, request).write(json);
            json.key("choices").array(|json| {
                choice(json, &text, logprobs.as_deref(), Some(finish(&generated)));
            });
            json.key("usage").raw(generated.usage_json().as_bytes());
            json.key("timings").raw(generated.timings_json().as_bytes());
            json.key("cache_persist").bool(request.cache_persist);
        })
    };
    let body = body().map_err(Stop::from)?;
    record(&generated);
    let details = generated.log_details().into_bytes();
    Ok((body, Facts { details, timing: timing(&metrics) }))
}

pub fn completions<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    if host.device_lost() {
        return Ok(Answer::device_lost(host.device_lost_message()));
    }
    let Some(backend) = host.text() else { return Ok(missing()) };
    let served = served(backend)?;
    let request = match read_completion(backend, &served, Api::OpenAi, call.body) {
        Ok(request) => request,
        Err(refusal) => return *refusal,
    };
    let started = {
        let cancel = text_cancel(&call.cancel);
        Generation::start_completion(backend, caller(call), &request, &served, cancel)
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_text_scheduler::StopFilter;

    fn check(
        stop: &str,
        pieces: &[&[u8]],
        tokens: &[&str],
        offsets: &[usize],
        text: &str,
        hit: bool,
    ) {
        assert_eq!(pieces.len(), tokens.len());
        assert_eq!(tokens.len(), offsets.len());
        let mut filter = StopFilter::new(vec![stop.as_bytes().to_vec()]);
        let mut frames = Vec::new();
        let mut chunks = Chunks {
            start: br#"data: {"id":"test""#.to_vec(),
            write: &mut |frame| {
                frames.push(String::from_utf8(frame.to_vec()).unwrap());
                true
            },
            decoder: Decoder::default(),
            logprobs: true,
            held: 0,
            pending: None,
            offset: 0,
            started: false,
            connected: true,
            failure: None,
        };
        for (piece, token) in pieces.iter().zip(tokens) {
            let row = [
                Logprob { token: token.as_bytes().to_vec(), logprob: -0.5, id: 1 },
                Logprob { token: b"alternative".to_vec(), logprob: -1.5, id: 2 },
            ];
            let safe = filter.push(piece);
            assert!(chunks.piece_with_held(&safe, Some(&row), filter.held_characters()));
        }
        let tail = filter.finish();
        if !tail.is_empty() {
            assert!(chunks.piece(&tail, None));
        }
        assert_eq!(filter.stopped(), hit);
        assert_eq!(frames.len(), tokens.len() + usize::from(!tail.is_empty()));
        let mut output = String::new();
        for frame in &frames {
            output.push_str(frame.split_once(r#""text":""#).unwrap().1.split('"').next().unwrap());
        }
        assert_eq!(output, text);
        for ((frame, token), offset) in frames.iter().zip(tokens).zip(offsets) {
            assert!(frame.contains(&format!(r#""tokens":["{token}"]"#)), "{frame}");
            assert!(frame.contains(r#""token_logprobs":[-0.5]"#), "{frame}");
            assert!(frame.contains(r#""alternative":-1.5"#), "{frame}");
            assert!(frame.contains(&format!(r#""text_offset":[{offset}]"#)), "{frame}");
        }
        if !tail.is_empty() {
            assert!(frames.last().unwrap().contains(r#""logprobs":null"#));
        }
    }

    #[test]
    fn offsets_follow_tokens_when_a_stop_prefix_is_held() {
        let pieces: [&[u8]; 3] = [b"New", b" York", b" City"];
        let tokens = ["New", " York", " City"];
        for stop in ["Paris", "Yorkshire", " Yorkshire"] {
            check(stop, &pieces, &tokens, &[0, 3, 8], "New York City", false);
        }
        check("Yorkshire", &pieces[..2], &tokens[..2], &[0, 3], "New York", false);
        check("York City", &pieces, &tokens, &[0, 3, 8], "New ", true);
    }

    #[test]
    fn offsets_follow_decoded_tokens_across_split_utf8() {
        let pieces: [&[u8]; 3] = [b"\xc3", b"\xa9", b"x"];
        check("ét", &pieces, &["", "é", "x"], &[0, 0, 1], "éx", false);
    }

    #[test]
    fn empty_score_text_does_not_lose_emitted_characters() {
        check("�y", &["�".as_bytes(), b"x"], &["", "x"], &[0, 1], "�x", false);
        check("Paris", &["�".as_bytes(), b"x"], &["", "x"], &[0, 1], "�x", false);
    }

    #[test]
    fn corrected_scores_do_not_count_visible_characters_twice() {
        let pieces: [&[u8]; 3] = [b"b\xe2", b"\x82\xac", b"!"];
        for stop in ["Paris", "€x"] {
            check(stop, &pieces, &["", "b€", "!"], &[0, 1, 2], "b€!", false);
        }
        let pieces: [&[u8]; 3] = [b"\xe2", b"\x82\xac!", b"?"];
        check("Paris", &pieces, &["", "��!", "?"], &[0, 0, 2], "€!?", false);
    }

    #[test]
    fn a_held_prefix_ends_an_incomplete_character() {
        for stop in ["Paris", "xy"] {
            check(stop, &[b"\xe2", b"x", b"!"], &["", "x", "!"], &[0, 0, 2], "�x!", false);
        }
        let pieces: [&[u8]; 4] = [b"\xe2", b"\xc3", b"\xa9", b"!"];
        check("ét", &pieces, &["", "", "é", "!"], &[0, 0, 1, 2], "�é!", false);
    }

    #[test]
    fn split_characters_advance_only_when_complete() {
        for stop in [None, Some("Paris"), Some("€x")] {
            let mut filter = StopFilter::new(stop.iter().map(|s| s.as_bytes().to_vec()).collect());
            let mut chunks = Chunks {
                start: br#"data: {"id":"test""#.to_vec(),
                write: &mut |_| true,
                decoder: Decoder::default(),
                logprobs: true,
                held: 0,
                pending: None,
                offset: 0,
                started: false,
                connected: true,
                failure: None,
            };
            let pieces: [&[u8]; 3] = [b"b\xe2", b"\x82\xac", b"!"];
            for (piece, end) in pieces.into_iter().zip([1, 2, 3]) {
                let row = [Logprob { token: piece.to_vec(), logprob: -0.25, id: 1 }];
                let safe = filter.push(piece);
                assert!(chunks.piece_with_held(&safe, Some(&row), filter.held_characters()));
                assert_eq!(chunks.offset + chunks.held, end, "{stop:?}");
            }
        }
    }
}
