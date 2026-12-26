//! `/v1/audio/transcriptions`.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::{self, Json};
use crate::memory::no_memory;
use crate::reply::{Answer, Answered, Ended, Stream, Write};
use gufo_audio::clip::{Clip, Listener, Transcriber, Verdict};
use gufo_audio::{Failure, GufoTranscript};
use gufo_ffi::try_lossy;
use gufo_http::multipart;
use gufo_json::access::{member_str, non_null, number};
use gufo_json::{Limits, Numbers, Object, Value, dump, parse_value};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

const SCHEMA: &[u8] = b"gufo.audio-asr-api.v1";
const MAXIMUM_TEXT_FIELD_BYTES: usize = 16 << 10;
const MAXIMUM_FIELDS: usize = 12;
const INVALID_AUDIO: &str = "invalid_audio_input";
const INVALID_RESULT: &str = "invalid_transcription_result";
const FAILED: &str = "transcription_failed";

/// A request that ends without a transcript: with an error reply, or as one
/// that the server raised.
enum Refusal {
    Reply { status: u16, message: Vec<u8>, code: &'static str },
    Raised(Raised),
}

type Checked<T> = Result<T, Refusal>;

impl From<Raised> for Refusal {
    fn from(raised: Raised) -> Self {
        Self::Raised(raised)
    }
}

impl Refusal {
    fn cancelled() -> Self {
        let message = b"transcription cancelled".to_vec();
        Self::Reply { status: 499, message, code: "cancelled" }
    }
}

fn refuse<T>(message: impl Into<Vec<u8>>, code: &'static str) -> Checked<T> {
    Err(Refusal::Reply { status: 400, message: message.into(), code })
}

/// The message of a runner that failed, unless it raised an exception.
fn reason(failure: Failure) -> Result<String, Raised> {
    match failure {
        Failure::Failed(message) => Ok(message),
        Failure::Threw(message) => Err(Raised(message.into_bytes())),
        Failure::Raised => Err(Raised(b"unknown server error".to_vec())),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Text,
    Verbose,
    Diarized,
}

/// A checked form.
#[derive(Debug)]
struct Options<'b> {
    file: &'b [u8],
    prompt: &'b [u8],
    language: &'b [u8],
    format: Format,
    stream: bool,
    segments: bool,
    words: bool,
    maximum_new_tokens: usize,
}

/// The fields of a form, each at most once.
struct Fields<'b>(Vec<(Vec<u8>, &'b [u8])>);

impl<'b> Fields<'b> {
    fn get(&self, name: &str) -> Option<&'b [u8]> {
        self.0.iter().find(|(key, _)| key == name.as_bytes()).map(|(_, value)| *value)
    }
}

/// The times a client asks for.
#[derive(Default)]
struct Granularities {
    segments: bool,
    words: bool,
    invalid: bool,
}

fn read_form<'b>(content_type: &[u8], body: &'b [u8]) -> Checked<(Fields<'b>, Granularities)> {
    let (mut fields, mut times) = (Fields(Vec::new()), Granularities::default());
    let mut stopped = None;
    let limits = multipart::Limits { max_fields: MAXIMUM_FIELDS, unique_names: false };
    let read = multipart::parse(content_type, body, limits, &mut |field| {
        if field.name == b"timestamp_granularities[]" {
            match field.content {
                b"segment" => times.segments = true,
                b"word" => times.words = true,
                _ => times.invalid = true,
            }
            return true;
        }
        // Only the array can repeat.
        let repeated = fields.0.iter().any(|(name, _)| name == field.name);
        match crate::memory::copy(field.name) {
            Ok(name) if repeated => stopped = Some(Ok(name)),
            Ok(name) => fields.0.push((name, field.content)),
            Err(raised) => stopped = Some(Err(raised)),
        }
        stopped.is_none()
    });
    let malformed = |message: Vec<u8>| refuse(message, "invalid_multipart");
    match read {
        // Unknown fields are ignored, as in vLLM and the other
        // OpenAI-compatible servers.
        Ok(()) => Ok((fields, times)),
        Err(multipart::Failure::NotFormData | multipart::Failure::Boundary) => {
            let message = "Content-Type must be multipart/form-data with a boundary";
            refuse(message, "invalid_content_type")
        }
        Err(multipart::Failure::TooManyFields) => {
            malformed(b"multipart request contains too many fields".to_vec())
        }
        Err(multipart::Failure::Malformed(message)) => malformed(message.into()),
        Err(multipart::Failure::NoMemory) => Err(no_memory().into()),
        Err(multipart::Failure::Stopped | multipart::Failure::Duplicate(_)) => {
            let name = stopped.unwrap_or_else(|| Ok(Vec::new()))?;
            malformed(crate::form::concat(&[b"multipart field is duplicated: ", &name])?)
        }
    }
}

/// Whether `text` is a zero as C++ reads numbers: without a plus sign, and
/// without one that is too small to tell from zero.
fn is_zero(text: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(text) else { return false };
    let mantissa = text.split(['e', 'E']).next().unwrap_or_default();
    !text.starts_with('+')
        && text.parse::<f64>() == Ok(0.0)
        && !mantissa.bytes().any(|byte| matches!(byte, b'1'..=b'9'))
}

fn token_count(text: &[u8], maximum: usize) -> Option<usize> {
    let text = std::str::from_utf8(text).ok()?;
    let count = text.bytes().all(|byte| byte.is_ascii_digit()).then(|| text.parse().ok())??;
    (1..=maximum).contains(&count).then_some(count)
}

fn check<'b>(
    transcriber: Transcriber<'_>,
    fields: &Fields<'b>,
    times: Granularities,
) -> Checked<Options<'b>> {
    let Some(file) = fields.get("file").filter(|file| !file.is_empty()) else {
        return refuse("a non-empty audio 'file' is required", "missing_file");
    };
    if fields.get("model").is_some_and(|model| !transcriber.serves(model)) {
        return refuse("unsupported transcription model", "invalid_model");
    }
    let language = fields.get("language").unwrap_or_default();
    let prompt = fields.get("prompt").unwrap_or_default();
    if language.len().max(prompt.len()) > MAXIMUM_TEXT_FIELD_BYTES {
        return refuse("transcription text fields exceed 16384 bytes", "field_too_large");
    }
    let format = match fields.get("response_format") {
        None | Some(b"json") => Format::Json,
        Some(b"text") => Format::Text,
        Some(b"verbose_json") => Format::Verbose,
        Some(b"diarized_json") => Format::Diarized,
        Some(_) => {
            let message = "response_format must be json, text, verbose_json, or diarized_json";
            return refuse(message, "invalid_response_format");
        }
    };
    if fields.get("temperature").is_some_and(|temperature| !is_zero(temperature)) {
        return refuse("transcription supports temperature 0 only", "invalid_temperature");
    }
    let Granularities { mut segments, mut words, invalid } = times;
    if invalid {
        let message = "timestamp_granularities[] must be segment or word";
        return refuse(message, "invalid_timestamp_granularity");
    }
    if !segments && !words {
        (segments, words) = (true, true);
    } else if format != Format::Verbose {
        return refuse("timestamp_granularities[] requires verbose_json", "unsupported_option");
    }
    // `include[]` only requests logprobs, which this server cannot return.
    if fields.get("include[]").is_some() {
        return refuse("transcription logprobs are not supported", "unsupported_option");
    }
    let stream = match fields.get("stream") {
        None | Some(b"false") => false,
        Some(b"true") => true,
        Some(_) => return refuse("'stream' must be true or false", "invalid_parameter_type"),
    };
    if stream && !matches!(format, Format::Json | Format::Diarized) {
        let message = "streaming transcription requires json or diarized_json";
        return refuse(message, "invalid_response_format");
    }
    let maximum = transcriber.maximum_new_tokens();
    let maximum_new_tokens = match fields.get("max_tokens") {
        None => transcriber.default_new_tokens(),
        Some(text) => match token_count(text, maximum) {
            Some(count) => count,
            None => {
                let message = format!("max_tokens must be between 1 and {maximum}");
                return refuse(message, "invalid_max_tokens");
            }
        },
    };
    Ok(Options { file, prompt, language, format, stream, segments, words, maximum_new_tokens })
}

/// Waits for a whole transcript.
struct Patient<'c, 'a>(&'c Call<'a>);

impl Listener for Patient<'_, '_> {
    fn cancelled(&self) -> bool {
        self.0.cancel.is_cancelled()
    }
}

/// The members of a transcript beside its text, from the runner's side.
fn facts(clip: &Clip<'_>, segments: bool, words: bool) -> Result<Result<String, String>, Raised> {
    match clip.timestamps(segments, words) {
        Ok(facts) => Ok(Ok(facts)),
        Err(failure) => reason(failure).map(Err),
    }
}

/// `head` with the members of the object `facts` after its own.
fn joined(mut head: Vec<u8>, facts: &str) -> Result<Vec<u8>, Raised> {
    head.try_reserve_exact(facts.len()).map_err(|_| no_memory())?;
    head.pop();
    head.push(b',');
    head.extend_from_slice(&facts.as_bytes()[1..]);
    Ok(head)
}

/// Who spoke when.
struct Diarized {
    /// One object each.
    segments: Vec<Vec<u8>>,
    /// All members of the reply, the segments among them.
    body: Vec<u8>,
}

/// Reads speakers from the `facts` of a transcript with `text`; `head` writes
/// the members before those.
///
/// Only checked, clamped times are used. Some providers report speaker activity
/// apart from the words. Then each labelled word is one exact interval: joining
/// neighbouring words could invent speech across a gap.
fn diarize(facts: &str, text: &[u8], head: impl FnOnce(&mut Json)) -> Result<Diarized, Raised> {
    // They are valid, so only memory can be missing.
    let facts = parse_value(facts.as_bytes(), Limits::NONE)
        .ok()
        .and_then(Value::into_object)
        .ok_or_else(no_memory)?;
    let rows = |key| facts.get(key).and_then(Value::as_array);
    let (mut spoken, mut key) = (rows("segments").unwrap_or_default(), "text");
    let silent = |row: &Value| row.as_object().is_none_or(|row| member_str(row, "text").is_empty());
    if let Some(words) = rows("words").filter(|_| spoken.iter().all(silent)) {
        (spoken, key) = (words, "word");
    }
    // Forced alignment can omit words entirely. Every remaining word may have a
    // speaker even though only part of the transcript was attributed.
    let mut missing = key == "word" && facts.get("unaligned_words").is_some();
    let (mut segments, mut speakers) = (Vec::new(), Vec::new());
    for row in spoken.iter().filter_map(Value::as_object) {
        let text = member_str(row, key);
        if text.is_empty() {
            continue;
        }
        if row.get("speaker").is_none() {
            missing = true;
            continue;
        }
        let speaker = member_str(row, "speaker");
        if !speakers.contains(&speaker) {
            speakers.try_reserve(1).map_err(|_| no_memory())?;
            speakers.push(speaker);
        }
        segments.try_reserve(1).map_err(|_| no_memory())?;
        segments.push(json::object(|o| {
            o.key("type").string(b"transcript.text.segment");
            o.key("id").string(format!("seg_{}", segments.len()).as_bytes());
            o.key("speaker").string(speaker.as_bytes());
            o.key("text").string(text.as_bytes());
            o.key("start").number(seconds(row, "start"));
            o.key("end").number(seconds(row, "end"));
        })?);
    }
    let mut kept = Vec::new();
    for name in [
        "duration",
        "incomplete",
        "timestamp_failure_reason",
        "alignment_status",
        "unaligned_words",
    ] {
        if let Some(value) = facts.get(name) {
            kept.push((name, dump(value, Numbers::Canonical).map_err(|_| no_memory())?));
        }
    }
    let status = if segments.is_empty() {
        (!text.is_empty() || missing).then_some("unavailable")
    } else {
        Some(if missing { "partial" } else { "complete" })
    };
    let body = json::object(|o| {
        head(o);
        for (name, value) in &kept {
            o.key(name).raw(value.as_bytes());
        }
        o.key("speaker_count").count(speakers.len());
        if let Some(status) = status {
            o.key("diarization_status").string(status.as_bytes());
        }
        o.key("segments").array(|list| {
            for segment in &segments {
                list.raw(segment);
            }
        });
        o.key("usage").object(|usage| {
            usage.key("type").string(b"duration");
            usage.key("seconds").number(seconds(&facts, "duration").round());
        });
    })?;
    Ok(Diarized { segments, body })
}

fn seconds(row: &Object, key: &str) -> f64 {
    non_null(row, key).and_then(number).unwrap_or(0.0)
}

/// `value` as C++ streams write a double.
fn general(value: f64) -> String {
    let scientific = format!("{value:.5e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else { return scientific };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trimmed = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => text.to_owned(),
    };
    if (-4..6).contains(&exponent) {
        let digits = usize::try_from(5 - exponent).unwrap_or(0);
        return trimmed(&format!("{value:.digits$}"));
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{}e{sign}{:02}", trimmed(mantissa), exponent.abs())
}

fn log_details(transcriber: Transcriber<'_>, more: &str) -> Vec<u8> {
    [b"model=", transcriber.model_id(), more.as_bytes()].concat()
}

fn whole(
    transcriber: Transcriber<'_>,
    clip: &mut Clip<'_>,
    options: &Options<'_>,
    call: &Call<'_>,
    decode_ms: f64,
) -> Checked<Answer> {
    let Options { prompt, language, format, maximum_new_tokens, .. } = *options;
    if let Err(unheard) = clip.run(prompt, language, maximum_new_tokens, &Patient(call)) {
        let message = reason(unheard.failure)?.into_bytes();
        if call.cancel.is_cancelled() {
            return Err(Refusal::cancelled());
        }
        let (status, code) = unheard.invalid.map_or((500, FAILED), |code| (400, code));
        return Err(Refusal::Reply { status, message, code });
    }
    let transcript = clip.transcript();
    let text = try_lossy(transcript.text).map_err(|_| no_memory())?;
    let mut headers = Vec::new();
    let body = if format == Format::Text {
        headers.push(("Content-Type", b"text/plain; charset=utf-8".to_vec()));
        text.into_bytes()
    } else if format == Format::Json {
        json::object(|o| {
            o.key("text").string(text.as_bytes());
        })?
    } else {
        let facts = match facts(clip, options.segments, options.words)? {
            Ok(facts) => facts,
            Err(message) => {
                let message = message.into_bytes();
                return Err(Refusal::Reply { status: 500, message, code: INVALID_RESULT });
            }
        };
        if format == Format::Diarized {
            let head = |o: &mut Json| {
                o.key("task").string(b"transcribe");
                o.key("text").string(text.as_bytes());
            };
            diarize(&facts, text.as_bytes(), head)?.body
        } else {
            let mut language = crate::memory::copy(transcript.language)?;
            language.make_ascii_lowercase();
            let head = json::object(|o| {
                o.key("text").string(text.as_bytes());
                o.key("task").string(b"transcribe");
                o.key("language").string(&language);
            })?;
            joined(head, &facts)?
        }
    };
    let GufoTranscript {
        chunks,
        audio_tokens,
        generated_tokens,
        audio_samples,
        sample_rate,
        feature_extraction_ms,
        audio_encoder_ms,
        text_decoder_ms,
        ..
    } = transcript.facts;
    let timing = format!(
        "decode_audio;dur={}, features;dur={}, audio_encoder;dur={}, text_decoder;dur={}",
        general(transcript.facts.decode_audio_ms + decode_ms),
        general(feature_extraction_ms),
        general(audio_encoder_ms),
        general(text_decoder_ms)
    );
    headers.push(("X-Gufo-Schema", SCHEMA.to_vec()));
    headers.push(("X-Gufo-ASR-Backend", transcriber.backend().to_vec()));
    headers.push(("Server-Timing", timing.into_bytes()));
    let audio_ms = 1000 * audio_samples as u64 / u64::from(sample_rate.max(1));
    let details = log_details(
        transcriber,
        &format!(
            " chunks={chunks} audio_tokens={audio_tokens} generated_tokens={generated_tokens} \
             audio_ms={audio_ms} feature_ms={feature_extraction_ms:.6} \
             encoder_ms={audio_encoder_ms:.6} decoder_ms={text_decoder_ms:.6}"
        ),
    );
    Ok(Answer { headers, details, ..Answer::ok(body) })
}

/// What a streamed transcription has sent.
struct Sent<'w, 'r> {
    write: &'r mut Write<'w>,
    connected: bool,
    text: Vec<u8>,
    raised: Option<Raised>,
}

impl Sent<'_, '_> {
    fn event(&mut self, kind: &str, data: &[u8]) -> Result<bool, Raised> {
        if self.connected {
            let event = [b"event: ", kind.as_bytes(), b"\ndata: ", data, b"\n\n"];
            self.connected = (self.write)(&crate::form::concat(&event)?);
        }
        Ok(self.connected)
    }

    /// Sends what `text` adds to the text that was sent.
    fn progress(&mut self, text: &[u8]) -> Result<Verdict, Raised> {
        let Some(delta) = text.strip_prefix(&self.text[..]) else { return Ok(Verdict::Changed) };
        if !delta.is_empty() {
            let data = json::object(|o| {
                o.key("type").string(b"transcript.text.delta");
                o.key("delta").string(delta);
            })?;
            self.text.try_reserve(delta.len()).map_err(|_| no_memory())?;
            self.text.extend_from_slice(delta);
            self.event("transcript.text.delta", &data)?;
        }
        Ok(if self.connected { Verdict::GoOn } else { Verdict::Stop })
    }

    /// Ends the stream with an error the client gets to know.
    fn error(&mut self, code: &'static str, message: &str) -> Result<Ended, Raised> {
        let data = json::object(|o| {
            o.key("type").string(b"error");
            o.key("code").string(code.as_bytes());
            o.key("message").string(message.as_bytes());
        })?;
        let error_sent = self.event("error", &data)?;
        Ok(Ended { error_code: Some(code.into()), error_sent, ..Ended::default() })
    }
}

/// Sends text while it is made.
struct Eager<'c, 'a, 'w, 'r> {
    call: &'c Call<'a>,
    sent: Mutex<Sent<'w, 'r>>,
}

impl Listener for Eager<'_, '_, '_, '_> {
    fn cancelled(&self) -> bool {
        // A model may ask on one thread while text is sent on another.
        let left = self.sent.try_lock().is_ok_and(|sent| !sent.connected || sent.raised.is_some());
        left || self.call.cancel.is_cancelled()
    }

    fn streams(&self) -> bool {
        true
    }

    fn on_text(&self, text: &[u8]) -> Verdict {
        let mut sent = self.sent.lock().unwrap_or_else(PoisonError::into_inner);
        sent.progress(text).unwrap_or_else(|raised| {
            sent.raised = Some(raised);
            Verdict::Stop
        })
    }
}

fn run_stream(
    transcriber: Transcriber<'_>,
    clip: &mut Clip<'_>,
    options: &Options<'_>,
    call: &Call<'_>,
    write: &mut Write<'_>,
) -> Result<Ended, Raised> {
    let cancelled = || Ended { error_code: Some("cancelled".into()), ..Ended::default() };
    let sent = Sent { write, connected: true, text: Vec::new(), raised: None };
    let eager = Eager { call, sent: Mutex::new(sent) };
    let Options { prompt, language, maximum_new_tokens, .. } = *options;
    let heard = clip.run(prompt, language, maximum_new_tokens, &eager);
    let mut sent = eager.sent.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(raised) = sent.raised.take() {
        return Err(raised);
    }
    if let Err(unheard) = heard {
        let message = reason(unheard.failure)?;
        if !sent.connected || call.cancel.is_cancelled() {
            return Ok(cancelled());
        }
        return sent.error(unheard.invalid.unwrap_or(FAILED), &message);
    }
    let facts = match facts(clip, true, true)? {
        Ok(facts) => facts,
        Err(message) => return sent.error(INVALID_RESULT, &message),
    };
    let transcript = clip.transcript();
    match sent.progress(transcript.text)? {
        Verdict::GoOn => {}
        Verdict::Stop => return Ok(Ended::default()),
        Verdict::Changed => {
            return sent.error(FAILED, "ASR transcript changed its committed prefix");
        }
    }
    let head = |o: &mut Json| {
        o.key("type").string(b"transcript.text.done");
        o.key("text").string(transcript.text);
    };
    let done = if options.format == Format::Diarized {
        let Diarized { segments, body } = diarize(&facts, transcript.text, head)?;
        for segment in &segments {
            if !sent.event("transcript.text.segment", segment)? {
                return Ok(cancelled());
            }
        }
        body
    } else {
        joined(json::object(head)?, &facts)?
    };
    sent.event("transcript.text.done", &done)?;
    let GufoTranscript { chunks, generated_tokens, .. } = transcript.facts;
    let more = format!(" chunks={chunks} generated_tokens={generated_tokens}");
    Ok(Ended { details: log_details(transcriber, &more), ..Ended::default() })
}

fn transcribe<'a>(transcriber: Transcriber<'a>, call: &'a Call<'a>) -> Checked<Answered<'a>> {
    let (fields, times) = read_form(call.content_type(), call.body)?;
    let options = check(transcriber, &fields, times)?;
    let started = Instant::now();
    let mut clip = match transcriber.read(options.file, &Patient(call)) {
        Ok(clip) => clip,
        Err(failure) => {
            let message = reason(failure)?;
            if call.cancel.is_cancelled() {
                return Err(Refusal::cancelled());
            }
            return refuse(message, INVALID_AUDIO);
        }
    };
    let decode_ms = started.elapsed().as_secs_f64() * 1e3;
    if !options.stream {
        return whole(transcriber, &mut clip, &options, call, decode_ms);
    }
    let run =
        move |write: &mut Write<'_>| Ok(run_stream(transcriber, &mut clip, &options, call, write)?);
    Ok(Answered {
        headers: vec![
            ("Content-Type", b"text/event-stream".to_vec()),
            ("Cache-Control", b"no-cache".to_vec()),
            ("X-Accel-Buffering", b"no".to_vec()),
            ("X-Gufo-Schema", SCHEMA.to_vec()),
            ("X-Gufo-ASR-Backend", transcriber.backend().to_vec()),
        ],
        stream: Some(Stream { events: true, defer: false, run: Box::new(run) }),
        ..Answer::ok(Vec::new())
    })
}

pub fn transcriptions<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(transcriber) = host.transcriber() else { return Err(Raised(Vec::new())) };
    let answer = if call.method == "POST" {
        transcribe(transcriber, call)
    } else {
        let message = b"HTTP method is not supported for this transcription endpoint".to_vec();
        Err(Refusal::Reply { status: 405, message, code: "method_not_allowed" })
    };
    answer.or_else(|refusal| match refusal {
        Refusal::Reply { status, message, code } => {
            Answer::error_from(status, &message, "invalid_request_error", code)
        }
        Refusal::Raised(raised) => Err(raised),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_read_as_from_a_stream() {
        for (value, text) in [
            (0.0, "0"),
            (1.0, "1"),
            (0.1, "0.1"),
            (12.345678, "12.3457"),
            (123456.0, "123456"),
            (999999.5, "1e+06"),
            (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001234, "1.234e-05"),
            (100.0, "100"),
            (99999.95, "99999.9"),
        ] {
            assert_eq!(general(value), text);
        }
    }

    #[test]
    fn only_a_zero_is_a_zero() {
        for text in ["0", "-0", "0.0", ".0", "0.", "0e5", "000"] {
            assert!(is_zero(text.as_bytes()), "{text}");
        }
        for text in ["", "+0", "1", "1e-400", "0e", " 0", "0 ", "nan", "inf", ".", "-"] {
            assert!(!is_zero(text.as_bytes()), "{text}");
        }
    }

    #[test]
    fn token_counts_are_digits_in_range() {
        assert_eq!(token_count(b"007", 7), Some(7));
        for text in ["", "0", "8", "+1", "-1", "1.0", " 1", "99999999999999999999999"] {
            assert_eq!(token_count(text.as_bytes(), 7), None, "{text}");
        }
    }
}
