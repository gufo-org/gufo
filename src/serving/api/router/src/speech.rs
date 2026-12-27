//! `/v1/audio/speech` and `/v1/audio/voices`.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json;
use crate::reply::{Answer, Answered, Ended, Stream, Write};
use gufo_audio::speech::{Fault, Flight, Format, Reply, Speaker, Speech};
use gufo_http_server::Delivered;

const SCHEMA: &[u8] = b"gufo.audio-tts-api.v1";

fn error(status: u16, message: &[u8], code: &'static str) -> Result<Answer, Raised> {
    Answer::error_from(status, message, "invalid_request_error", code)
}

fn refused(fault: &Fault) -> Result<Answer, Raised> {
    match fault.reply() {
        Ok(Reply { status, code, message }) => error(status, &message, code),
        Err(message) => Err(Raised(message.into())),
    }
}

fn raised(fault: &Fault) -> Raised {
    Raised(fault.reply().map_or_else(|message| message.into(), |reply| reply.message.into_owned()))
}

fn voices(speaker: Speaker<'_>) -> Result<Answer, Raised> {
    let body = json::object(|o| {
        o.key("object").string(b"list");
        o.key("schema").string(SCHEMA);
        o.key("data").array(|data| {
            for voice in speaker.voices() {
                data.object(|item| {
                    item.key("id").string(voice);
                    item.key("object").string(b"voice");
                    item.key("model").string(speaker.model_id());
                });
            }
        });
        // `data` is the list envelope of the rest of this API. Clients that
        // front this endpoint take only a bare array or a `voices` key:
        // llama-swap, for one, shows its own default list when it finds
        // neither. Keep both.
        o.key("voices").array(|names| {
            for voice in speaker.voices() {
                names.string(voice);
            }
        });
    })?;
    Ok(Answer::ok(body))
}

/// The start of a log line's details.
fn model(speaker: Speaker<'_>) -> Vec<u8> {
    [b"model=", speaker.model_id()].concat()
}

fn delivery(flight: &Flight) -> Delivered {
    let flight = flight.clone();
    Delivered::new(move |whole| flight.delivered(whole))
}

fn whole(speaker: Speaker<'_>, speech: &Speech<'_>, call: &Call<'_>) -> Result<Answer, Fault> {
    let flight = speech.admit();
    let spoken = speech.whole(&flight, &|| call.cancel.is_cancelled())?;
    let mut details = model(speaker);
    details.extend_from_slice(
        format!(
            " codec_steps={} audio_ms={} synthesis_ms={}",
            spoken.codec_steps, spoken.audio_ms, spoken.synthesis_ms
        )
        .as_bytes(),
    );
    Ok(Answer {
        headers: vec![
            ("Content-Type", b"audio/wav".to_vec()),
            ("X-Gufo-Schema", SCHEMA.to_vec()),
            ("X-Gufo-TTS-Backend", speaker.backend().to_vec()),
            ("X-Gufo-Codec-Steps", spoken.codec_steps.to_string().into_bytes()),
        ],
        details,
        delivered: Some(delivery(&flight)),
        ..Answer::ok(spoken.wav)
    })
}

fn streamed<'a>(speaker: Speaker<'a>, speech: Speech<'a>, call: &'a Call<'a>) -> Answered<'a> {
    let (content_type, name, events) = match speech.format() {
        Format::Events => ("text/event-stream", "sse", true),
        Format::Wav | Format::Pcm => ("audio/pcm", "pcm", false),
    };
    let flight = speech.admit();
    let delivered = delivery(&flight);
    let run = move |write: &mut Write<'_>| {
        let end = speech
            .stream(&flight, &|| call.cancel.is_cancelled(), write)
            .map_err(|fault| raised(&fault))?;
        let mut details = model(speaker);
        details.extend_from_slice(
            format!(" stream={name} audio_ms={} synthesis_ms={}", end.audio_ms, end.synthesis_ms)
                .as_bytes(),
        );
        Ok(Ended { details, error_code: end.error.map(Into::into), error_sent: end.told })
    };
    Answered {
        headers: vec![
            ("Content-Type", content_type.into()),
            ("Cache-Control", b"no-cache".to_vec()),
            ("X-Gufo-TTS-Backend", speaker.backend().to_vec()),
        ],
        stream: Some(Stream { events, defer: false, run: Box::new(run) }),
        delivered: Some(delivered),
        ..Answer::ok(Vec::new())
    }
}

pub fn speech<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(speaker) = host.speech() else { return Err(Raised(Vec::new())) };
    match (call.path, call.method) {
        ("/v1/audio/voices", "GET") => voices(speaker),
        ("/v1/audio/speech", "POST") => match speaker.read(call.body) {
            Ok(speech) if speech.format() == Format::Wav => {
                whole(speaker, &speech, call).or_else(|fault| refused(&fault))
            }
            Ok(speech) => Ok(streamed(speaker, speech, call)),
            Err(fault) => refused(&fault),
        },
        _ => {
            let message = b"HTTP method is not supported for this audio endpoint";
            error(405, message, "method_not_allowed")
        }
    }
}
