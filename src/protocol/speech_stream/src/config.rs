//! `session.config`: the `/v1/audio/speech` body every segment starts from.

use gufo_json::{Object, Value};

use crate::segments::Granularity;

/// Facts about the loaded speech service.
#[derive(Debug, Clone, Default)]
pub struct Service {
    pub model_id: String,
    pub sample_rate: u32,
    /// Which `task_type` values the checkpoint accepts.
    pub task_base: bool,
    pub task_voice_design: bool,
    pub task_custom_voice: bool,
    /// Whether the runner supports live dual-track text streaming.
    pub supports_text_streaming: bool,
}

#[derive(Debug)]
pub struct Config {
    /// The speech body, with `"input":"validate"` until a segment replaces it.
    pub body: Object,
    pub granularity: Granularity,
    pub streaming: bool,
    pub dual_track: bool,
}

pub fn set_member(obj: &mut Object, key: &str, value: Value) {
    match obj.get_mut(key) {
        Some(slot) => *slot = value,
        None => {
            let _ = obj.push(key.to_string(), value);
        }
    }
}

pub use gufo_json::access::member_str;

/// Maps the client's fields to a speech body; the host validates the result.
pub fn parse(message: &Object, service: &Service) -> Result<Config, &'static str> {
    let mut body = Object::new();
    let mut granularity = Granularity::None;
    let mut streaming = false;
    let mut dual_track = false;
    for (name, value) in message.members() {
        match name.as_str() {
            "type" => {}
            "split_granularity" => {
                granularity = match value.as_str() {
                    Some("none") => Granularity::None,
                    Some("sentence") => Granularity::Sentence,
                    Some("clause") => Granularity::Clause,
                    _ => return Err("split_granularity must be none, sentence or clause"),
                }
            }
            "stream_audio" => {
                streaming = value.as_bool().ok_or("stream_audio must be boolean")?;
            }
            "dual_track" => {
                dual_track = value.as_bool().ok_or("dual_track must be boolean")?;
            }
            "word_timestamps" => {
                if value.as_bool() != Some(false) {
                    return Err("timestamps are not supported");
                }
            }
            "input" | "stream_format" => return Err("use input.text and stream_audio"),
            "ref_audio" => set_member(&mut body, "reference_audio", value.clone()),
            "ref_text" => set_member(&mut body, "reference_text", value.clone()),
            "x_vector_only_mode" => {
                let mode = match value.as_bool() {
                    Some(true) => "speaker_embedding_only",
                    Some(false) => "icl",
                    None => return Err("x_vector_only_mode must be boolean"),
                };
                set_member(&mut body, "voice_clone_mode", Value::String(mode.into()));
            }
            "task_type" => {
                let tasks = [
                    ("Base", service.task_base),
                    ("VoiceDesign", service.task_voice_design),
                    ("CustomVoice", service.task_custom_voice),
                ];
                if !tasks.contains(&(value.as_str().unwrap_or(""), true)) {
                    return Err("task_type does not match the loaded checkpoint");
                }
            }
            _ => set_member(&mut body, name, value.clone()),
        }
    }
    for (key, default) in [("model", service.model_id.as_str()), ("response_format", "wav")] {
        if body.get(key).is_none() {
            set_member(&mut body, key, Value::String(default.into()));
        }
    }
    if streaming && member_str(&body, "response_format") != "pcm" {
        return Err("stream_audio requires response_format pcm");
    }
    if dual_track {
        if !service.supports_text_streaming {
            return Err("dual_track is not supported by this TTS model");
        }
        if !streaming {
            return Err("dual_track requires stream_audio true");
        }
        if granularity != Granularity::None {
            return Err("dual_track cannot be combined with split_granularity");
        }
    }
    set_member(&mut body, "input", Value::String("validate".into()));
    Ok(Config { body, granularity, streaming, dual_track })
}
