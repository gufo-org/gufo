//! `session.update` of a transcription session.

use gufo_json::{Object, Value};

use super::{Host, Session, Step};
use crate::session::{
    MAX_NAME_BYTES, MAX_TRANSCRIPTION_PROMPT_BYTES, SAMPLE_RATE, as_f64, check_members, member_str,
    parse_turn_detection, set_member, turn_detection_json,
};

impl<H: Host> Session<H> {
    pub(super) fn update(&mut self, session: Option<&Value>) -> Step {
        if !self.audio.is_empty() || self.live.is_some() {
            return Err("commit or clear audio before session.update".into());
        }
        let session = members(
            session.ok_or("session.update requires session")?,
            &["type", "audio", "include"],
        )?;
        if session
            .get("type")
            .is_some_and(|kind| kind.as_str() != Some("transcription"))
        {
            return Err("only transcription sessions are supported".into());
        }
        if session
            .get("include")
            .is_some_and(|include| include.as_array().is_none_or(|items| !items.is_empty()))
        {
            return Err("transcription logprobs are not supported".into());
        }
        let mut next = self.config.clone();
        let (mut language, mut prompt) = (self.language.clone(), self.prompt.clone());
        let mut vad = None;
        let input = match session.get("audio") {
            Some(audio) => members(audio, &["input"])?.get("input"),
            None => None,
        };
        if let Some(input) = input {
            let allowed = [
                "format",
                "transcription",
                "turn_detection",
                "noise_reduction",
            ];
            let input = members(input, &allowed)?;
            if let Some(format) = input.get("format") {
                let format = members(format, &["type", "rate"])?;
                let rate = format.get("rate").map(as_f64);
                if member_str(format, "type") != "audio/pcm"
                    || rate.is_some_and(|rate| rate != Some(f64::from(SAMPLE_RATE)))
                {
                    return Err("realtime input requires mono PCM16 at 24000 Hz".into());
                }
            }
            if input
                .get("noise_reduction")
                .is_some_and(|option| !matches!(option, Value::Null))
            {
                return Err("noise_reduction must be null".into());
            }
            if let Some(detection) = input.get("turn_detection") {
                let settings = parse_turn_detection(detection)?;
                set_at(
                    &mut next,
                    &["audio", "input"],
                    "turn_detection",
                    turn_detection_json(settings),
                );
                vad = Some(settings);
            }
            if let Some(transcription) = input.get("transcription") {
                let path = ["audio", "input", "transcription"];
                for (name, value) in
                    members(transcription, &["model", "language", "prompt"])?.members()
                {
                    let Some(text) = value.as_str() else {
                        return Err(format!("{name} must be a string").into());
                    };
                    if name == "model" && !self.host.serves_model(text) {
                        return Err("unsupported transcription model".into());
                    }
                    match name.as_str() {
                        "language" => language = text.to_string(),
                        "prompt" => prompt = text.to_string(),
                        _ => {}
                    }
                    set_at(&mut next, &path, name, value.clone());
                }
            }
        }
        if prompt.len() > MAX_TRANSCRIPTION_PROMPT_BYTES || language.len() > MAX_NAME_BYTES {
            return Err("transcription configuration exceeds its text limit".into());
        }
        self.config = next;
        self.language = language;
        self.prompt = prompt;
        if let Some(settings) = vad {
            self.reset_vad(settings)?;
        }
        self.send_session("session.updated")
    }
}

/// `value` as an object with only `allowed` members.
pub(super) fn members<'a>(value: &'a Value, allowed: &[&str]) -> Result<&'a Object, String> {
    let object = value.as_object().ok_or("configuration must be an object")?;
    check_members(object, allowed, "transcription")?;
    Ok(object)
}

/// Sets `key` in the object at `path` within `config`.
pub(super) fn set_at(config: &mut Value, path: &[&str], key: &str, value: Value) {
    if let Some(Value::Object(object)) = path.iter().try_fold(config, |at, name| at.get_mut(name)) {
        set_member(object, key, value);
    }
}

/// Live transcription models are English-only.
pub(super) fn english(language: &str) -> bool {
    language.is_empty() || ["en", "english"].contains(&language.to_ascii_lowercase().as_str())
}
