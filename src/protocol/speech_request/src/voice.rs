//! The voice and its conditioning: the speaker, the instructions, and the
//! preset or the reference audio.

use crate::{Conditioning, Host, Outcome, REQUIRED, UNSUPPORTED, bad_request, reject};
use gufo_json::Value;
use gufo_json::access::member_str;

pub struct Voice<'a> {
    pub speaker: &'a [u8],
    pub instruct: &'a str,
    pub reference_text: &'a [u8],
    pub speaker_embedding_only: bool,
}

/// A member that is present, null included, and not a string.
fn mistyped(root: &Value, name: &str) -> bool {
    root.get(name).is_some_and(|value| value.as_str().is_none())
}

fn listed(conditioning: &Conditioning<'_>, name: &[u8]) -> bool {
    conditioning.voices.iter().any(|voice| voice == name)
}

const MAX_BLEND_TERMS: usize = 8;

/// Parses `"name1[:w1]+name2[:w2][+...]"` into component voice names when
/// `spec` contains `+` and every component has a valid name and positive finite
/// weight. Returns `None` when `spec` is malformed.
fn parse_blend_names(spec: &[u8]) -> Option<Vec<&[u8]>> {
    if !spec.contains(&b'+') {
        return None;
    }
    let mut names = Vec::new();
    for part in spec.split(|&b| b == b'+') {
        if part.is_empty() || names.len() >= MAX_BLEND_TERMS {
            return None;
        }
        let (name, weight_bytes) = match part.iter().position(|&b| b == b':') {
            Some(pos) => (&part[..pos], Some(&part[pos + 1..])),
            None => (part, None),
        };
        if name.is_empty() || name.iter().any(|&b| b <= 0x20 || b == 0x7F || b == b':') {
            return None;
        }
        if let Some(weight_bytes) = weight_bytes {
            let weight_str = std::str::from_utf8(weight_bytes).ok()?;
            if weight_str.is_empty() || weight_str.bytes().any(|b| b.is_ascii_whitespace()) {
                return None;
            }
            let weight: f64 = weight_str.parse().ok()?;
            if !weight.is_finite() || weight <= 0.0 {
                return None;
            }
        }
        names.push(name);
    }
    (names.len() >= 2).then_some(names)
}

/// The voice named by `voice`, or the default one, with its conditioning.
pub fn select<'a, 'h: 'a>(
    root: &'a Value,
    voice: Option<&'a str>,
    conditioning: &Conditioning<'a>,
    host: &mut impl Host<'h>,
) -> Outcome<'h, Voice<'a>> {
    if conditioning.require_voice && voice.is_none() {
        return bad_request("missing_voice", "this TTS model requires a 'voice' speaker");
    }
    // The default voice if it is listed, else the first one.
    let default_voice = conditioning.default_voice;
    let fallback = match conditioning.voices.iter().next() {
        Some(first) if default_voice.is_empty() || !listed(conditioning, default_voice) => first,
        _ => default_voice,
    };
    let speaker = voice.map_or(fallback, str::as_bytes);
    let blend_names = if listed(conditioning, speaker) {
        None
    } else if let Some(names) = parse_blend_names(speaker) {
        if !names.iter().all(|name| listed(conditioning, name)) {
            return bad_request("invalid_voice", "unsupported Qwen3-TTS voice");
        }
        Some(names)
    } else {
        return bad_request("invalid_voice", "unsupported Qwen3-TTS voice");
    };
    if mistyped(root, "language") {
        return bad_request("invalid_parameter_type", "'language' must be a string");
    }
    if mistyped(root, "instructions") {
        return bad_request("invalid_parameter_type", "'instructions' must be a string");
    }
    let instruct = member_str(root, "instructions");
    if conditioning.instructions == REQUIRED && instruct.is_empty() {
        let message = "VoiceDesign requests require non-empty 'instructions'";
        return bad_request("missing_instruction", message);
    }
    if conditioning.instructions == UNSUPPORTED && !instruct.is_empty() {
        let message = "instructions are not supported by this TTS model";
        return bad_request("unsupported_field", message);
    }
    // A null reference member counts as present.
    let has_reference_fields = ["reference_audio", "reference_text", "voice_clone_mode"]
        .iter()
        .any(|name| root.get(name).is_some());
    let mut voice = Voice { speaker, instruct, reference_text: b"", speaker_embedding_only: false };
    let is_preset = if let Some(ref names) = blend_names {
        let mut preset_count = 0usize;
        for name in names {
            if host.preset(name)? {
                preset_count += 1;
            }
        }
        if preset_count > 0 && preset_count != names.len() {
            return bad_request(
                "invalid_voice",
                "cannot blend voice presets with non-preset voices",
            );
        }
        if preset_count == names.len() {
            // Inform the host of the full blend expression so it resolves all
            // preset entries and weights.
            host.preset(speaker)?
        } else {
            if !conditioning.unconditioned {
                return bad_request("invalid_voice", "unsupported Qwen3-TTS voice");
            }
            false
        }
    } else {
        host.preset(speaker)?
    };
    if is_preset {
        if !conditioning.reference_presets {
            let message = "voice presets are not supported by this TTS model";
            return bad_request("unsupported_field", message);
        }
        // The named preset already carries the reference audio, so accepting
        // per-request reference fields too would leave which one wins ambiguous.
        if has_reference_fields {
            let message =
                [b"voice '", speaker, b"' is a preset that already supplies reference audio"];
            return reject(400, "unsupported_field", message.concat());
        }
    } else if has_reference_fields
        || conditioning.reference_audio == REQUIRED
        || !conditioning.unconditioned
    {
        reference(root, conditioning, host, &mut voice)?;
    }
    Ok(voice)
}

/// The body's reference audio, text and clone mode.
fn reference<'a, 'h: 'a>(
    root: &'a Value,
    conditioning: &Conditioning<'_>,
    host: &mut impl Host<'h>,
    voice: &mut Voice<'a>,
) -> Outcome<'h, ()> {
    if conditioning.reference_audio == UNSUPPORTED {
        let message = "reference audio fields are not supported by this TTS model";
        return bad_request("unsupported_field", message);
    }
    let Some(Value::String(audio)) = root.get("reference_audio") else {
        let message = "voice cloning requires base64 WAV 'reference_audio'";
        return bad_request("missing_reference_audio", message);
    };
    let mode = root.get("voice_clone_mode");
    if mode.is_some_and(|mode| !matches!(mode.as_str(), Some("icl" | "speaker_embedding_only"))) {
        let message = "'voice_clone_mode' must be 'icl' or 'speaker_embedding_only'";
        return bad_request("invalid_voice_clone_mode", message);
    }
    voice.speaker_embedding_only = mode.and_then(Value::as_str) == Some("speaker_embedding_only");
    // The missing ICL text is reported before a mistyped one.
    let text = root.get("reference_text");
    if !voice.speaker_embedding_only && text.and_then(Value::as_str).is_none_or(str::is_empty) {
        let message = "ICL voice cloning requires non-empty 'reference_text'";
        return bad_request("missing_reference_text", message);
    }
    if mistyped(root, "reference_text") {
        let message = "'reference_text' must be a string";
        return bad_request("invalid_parameter_type", message);
    }
    if let Err(error) = host.reference_audio(audio)? {
        return reject(400, "invalid_reference_audio", error);
    }
    voice.reference_text = member_str(root, "reference_text").as_bytes();
    Ok(())
}
