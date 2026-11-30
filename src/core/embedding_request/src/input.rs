//! The `input` (or `content`) items: strings, llama.cpp prompt objects and
//! typed content parts, kept as parts borrowed from the parsed body until the
//! whole request is accepted.

use crate::fields::{Outcome, bad_request};
use crate::{GufoEmbeddingPart, Host, MAX_AUDIO, MAX_IMAGES, MAX_VIDEOS};
use gufo_json::{Object, Value};

/// llama.cpp's default multimodal marker in a `prompt_string`. Its server can
/// randomize the marker and report it in /props; clients that cannot read
/// /props, as here, fall back to this one.
pub const MEDIA_MARKER: &str = "<__media__>";
pub const MAX_INPUTS: usize = 2048;

/// The accepted inputs, as parts borrowed from the body.
#[derive(Debug, Default)]
pub struct Draft<'a> {
    parts: Vec<(GufoEmbeddingPart, &'a str)>,
    /// Where each input's parts end in `parts`.
    ends: Vec<usize>,
    images: usize,
    audio: usize,
    videos: usize,
}

/// Counts one more media part against `limit`; `media` names them.
fn count(counter: &mut usize, limit: usize, code: &'static str, media: &str) -> Outcome<()> {
    *counter += 1;
    if *counter > limit {
        return bad_request(
            code,
            format!("embedding requests accept at most {limit} {media}"),
        );
    }
    Ok(())
}

fn invalid<T>(message: &str) -> Outcome<T> {
    bad_request("invalid_parameter_type", message)
}

impl<'a> Draft<'a> {
    /// Reads `input`, the request's `input` or `content` member.
    pub fn read(input: &'a Value, native: bool) -> Outcome<Self> {
        let mut draft = Self::default();
        // llama.cpp also takes one bare prompt or content object.
        if matches!(input, Value::String(_)) || (native && matches!(input, Value::Object(_))) {
            draft.ends.try_reserve_exact(1)?;
            draft.item(input, native)?;
        } else if let Value::Array(items) = input {
            if items.is_empty() {
                return bad_request("empty_input", "'input' must not be an empty array");
            }
            if items.len() > MAX_INPUTS {
                return bad_request(
                    "too_many_inputs",
                    format!("'input' accepts at most {MAX_INPUTS} items"),
                );
            }
            draft.ends.try_reserve_exact(items.len())?;
            for item in items {
                draft.item(item, native)?;
            }
        } else {
            return invalid("'input' must be a string or an array of strings or content objects");
        }
        Ok(draft)
    }

    fn part(&mut self, kind: GufoEmbeddingPart, value: &'a str) -> Outcome<()> {
        self.parts.try_reserve(1)?;
        self.parts.push((kind, value));
        Ok(())
    }

    /// The parts of the input being read.
    fn current(&self) -> &[(GufoEmbeddingPart, &'a str)] {
        &self.parts[self.ends.last().copied().unwrap_or(0)..]
    }

    fn item(&mut self, item: &'a Value, native: bool) -> Outcome<()> {
        match item {
            Value::String(value) => {
                if value.is_empty() {
                    return bad_request("empty_input", "'input' must not contain empty strings");
                }
                self.part(GufoEmbeddingPart::Text, value)?;
            }
            Value::Object(object) if native && object.get("prompt_string").is_some() => {
                self.prompt(object)?;
            }
            Value::Object(object) => self.typed(object)?,
            Value::Number(_) | Value::Array(_) => {
                return bad_request(
                    "unsupported_input",
                    "token-array input is not supported; send strings",
                );
            }
            _ => return invalid("'input' items must be strings or content objects"),
        }
        // `ends` was reserved for every item.
        self.ends.push(self.parts.len());
        Ok(())
    }

    /// llama.cpp's multimodal prompt: each marker in the string stands for
    /// the next base64 file in `multimodal_data`.
    fn prompt(&mut self, item: &'a Object) -> Outcome<()> {
        let prompt = item.get("prompt_string");
        let data = item.get("multimodal_data");
        let (Some(Value::String(prompt)), true, None | Some(Value::Array(_))) =
            (prompt, item.len() == 1 + usize::from(data.is_some()), data)
        else {
            return invalid(
                "prompt objects take a 'prompt_string' string and an optional \
                 'multimodal_data' array",
            );
        };
        let files = data.and_then(Value::as_array).unwrap_or(&[]);
        let markers = prompt.matches(MEDIA_MARKER).count();
        if markers != files.len() {
            return bad_request(
                "invalid_multimodal_data",
                format!(
                    "'prompt_string' has {markers} media markers ({MEDIA_MARKER}) but \
                     'multimodal_data' has {} items",
                    files.len()
                ),
            );
        }
        let start = self.parts.len();
        for (index, segment) in prompt.split(MEDIA_MARKER).enumerate() {
            if !segment.is_empty() {
                self.part(GufoEmbeddingPart::Text, segment)?;
            }
            let Some(file) = files.get(index) else {
                break;
            };
            let file = match file {
                Value::String(file) if !file.is_empty() => file,
                _ => return invalid("'multimodal_data' items must be base64 strings"),
            };
            if looks_like_audio(file) {
                count(&mut self.audio, MAX_AUDIO, "too_many_audio", "audio clips")?;
                // The audio reader takes raw base64; the decoder checks the bytes.
                self.part(GufoEmbeddingPart::Audio, file)?;
            } else {
                count(&mut self.images, MAX_IMAGES, "too_many_images", "images")?;
                // The image reader identifies PNG, JPEG and WebP by their bytes.
                self.part(GufoEmbeddingPart::JpegBase64, file)?;
            }
        }
        if self.parts.len() == start {
            return bad_request("empty_input", "'prompt_string' must not be empty");
        }
        Ok(())
    }

    /// `{"content": [parts]}`.
    fn typed(&mut self, item: &'a Object) -> Outcome<()> {
        let content = match item.get("content") {
            Some(Value::Array(content)) if item.len() == 1 => content,
            _ => return invalid("typed input requires a 'content' array"),
        };
        if content.is_empty() {
            return bad_request("empty_input", "'content' must not be empty");
        }
        for part in content {
            let Value::Object(part) = part else {
                return invalid("content parts must be objects");
            };
            self.typed_part(part)?;
        }
        if self.current().iter().all(|(_, value)| value.is_empty()) {
            return bad_request("empty_input", "'content' must contain text or an image");
        }
        Ok(())
    }

    fn typed_part(&mut self, part: &'a Object) -> Outcome<()> {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        let pair = part.len() == 2;
        match kind {
            "text" => match part.get("text") {
                Some(Value::String(value)) if pair => self.part(GufoEmbeddingPart::Text, value),
                _ => invalid("text parts require a 'text' string"),
            },
            "image_url" => {
                let url = match part.get("image_url") {
                    Some(Value::Object(image)) if pair && image.len() == 1 => image.get("url"),
                    _ => None,
                };
                let Some(url) = url.and_then(Value::as_str).filter(|url| !url.is_empty()) else {
                    return invalid("image parts require 'image_url': {'url': '...'}");
                };
                count(&mut self.images, MAX_IMAGES, "too_many_images", "images")?;
                self.part(GufoEmbeddingPart::Image, url)
            }
            "input_video" => {
                let source = match part.get("input_video") {
                    Some(Value::Object(video)) if pair => media_source(
                        video,
                        &["data", "url"],
                        "input_video accepts string data and url fields",
                        "input_video requires nonempty data or url",
                    )?,
                    _ => return invalid("video parts require an 'input_video' object"),
                };
                count(&mut self.videos, MAX_VIDEOS, "too_many_videos", "videos")?;
                self.part(GufoEmbeddingPart::Video, source)
            }
            "input_audio" => {
                // Match llama.cpp: data takes precedence; format is ignored and
                // the actual container is detected from its bytes.
                let source = match part.get("input_audio") {
                    Some(Value::Object(audio)) if pair => media_source(
                        audio,
                        &["data", "url", "format"],
                        "input_audio accepts string data, url and format fields",
                        "input_audio requires nonempty data or url",
                    )?,
                    _ => return invalid("audio parts require an 'input_audio' object"),
                };
                count(&mut self.audio, MAX_AUDIO, "too_many_audio", "audio clips")?;
                self.part(GufoEmbeddingPart::Audio, source)
            }
            _ => bad_request(
                "unsupported_input",
                format!("unsupported embedding content type: {kind}"),
            ),
        }
    }

    /// Emits the inputs. `prefix` is the prompt's prefix and whether the
    /// request named it: a requested prompt applies to every input, as in
    /// sentence-transformers; the server default skips inputs without text.
    pub fn emit(&self, prefix: Option<&(Vec<u8>, bool)>, host: &mut impl Host) -> Outcome<()> {
        let mut start = 0;
        for &end in &self.ends {
            let parts = &self.parts[start..end];
            start = end;
            host.input()?;
            if let Some((prefix, requested)) = prefix {
                let has_text = parts
                    .iter()
                    .any(|(kind, value)| *kind == GufoEmbeddingPart::Text && !value.is_empty());
                if *requested || has_text {
                    host.part(GufoEmbeddingPart::Text, prefix)?;
                }
            }
            for (kind, value) in parts {
                host.part(*kind, value.as_bytes())?;
            }
        }
        Ok(())
    }
}

/// An `input_video` or `input_audio` object's source: `data`, else `url`.
fn media_source<'a>(
    media: &'a Object,
    keys: &[&str],
    fields: &str,
    missing: &str,
) -> Outcome<&'a str> {
    for (key, value) in media {
        if !keys.contains(&key.as_str()) || !matches!(value, Value::String(_)) {
            return invalid(fields);
        }
    }
    let source = media.get("data").or_else(|| media.get("url"));
    match source.and_then(Value::as_str) {
        Some(source) if !source.is_empty() => Ok(source),
        _ => invalid(missing),
    }
}

/// Whether a base64 `multimodal_data` file looks like audio, as llama.cpp's
/// mtmd helper decides (`is_audio_file`): WAV, MP3 (an ID3 tag or an MPEG
/// sync word) or FLAC. Ogg, which Gufo's audio decoder also reads, is sniffed
/// too. Anything else, including undecodable base64, goes to the image reader.
pub fn looks_like_audio(base64: &str) -> bool {
    fn digit(byte: u8) -> Option<u32> {
        Some(u32::from(match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let Some(digits) = base64.as_bytes().get(..16) else {
        return false;
    };
    let mut head = [0u8; 12];
    for (group, out) in digits.chunks_exact(4).zip(head.chunks_exact_mut(3)) {
        let mut bits = 0u32;
        for &byte in group {
            let Some(digit) = digit(byte) else {
                return false;
            };
            bits = (bits << 6) | digit;
        }
        out.copy_from_slice(&bits.to_be_bytes()[1..]);
    }
    let starts = |offset: usize, magic: &[u8]| head[offset..].starts_with(magic);
    (starts(0, b"RIFF") && starts(8, b"WAVE"))
        || starts(0, b"ID3")
        || (head[0] == 0xFF && (head[1] & 0xE0) == 0xE0)
        || starts(0, b"fLaC")
        || starts(0, b"OggS")
}
