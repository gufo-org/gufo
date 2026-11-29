//! The members after the voice: output format, speed, token budget, seed and
//! sampling.

use crate::{GufoSpeechOptions, MAX_NEW_TOKENS, Outcome, bad_request};
use gufo_json::Value;
use gufo_json::access::number;

/// `ReadUnsigned`: leaves `output` when absent, else a nonnegative integral
/// number up to `maximum`.
fn read_unsigned(root: &Value, name: &str, maximum: usize, output: &mut usize) -> bool {
    let Some(value) = root.get(name) else {
        return true;
    };
    let Some(number) = number(value) else {
        return false;
    };
    let valid =
        number.is_finite() && number >= 0.0 && number.floor() == number && number <= maximum as f64;
    if valid {
        *output = number as usize;
    }
    valid
}

/// `ReadFloat`: leaves `output` when absent, else the number as an `f32`,
/// which must be finite.
fn read_float(root: &Value, name: &str, output: &mut f32) -> bool {
    let Some(value) = root.get(name) else {
        return true;
    };
    let Some(number) = number(value) else {
        return false;
    };
    *output = number as f32;
    output.is_finite()
}

fn valid_sampling(options: &GufoSpeechOptions) -> bool {
    let temperature = |value: f32| value.is_finite() && value > 0.0;
    let top_p = |value: f32| value.is_finite() && value > 0.0 && value <= 1.0;
    temperature(options.temperature)
        && temperature(options.predictor_temperature)
        && temperature(options.repetition_penalty)
        && top_p(options.top_p)
        && top_p(options.predictor_top_p)
}

fn boolean(root: &Value, name: &str) -> Result<Option<bool>, ()> {
    root.get(name)
        .map(|value| value.as_bool().ok_or(()))
        .transpose()
}

pub fn read(root: &Value, options: &mut GufoSpeechOptions) -> Outcome<'static, ()> {
    let stream = root.get("stream_format");
    if stream.is_some_and(|stream| !matches!(stream.as_str(), Some("audio" | "sse"))) {
        let message = "'stream_format' must be 'audio' or 'sse'";
        return bad_request("invalid_stream_format", message);
    }
    let sse = stream.and_then(Value::as_str) == Some("sse");
    let format = root.get("response_format");
    let pcm = format.map_or(sse, |format| format.as_str() == Some("pcm"));
    if format.is_some_and(|format| !matches!(format.as_str(), Some("wav" | "pcm"))) {
        let message = "'response_format' must be 'wav' or 'pcm'";
        return bad_request("invalid_response_format", message);
    }
    if sse && !pcm {
        let message = "SSE audio requires response_format 'pcm'";
        return bad_request("invalid_response_format", message);
    }
    (options.sse, options.pcm) = (u8::from(sse), u8::from(pcm));
    let speed = root.get("speed");
    if speed.is_some_and(|speed| number(speed) != Some(1.0)) {
        let message = "Qwen3-TTS currently supports speed 1.0 only";
        return bad_request("invalid_speed", message);
    }
    let tokens = &mut options.max_new_tokens;
    if !read_unsigned(root, "max_new_tokens", MAX_NEW_TOKENS, tokens) || *tokens == 0 {
        let message = "'max_new_tokens' must be between 1 and 8192";
        return bad_request("invalid_max_new_tokens", message);
    }
    let uint32 = u32::MAX as usize;
    let mut seed = options.seed as usize;
    if !read_unsigned(root, "seed", uint32, &mut seed) {
        return bad_request("invalid_seed", "'seed' must be a uint32");
    }
    options.seed = seed as u32;
    let Ok(greedy) = boolean(root, "greedy") else {
        return bad_request("invalid_greedy", "'greedy' must be a boolean");
    };
    let sample = !greedy.unwrap_or(false);
    let Ok(predictor_sample) = boolean(root, "subtalker_dosample") else {
        return bad_request("invalid_sampling", "'subtalker_dosample' must be boolean");
    };
    options.sample = u8::from(sample);
    options.predictor_sample = u8::from(predictor_sample.unwrap_or(sample));
    let unsigned = |name, output: &mut usize| read_unsigned(root, name, uint32, output);
    let float = |name, output: &mut f32| read_float(root, name, output);
    let valid = unsigned("top_k", &mut options.top_k)
        && unsigned("subtalker_top_k", &mut options.predictor_top_k)
        && float("temperature", &mut options.temperature)
        && float("top_p", &mut options.top_p)
        && float("repetition_penalty", &mut options.repetition_penalty)
        && float("subtalker_temperature", &mut options.predictor_temperature)
        && float("subtalker_top_p", &mut options.predictor_top_p)
        && valid_sampling(options);
    if !valid {
        return bad_request("invalid_sampling", "invalid Qwen3-TTS sampling options");
    }
    Ok(())
}
