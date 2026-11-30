//! The members after the inputs: output format, normalization, dimensions,
//! user, prompt name, video options, truncation and processor options.

use crate::error::{Outcome, bad_request};
use crate::{GufoEmbeddingOptions, Host};
use gufo_json::Value;
use gufo_json::access::{as_double, as_size, non_null};

const DIMENSIONS: [usize; 4] = [128, 256, 512, 768];
/// The image budgets a frame or image accepts.
const SOFT_TOKENS: [usize; 5] = [70, 140, 280, 560, 1120];

fn invalid<T>(message: &str) -> Outcome<T> {
    bad_request("invalid_parameter_type", message)
}

/// `encoding_format`, `embd_normalize`, `dimensions` and `user`.
pub fn output(root: &Value, options: &mut GufoEmbeddingOptions) -> Outcome<()> {
    if let Some(format) = non_null(root, "encoding_format") {
        let format = match format {
            Value::String(format) if format == "float" || format == "base64" => format,
            _ => {
                return bad_request(
                    "invalid_encoding_format",
                    "'encoding_format' must be \"float\" or \"base64\"",
                );
            }
        };
        // As in llama.cpp, the native form validates it but returns floats.
        options.base64 = u8::from(options.native == 0 && format == "base64");
    }
    // llama.cpp's per-request normalization. EmbeddingGemma 2 vectors are
    // always L2-normalized, so only its default, 2 (Euclidean), is accepted.
    if let Some(normalize) = non_null(root, "embd_normalize") {
        // A non-number reads as 0.
        if as_double(normalize) != 2.0 {
            return bad_request(
                "unsupported_embd_normalize",
                "'embd_normalize' supports only 2 (Euclidean)",
            );
        }
    }
    if let Some(value) = non_null(root, "dimensions") {
        let dimensions = as_size(value);
        if !DIMENSIONS.contains(&dimensions) {
            return bad_request(
                "invalid_dimensions",
                "'dimensions' must be one of 128, 256, 512, or 768",
            );
        }
        options.dimensions = dimensions as u64;
    }
    if non_null(root, "user").is_some_and(|user| !matches!(user, Value::String(_))) {
        return invalid("'user' must be a string");
    }
    Ok(())
}

/// `prompt_name`, else the server default: the prompt's prefix and whether
/// the request named it, or `None` when no prompt applies.
pub fn prompt(
    root: &Value,
    default: &[u8],
    host: &mut impl Host,
) -> Outcome<Option<(Vec<u8>, bool)>> {
    let (name, requested) = match non_null(root, "prompt_name") {
        Some(Value::String(name)) => (name.as_bytes(), true),
        Some(_) => return invalid("'prompt_name' must be a string"),
        None => (default, false),
    };
    if name.is_empty() {
        return Ok(None);
    }
    match host.prompt(name)? {
        Some(prefix) => Ok(Some((prefix, requested))),
        None => bad_request(
            "invalid_prompt_name",
            format!("unknown prompt_name '{}'", String::from_utf8_lossy(name)),
        ),
    }
}

/// `video_options`, `truncate` and `mm_processor_kwargs`.
pub fn encoding(root: &Value, options: &mut GufoEmbeddingOptions) -> Outcome<()> {
    if let Some(video) = non_null(root, "video_options") {
        let Value::Object(video) = video else {
            return invalid("video_options must be an object");
        };
        let reject = |message: String| bad_request("invalid_video_options", message);
        // A non-number reads as 0, and `as_size` is nonzero only for a number
        // that spells it exactly, so each range check also checks the type.
        for (key, value) in video {
            match key.as_str() {
                "fps" => {
                    let fps = as_double(value);
                    if !fps.is_finite() || fps <= 0.0 || fps > 120.0 {
                        return reject("video fps must be in (0, 120]".into());
                    }
                    options.video_fps = fps;
                }
                "max_frames" => {
                    let frames = as_size(value);
                    if !(1..=32).contains(&frames) {
                        return reject("video max_frames must be an integer in [1, 32]".into());
                    }
                    options.video_max_frames = frames as u64;
                }
                "add_timestamps" => {
                    let Value::Bool(timestamps) = value else {
                        return reject("add_timestamps must be boolean".into());
                    };
                    options.video_timestamps = u8::from(*timestamps);
                }
                "overflow_strategy" => match value.as_str() {
                    Some(strategy @ ("uniform" | "truncate")) => {
                        options.video_truncate_overflow = u8::from(strategy == "truncate");
                    }
                    _ => {
                        return reject(
                            "video overflow_strategy must be uniform or truncate".into(),
                        );
                    }
                },
                "max_soft_tokens" => {
                    let budget = as_size(value);
                    if !SOFT_TOKENS.contains(&budget) {
                        return reject(
                            "video max_soft_tokens must be one of 70, 140, 280, 560, or 1120"
                                .into(),
                        );
                    }
                    options.video_max_soft_tokens = budget as u32;
                }
                _ => return reject(format!("unsupported video option: {key}")),
            }
        }
    }
    if let Some(truncate) = non_null(root, "truncate") {
        let Value::Bool(truncate) = truncate else {
            return invalid("'truncate' must be a boolean");
        };
        options.truncate = u8::from(*truncate);
    }
    // vLLM's per-request processor options. Only the image budget is supported.
    if let Some(kwargs) = non_null(root, "mm_processor_kwargs") {
        let Value::Object(kwargs) = kwargs else {
            return invalid("'mm_processor_kwargs' must be an object");
        };
        for (key, value) in kwargs {
            if key != "max_soft_tokens" {
                return bad_request(
                    "invalid_mm_processor_kwargs",
                    format!(
                        "unsupported mm_processor_kwargs key '{key}'; only 'max_soft_tokens' is \
                         supported"
                    ),
                );
            }
            let budget = as_size(value);
            if budget > crate::MAX_IMAGE_SOFT_TOKENS || !SOFT_TOKENS.contains(&budget) {
                return bad_request(
                    "invalid_mm_processor_kwargs",
                    "'max_soft_tokens' must be one of 70, 140, 280, 560, or 1120",
                );
            }
            options.image_soft_tokens = budget as u32;
        }
    }
    Ok(())
}
