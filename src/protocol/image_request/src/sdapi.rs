//! `/sdapi/v1/txt2img` and `img2img`, in the check order of `Generate` and
//! `Parse` in sdapi.cpp (stable-diffusion.cpp's
//! `build_sdapi_img_gen_request`). A1111 clients send null for "default", so
//! null counts as absent.

use crate::{
    GufoImageOptions, Host, Loras, Outcome, Source, bad_request, form, loras, named, parse_json,
    size,
};
use gufo_json::Value;
use gufo_json::access::{non_null, number};

/// The OpenAI route's `n` cap; stable-diffusion.cpp has none.
const MAX_BATCH_SIZE: i64 = 10;
const MAX_SEED: i64 = (1 << 53) - 1;

/// `Text`: the string, or "" when absent.
pub fn text<'a>(body: &'a Value, name: &str) -> Outcome<&'a str> {
    match non_null(body, name) {
        None => Ok(""),
        Some(Value::String(text)) => Ok(text),
        Some(_) => named(format!("{name} must be a string")),
    }
}

/// `Real`.
pub fn real(body: &Value, name: &str) -> Outcome<Option<f64>> {
    match non_null(body, name).map(number) {
        None => Ok(None),
        Some(Some(value)) if value.is_finite() => Ok(Some(value)),
        Some(_) => named(format!("{name} must be a number")),
    }
}

/// `Integer`: a whole number in `[low, high]`.
fn integer(body: &Value, name: &str, low: i64, high: i64) -> Outcome<Option<i64>> {
    let Some(value) = real(body, name)? else {
        return Ok(None);
    };
    if value.floor() != value || value < low as f64 || value > high as f64 {
        return named(format!("{name} must be an integer from {low} to {high}"));
    }
    Ok(Some(value as i64))
}

pub fn decode(
    body: &[u8],
    img2img: bool,
    loras: &Loras<'_>,
    options: &mut GufoImageOptions,
    host: &mut impl Host,
) -> Outcome<()> {
    if body.is_empty() {
        return bad_request("empty body");
    }
    let root = parse_json(body, "invalid JSON: ")?;
    if !matches!(root, Value::Object(_)) {
        return bad_request("request body must be a JSON object");
    }
    let prompt = text(&root, "prompt")?;
    if prompt.is_empty() {
        return bad_request("prompt required");
    }
    let negative_prompt = text(&root, "negative_prompt")?;
    if let Some(scale) = real(&root, "cfg_scale")? {
        if !(0.0..=100.0).contains(&scale) {
            return bad_request("cfg_scale must be from 0 to 100");
        }
        options.guidance_scale = scale;
        options.has_guidance = 1;
    }
    // Omitted steps keep zero so the runner applies its checkpoint default.
    options.steps = integer(&root, "steps", 2, 100)?.map_or(0, |steps| steps as i32);
    // Any negative seed is random, as -1 is in A1111.
    match integer(&root, "seed", -MAX_SEED, MAX_SEED)? {
        Some(seed) if seed >= 0 => options.seed = seed as u64,
        _ => options.random_seed = 1,
    }
    options.count = integer(&root, "batch_size", 1, MAX_BATCH_SIZE)?.map_or(1, |n| n as usize);
    let mut sides = [None, None];
    for (side, name) in sides.iter_mut().zip(["width", "height"]) {
        if real(&root, name)?.is_some_and(|value| value <= 0.0) {
            return bad_request("width and height must be positive");
        }
        *side = integer(&root, name, 1, 65536)?.map(|value| value as i32);
    }
    let mut chosen = Vec::new();
    options.default_loras = u8::from(loras::sdapi(&root, loras, &mut chosen)?);
    if img2img {
        let images = non_null(&root, "init_images").and_then(Value::as_array);
        let Some(first) = images.and_then(<[Value]>::first) else {
            return bad_request("init_images required");
        };
        // Only the first entry is used, as in stable-diffusion.cpp.
        let message = "init_images entries must be base64 images or data URLs";
        let Value::String(image) = first else {
            return bad_request(message);
        };
        let Some((width, height)) = host.load_image(Source::Inline, image.as_bytes())? else {
            return bad_request(message);
        };
        // A1111 inpainting: white repaints; the invert flag swaps the sides.
        if let Some(mask) = non_null(&root, "mask") {
            let message = "mask must be a base64 image or data URL";
            let Value::String(mask) = mask else {
                return bad_request(message);
            };
            let Some((mask_width, mask_height)) =
                host.load_image(Source::MaskInline, mask.as_bytes())?
            else {
                return bad_request(message);
            };
            // The start image and its mask share the uploads' pixel budget.
            let area = |w: i32, h: i32| (w as usize).saturating_mul(h as usize);
            let pixels = area(width, height).saturating_add(area(mask_width, mask_height));
            if pixels > form::MAX_PIXELS {
                return bad_request("image inputs exceed 32 megapixels combined");
            }
            let invert = integer(&root, "inpainting_mask_invert", 0, 1)?;
            options.mask_invert = u8::from(invert == Some(1));
        }
        // Omitted or negative values use sd.cpp's and A1111's 0.75; the
        // pipeline needs at least 0.01.
        options.strength = match real(&root, "denoising_strength")? {
            Some(strength) if strength >= 0.0 => strength.clamp(0.01, 1.0),
            _ => 0.75,
        };
        // A single given side keeps the init image's aspect ratio.
        (options.width, options.height) = match sides {
            [Some(w), Some(h)] => (w, h),
            [Some(w), None] => (w, size::other(w, width, height)),
            [None, Some(h)] => (size::other(h, height, width), h),
            [None, None] => size::init_canvas(width, height),
        };
    } else {
        options.width = sides[0].unwrap_or(options.width);
        options.height = sides[1].unwrap_or(options.height);
    }
    host.accept(prompt.as_bytes(), negative_prompt.as_bytes(), &chosen)
}
