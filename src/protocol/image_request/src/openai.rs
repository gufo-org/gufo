//! `/v1/images/generations` and `/v1/images/edits`, in the check order of
//! `HandleImageApiRequest` in image_api.cpp. As in the other
//! OpenAI-compatible servers, unknown members are ignored.

use crate::fields::{Fields, Item};
use crate::{GufoImageOptions, Host, Loras, Outcome, Source, bad_request, loras, rejected, size};
use gufo_json::Value;

/// `kMaxImageSeed`: seeds are exact in a JSON double.
pub const MAX_SEED: u64 = (1 << 53) - 1;

/// The sizes of an edit's images, in order, and of its mask.
#[derive(Clone, Copy)]
pub struct Uploads<'a> {
    pub images: &'a [(i32, i32)],
    pub mask: Option<(i32, i32)>,
}

/// Decodes `fields`; `uploads` holds an edit's uploads, `None` for a
/// generation.
pub fn decode(
    fields: Fields<'_>,
    uploads: Option<Uploads<'_>>,
    loras: &Loras<'_>,
    options: &mut GufoImageOptions,
    host: &mut impl Host,
) -> Outcome<()> {
    if fields.find("prompt").is_none() {
        return bad_request("prompt is required");
    }
    if fields.find("model").is_some() && !host.serves_model(fields.text("model", b"")?)? {
        return rejected(404, &b"requested image model is not loaded"[..]);
    }
    if fields.text("response_format", b"b64_json")? != b"b64_json"
        || fields.text("output_format", b"png")? != b"png"
    {
        return bad_request("image output supports PNG with response_format b64_json");
    }
    if !matches!(fields.text("quality", b"auto")?, b"auto" | b"standard" | b"high") {
        return bad_request(
            "quality must be auto, standard or high; steps are checkpoint-specific",
        );
    }
    if !matches!(fields.find("stream"), None | Some(Item::Json(Value::Bool(false)))) {
        return bad_request("streaming image responses are unsupported");
    }
    fields.text("user", b"")?;
    // ext::ImageBackground.
    options.background = match fields.text("background", b"auto")? {
        b"auto" => 0,
        b"opaque" => 1,
        b"transparent" => 2,
        _ => return bad_request("background must be auto, opaque or transparent"),
    };
    let prompt = fields.text("prompt", b"")?;
    let negative_prompt = fields.text("negative_prompt", b"")?;
    let message = "guidance_scale must be a number from 0 to 100";
    if let Some(scale) = fields.real("guidance_scale", 0.0, 100.0, message)? {
        options.guidance_scale = scale;
        options.has_guidance = 1;
    }
    let message = "strength must be a number from 0.01 to 1";
    options.strength = fields.real("strength", 0.01, 1.0, message)?.unwrap_or(1.0);
    let (mut init, mut references) = (None, uploads.map_or(&[][..], |uploads| uploads.images));
    match uploads {
        // Base64 or a data URL; URLs are never fetched.
        None => {
            if let Some(image) = fields.find("image") {
                let Item::Json(Value::String(text)) = image else {
                    return bad_request("image must be base64 or a data URL");
                };
                let Some(size) = host.load_image(Source::Inline, text.as_bytes())? else {
                    return bad_request("image must be base64 or a data URL");
                };
                init = Some(size);
            }
        }
        // Below full strength or with a mask, the first upload is the start
        // image; any further images stay references.
        Some(uploads) if options.strength < 1.0 || uploads.mask.is_some() => {
            init = uploads.images.first().copied();
            references = &uploads.images[1..];
            options.init_from_upload = 1;
        }
        Some(_) => {}
    }
    let canvas = fields.text("size", b"auto")?;
    if canvas != b"auto" {
        (options.width, options.height) = size::parse(canvas)?;
    } else if let Some((width, height)) = init {
        (options.width, options.height) = (size::grid(width), size::grid(height));
    } else if let Some(&(width, height)) = references.last() {
        (options.width, options.height) = size::reference(width, height);
    }
    // Omitted steps keep zero so the runner applies its checkpoint default.
    options.steps = fields.whole("steps", 2, 100)?.map_or(0, |steps| steps as i32);
    match fields.whole("seed", 0, MAX_SEED)? {
        Some(seed) => options.seed = seed,
        None => options.random_seed = 1,
    }
    let mut chosen = Vec::new();
    options.default_loras = u8::from(loras::openai(fields, loras, &mut chosen)?);
    options.count = fields.whole("n", 1, 10)?.map_or(1, |count| count as usize);
    host.accept(prompt, negative_prompt, &chosen)
}
