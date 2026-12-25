//! What a client asks for, and the bounds every image API applies to it.

use crate::pixels::{GUFO_IMAGE_SERVICE_MAX_PIXELS, Pixels};
use crate::{Failure, invalid};

const MAX_TEXT_BYTES: usize = 64 << 10;
const MAX_SIDE: i32 = 4096;
/// 4.5 megapixels admits every Qwen-Image-2.1 recommended size; the largest,
/// 2400 x 1792, is 4.1 (#1324).
const MAX_OUTPUT_PIXELS: i64 = 4_718_592;
const MAX_REFERENCES: usize = 10;
const MAX_ADAPTERS: usize = 16;

/// `ext::ImageBackground`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Background {
    Auto,
    Opaque,
    Transparent,
}

/// An adapter to apply, by name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lora<'a> {
    pub name: &'a [u8],
    pub scale: f32,
}

/// An `ext::ImageRequest`, borrowed from the caller.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    pub prompt: &'a [u8],
    pub negative_prompt: &'a [u8],
    pub width: i32,
    pub height: i32,
    /// 0 selects the checkpoint's default.
    pub steps: i32,
    pub seed: u64,
    pub background: Background,
    pub strength: f64,
    pub guidance_scale: Option<f32>,
    pub images: Vec<Pixels<&'a [u8]>>,
    pub init_image: Option<Pixels<&'a [u8]>>,
    pub mask: Option<Pixels<&'a [u8]>>,
    pub loras: Vec<Lora<'a>>,
}

/// The bounds every API applies before what the model and its provider
/// check.
pub fn check(request: &Request<'_>) -> Result<(), Failure> {
    if request.prompt.len() > MAX_TEXT_BYTES {
        return invalid("image prompt exceeds 64 KiB");
    }
    let side = |side: i32| (32..=MAX_SIDE).contains(&side) && side % 32 == 0;
    if !side(request.width)
        || !side(request.height)
        || i64::from(request.width) * i64::from(request.height) > MAX_OUTPUT_PIXELS
    {
        return invalid(
            "image size must be multiples of 32, at most 4096 per side and 4.5 megapixels",
        );
    }
    if request.steps != 0 && !(2..=100).contains(&request.steps) {
        return invalid("image steps must be between 2 and 100");
    }
    check_references(&request.images)?;
    if request.negative_prompt.len() > MAX_TEXT_BYTES {
        return invalid("negative_prompt exceeds 64 KiB");
    }
    // Written so that NaN fails.
    if request.guidance_scale.is_some_and(|scale| !(0.0..=100.0).contains(&scale)) {
        return invalid("guidance_scale must be from 0 to 100");
    }
    if !(0.01..=1.0).contains(&request.strength) {
        return invalid("strength must be from 0.01 to 1");
    }
    if request.strength < 1.0 && request.init_image.is_none() {
        return invalid("strength below 1 requires an input image");
    }
    if let Some(image) = &request.init_image {
        image.check_rgba()?;
    }
    if let Some(mask) = &request.mask {
        check_mask(mask, request.init_image.as_ref())?;
    }
    check_loras(&request.loras)
}

fn check_references(images: &[Pixels<&[u8]>]) -> Result<(), Failure> {
    if images.len() > MAX_REFERENCES {
        return invalid("image edits accept at most 10 reference images");
    }
    let mut pixels = 0;
    for image in images {
        pixels += image.check_rgba()?;
    }
    if pixels > GUFO_IMAGE_SERVICE_MAX_PIXELS {
        return invalid("reference images exceed 32 megapixels combined");
    }
    Ok(())
}

fn check_mask(mask: &Pixels<&[u8]>, start: Option<&Pixels<&[u8]>>) -> Result<(), Failure> {
    let Some(start) = start else {
        return invalid("mask requires a start image");
    };
    // The start image is complete, so its RGBA bytes tell its area.
    if (mask.width, mask.height) != (start.width, start.height)
        || mask.bytes.len() != start.bytes.len() / 4
    {
        return invalid(format!(
            "mask must have the start image's size ({}x{})",
            start.width, start.height
        ));
    }
    // Whole blocks: the compiler reads a block's bytes many at a time.
    let blank = |block: &[u8]| block.iter().fold(0, |any, &value| any | value) == 0;
    if mask.bytes.chunks(4096).all(blank) {
        return invalid(
            "mask selects no pixels to repaint (transparent pixels on /v1/images/edits; white \
             pixels on img2img, black with inpainting_mask_invert)",
        );
    }
    Ok(())
}

/// The adapters of a request, or the defaults of a server.
pub(crate) fn check_loras(loras: &[Lora<'_>]) -> Result<(), Failure> {
    if loras.len() > MAX_ADAPTERS {
        return invalid("image requests apply at most 16 LoRAs");
    }
    for (index, lora) in loras.iter().enumerate() {
        if lora.name.is_empty() {
            return invalid("LoRA name must not be empty");
        }
        if loras[..index].iter().any(|earlier| earlier.name == lora.name) {
            return invalid([b"duplicate LoRA ", lora.name].concat());
        }
        if !(-10.0..=10.0).contains(&lora.scale) {
            return invalid("LoRA scale must be finite and at most 10 in magnitude");
        }
    }
    Ok(())
}
