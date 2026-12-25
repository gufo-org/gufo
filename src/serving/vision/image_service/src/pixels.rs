//! Images as the caller keeps them, and what the service does to their
//! pixels.

use crate::{Failure, invalid};

/// 32 megapixels, for one image and for the references of a request together
/// (`core::kMaxImagePixels`).
pub const GUFO_IMAGE_SERVICE_MAX_PIXELS: u64 = 32 << 20;

/// An image or a mask that the caller keeps.
#[derive(Debug, Clone, Copy)]
pub struct Pixels<B> {
    pub width: i32,
    pub height: i32,
    /// RGBA, or one byte per pixel of a mask.
    pub bytes: B,
}

impl<B: AsRef<[u8]>> Pixels<B> {
    /// `width * height`, when both are positive.
    fn area(&self) -> Option<u64> {
        let side = |side: i32| u64::try_from(side).ok().filter(|&side| side > 0);
        Some(side(self.width)? * side(self.height)?)
    }

    /// The size of a complete RGBA image within the limit.
    pub fn check_rgba(&self) -> Result<u64, Failure> {
        match self.area() {
            Some(area)
                if area <= GUFO_IMAGE_SERVICE_MAX_PIXELS
                    && self.bytes.as_ref().len() as u64 == area * 4 =>
            {
                Ok(area)
            }
            _ => invalid("invalid RGBA image dimensions"),
        }
    }
}

/// The PNG of an RGBA image.
pub fn encode_png(image: &Pixels<&[u8]>) -> Result<Vec<u8>, Failure> {
    image.check_rgba()?;
    let (width, height) = (image.width.unsigned_abs(), image.height.unsigned_abs());
    gufo_png::encode_rgba8(image.bytes, width, height)
        .map_err(|_| Failure::Failed(b"cannot encode output PNG".to_vec()))
}

/// Puts the image on white.
pub fn flatten(rgba: &mut [u8]) {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        let alpha = u16::from(pixel[3]);
        let white = 255 * (255 - alpha) + 127;
        for color in &mut pixel[..3] {
            // At most 255 * 255 + 127, and the quotient at most 255.
            *color = ((u16::from(*color) * alpha + white) / 255) as u8;
        }
        pixel[3] = 255;
    }
}

/// Fills `mask` with the pixels of `rgba` to repaint. An `OpenAI` mask
/// repaints transparent pixels (`alpha`); an A1111 mask repaints white ones,
/// by Pillow's integer luma (mode "L").
pub fn write_mask(rgba: &[u8], alpha: bool, mask: &mut [u8]) {
    let pixels = rgba.as_chunks::<4>().0;
    if alpha {
        for (value, pixel) in mask.iter_mut().zip(pixels) {
            *value = 255 - pixel[3];
        }
    } else {
        for (value, &[r, g, b, _]) in mask.iter_mut().zip(pixels) {
            let luma = u32::from(r) * 19595 + u32::from(g) * 38470 + u32::from(b) * 7471;
            // The weights add up to 65536, so this is at most 255.
            *value = ((luma + 0x8000) >> 16) as u8;
        }
    }
}
