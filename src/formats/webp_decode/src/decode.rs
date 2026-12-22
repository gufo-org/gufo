//! Decodes WebP bytes to packed RGB8. Alpha is dropped without compositing,
//! matching the core image decoder's existing contract.

use std::io::Cursor;

use image_webp::WebPDecoder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Internal,
}

/// A WebP whose RIFF header and dimensions have been read. A malformed
/// container can still fail when the pixel data is decoded.
pub struct Webp<'a> {
    decoder: Option<WebPDecoder<Cursor<&'a [u8]>>>,
    width: u32,
    height: u32,
}

fn read_u24(bytes: &[u8]) -> u32 {
    u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16)
}

/// Reads only the RIFF and image headers, matching the dimension information
/// available from libwebp's WebPGetInfo before full container validation.
fn header_dimensions(bytes: &[u8]) -> Result<(u32, u32), Error> {
    if bytes.len() < 20 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err(Error::Invalid);
    }
    let chunk_size = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let end = 20usize.checked_add(chunk_size).ok_or(Error::Invalid)?;
    let data = bytes.get(20..end).ok_or(Error::Invalid)?;
    match &bytes[12..16] {
        b"VP8 " => {
            if data.len() < 10 || data[0] & 1 != 0 || data[3..6] != [0x9d, 0x01, 0x2a] {
                return Err(Error::Invalid);
            }
            let width = u32::from(u16::from_le_bytes([data[6], data[7]])) & 0x3fff;
            let height = u32::from(u16::from_le_bytes([data[8], data[9]])) & 0x3fff;
            if width == 0 || height == 0 {
                return Err(Error::Invalid);
            }
            Ok((width, height))
        }
        b"VP8L" => {
            if data.len() < 5 || data[0] != 0x2f {
                return Err(Error::Invalid);
            }
            let header = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
            if header >> 29 != 0 {
                return Err(Error::Invalid);
            }
            Ok(((1 + header) & 0x3fff, (1 + (header >> 14)) & 0x3fff))
        }
        b"VP8X" => {
            if data.len() < 10 {
                return Err(Error::Invalid);
            }
            Ok((1 + read_u24(&data[4..7]), 1 + read_u24(&data[7..10])))
        }
        _ => Err(Error::Invalid),
    }
}

pub fn open(bytes: &[u8]) -> Result<Webp<'_>, Error> {
    match WebPDecoder::new(Cursor::new(bytes)) {
        Ok(decoder) => {
            let (width, height) = decoder.dimensions();
            Ok(Webp { decoder: Some(decoder), width, height })
        }
        Err(_) => {
            // WebPGetInfo could report dimensions before a malformed animation
            // was rejected. Preserve that ordering for the C++ pixel-limit check.
            let (width, height) = header_dimensions(bytes)?;
            Ok(Webp { decoder: None, width, height })
        }
    }
}

impl Webp<'_> {
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Decodes into packed RGB8, discarding alpha rather than blending it.
    pub fn decode_rgb8(mut self, rgb: &mut [u8]) -> Result<(), Error> {
        let pixels =
            (self.width as usize).checked_mul(self.height as usize).ok_or(Error::Internal)?;
        let rgb_len = pixels.checked_mul(3).ok_or(Error::Internal)?;
        if rgb_len != rgb.len() {
            return Err(Error::Internal);
        }
        let mut decoder = self.decoder.take().ok_or(Error::Invalid)?;
        if decoder.is_animated() {
            return Err(Error::Invalid);
        }
        let output_len = decoder.output_buffer_size().ok_or(Error::Internal)?;
        if decoder.has_alpha() {
            let rgba_len = pixels.checked_mul(4).ok_or(Error::Internal)?;
            if output_len != rgba_len {
                return Err(Error::Internal);
            }
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(rgba_len).map_err(|_| Error::Internal)?;
            rgba.resize(rgba_len, 0);
            decoder.read_image(&mut rgba).map_err(|_| Error::Invalid)?;
            for (source, destination) in
                rgba.as_chunks::<4>().0.iter().zip(rgb.as_chunks_mut::<3>().0.iter_mut())
            {
                destination.copy_from_slice(&source[..3]);
            }
        } else {
            if output_len != rgb_len {
                return Err(Error::Internal);
            }
            decoder.read_image(rgb).map_err(|_| Error::Invalid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use image_webp::{ColorType, WebPEncoder};

    use super::{Error, open};

    fn encode_rgb(rgba: &[u8], width: u32, height: u32, color: ColorType) -> Vec<u8> {
        let mut bytes = Vec::new();
        WebPEncoder::new(&mut bytes).encode(rgba, width, height, color).unwrap();
        bytes
    }

    #[test]
    fn decodes_rgb_and_drops_alpha() {
        let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90];
        let encoded = encode_rgb(&rgb, 3, 2, ColorType::Rgb8);
        let webp = open(&encoded).unwrap();
        assert_eq!(webp.size(), (3, 2));
        let mut decoded = [0; 18];
        webp.decode_rgb8(&mut decoded).unwrap();
        assert_eq!(decoded, rgb);

        let mut rgba = Vec::new();
        for pixel in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(pixel);
            rgba.push(128);
        }
        let encoded = encode_rgb(&rgba, 3, 2, ColorType::Rgba8);
        let webp = open(&encoded).unwrap();
        let mut decoded = [0; 18];
        webp.decode_rgb8(&mut decoded).unwrap();
        assert_eq!(decoded, rgb);
    }

    #[test]
    fn rejects_invalid_webp() {
        assert!(matches!(open(b"not a WebP"), Err(Error::Invalid)));
    }
}
