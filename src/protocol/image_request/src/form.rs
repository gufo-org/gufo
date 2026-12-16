//! The `/v1/images/edits` multipart form: uploads are loaded as they arrive,
//! other fields are kept as bytes or parsed as JSON, in the order and with
//! the limits of `Multipart` in src/serving/api/image_api.cpp.

use crate::{Failure, Host, Outcome, Source, bad_request, bad_request_with, concat, parse_json};
use gufo_http::multipart::{self, Field, Limits};
use gufo_json::Value;

const MAX_FIELDS: usize = 32;
const MAX_IMAGES: usize = 10;
/// `core::kMaxEncodedImageBytes`, for all uploads together.
const MAX_IMAGE_BYTES: usize = 20 << 20;
/// `core::kMaxImagePixels`, for all uploads together.
pub(crate) const MAX_PIXELS: usize = 32 << 20;
const MAX_FIELD_BYTES: usize = 64 << 10;
/// Fields whose text is JSON.
const JSON_FIELDS: [&[u8]; 7] =
    [b"n", b"seed", b"steps", b"stream", b"loras", b"guidance_scale", b"strength"];

pub enum Entry {
    Json(Value),
    Bytes(Vec<u8>),
}

#[derive(Default)]
pub struct Form {
    pub fields: Vec<(Vec<u8>, Entry)>,
    /// The width and height of each upload, in order.
    pub uploads: Vec<(i32, i32)>,
    /// The width and height of the mask upload.
    pub mask: Option<(i32, i32)>,
    image_bytes: usize,
    pixels: usize,
}

impl Form {
    fn take(&mut self, field: Field<'_, '_>, host: &mut impl Host) -> Outcome<()> {
        let (name, data) = (field.name, field.content);
        if name == b"image" || name == b"image[]" {
            if self.uploads.len() == MAX_IMAGES || data.len() > MAX_IMAGE_BYTES - self.image_bytes {
                return bad_request("image inputs exceed 10 images or 20 MiB");
            }
            self.image_bytes += data.len();
            let Some((width, height)) = host.load_image(Source::Upload, data)? else {
                return Err(Failure::Internal);
            };
            self.uploads.try_reserve(1).map_err(|_| Failure::NoMemory)?;
            self.uploads.push((width, height));
            // Decoded images have positive sides.
            let area = (width as usize).saturating_mul(height as usize);
            self.pixels = self.pixels.saturating_add(area);
            if self.pixels > MAX_PIXELS {
                return bad_request("reference images exceed 32 megapixels combined");
            }
            return Ok(());
        }
        if name == b"mask" {
            if self.mask.is_some() {
                return bad_request("duplicate field mask");
            }
            // The mask counts toward the upload bytes and pixels, not the images.
            if data.len() > MAX_IMAGE_BYTES - self.image_bytes {
                return bad_request("image inputs exceed 10 images or 20 MiB");
            }
            self.image_bytes += data.len();
            let Some((width, height)) = host.load_image(Source::MaskUpload, data)? else {
                return Err(Failure::Internal);
            };
            self.mask = Some((width, height));
            let area = (width as usize).saturating_mul(height as usize);
            self.pixels = self.pixels.saturating_add(area);
            if self.pixels > MAX_PIXELS {
                return bad_request("image inputs exceed 32 megapixels combined");
            }
            return Ok(());
        }
        if self.fields.iter().any(|(key, _)| key == name) {
            return bad_request_with("duplicate field ", name);
        }
        if data.len() > MAX_FIELD_BYTES {
            return bad_request("multipart field too large");
        }
        let entry = if JSON_FIELDS.contains(&name) {
            Entry::Json(parse_json(data, "")?)
        } else {
            Entry::Bytes(concat(&[data])?)
        };
        let name = concat(&[name])?;
        self.fields.try_reserve(1).map_err(|_| Failure::NoMemory)?;
        self.fields.push((name, entry));
        Ok(())
    }
}

/// Reads the form, loading each upload through `host`.
pub fn read(content_type: &[u8], body: &[u8], host: &mut impl Host) -> Outcome<Form> {
    let mut form = Form::default();
    let mut failure = None;
    let limits = Limits { max_fields: MAX_FIELDS, unique_names: false };
    let result = multipart::parse(content_type, body, limits, &mut |field| {
        let taken = form.take(field, host);
        taken.map_err(|error| failure = Some(error)).is_ok()
    });
    if let Some(failure) = failure {
        return Err(failure);
    }
    let message = match result {
        Ok(()) if form.uploads.is_empty() => "image edit requires an image",
        Ok(()) => return Ok(form),
        Err(multipart::Failure::NotFormData) => "image edits require multipart/form-data",
        Err(multipart::Failure::Boundary) => "invalid multipart boundary",
        Err(multipart::Failure::TooManyFields) => "too many multipart fields",
        Err(multipart::Failure::Malformed(message)) => message,
        Err(multipart::Failure::NoMemory) => return Err(Failure::MultipartInternal),
        // Names may repeat here, and `take` fails, not stops.
        Err(multipart::Failure::Duplicate(_) | multipart::Failure::Stopped) => {
            return Err(Failure::Internal);
        }
    };
    bad_request(message)
}
