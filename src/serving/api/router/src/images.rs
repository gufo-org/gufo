//! `/v1/images/generations` and `/v1/images/edits`.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::json::Json;
use crate::painter::{Fault, unknown};
use crate::reply::Answer;
use gufo_image_request::Api;
use gufo_image_service::Failure;
use std::time::{SystemTime, UNIX_EPOCH};

/// For the log: the client left.
pub const CANCELLED: &[u8] = b"image request cancelled";

fn invalid(message: &[u8]) -> Result<Answer, Raised> {
    Answer::service_error_from(400, message, "invalid_request")
}

fn refusal(host: &Host, fault: &Fault) -> Result<Answer, Raised> {
    let failure = match fault {
        Fault::Rejected(404, message) => {
            return Answer::service_error_from(404, message, "model_not_found");
        }
        Fault::Rejected(_, message) => return invalid(message),
        Fault::Image(failure) => failure,
    };
    match failure {
        Failure::Invalid(message) => invalid(message),
        Failure::NoGpuMemory(message) => {
            Answer::service_error_from(503, message, "insufficient_gpu_memory")
        }
        Failure::DeviceLost => {
            Answer::service_error_from(503, host.device_lost_message(), "device_lost")
        }
        Failure::Cancelled => Ok(Answer::service_error(499, CANCELLED, "cancelled")),
        Failure::Unknown => Err(unknown()),
        Failure::Failed(message) => {
            Answer::service_error_from(500, message, "image_generation_failed")
        }
    }
}

pub fn images(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    let Some(painter) = host.images() else {
        return Err(Raised(Vec::new()));
    };
    if call.method != "POST" {
        let message = b"image endpoints require POST";
        return Ok(Answer::service_error(400, message, "invalid_method"));
    }
    let edit = call.path == "/v1/images/edits";
    let service = painter.service;
    // Reject before decoding uploads when the model cannot edit at all.
    if edit && service.capabilities().is_some_and(|can| !can.edits) {
        let id = &service.names().primary[..];
        return invalid(&[b"model ", id, b" does not support image edits"].concat());
    }
    if !edit && !call.content_type().starts_with(b"application/json") {
        return invalid(b"image generations require application/json");
    }
    let (api, mode) = if edit { (Api::Edit, "edit") } else { (Api::Generation, "generate") };
    let images = match painter.paint(host, api, mode, call) {
        Ok((_, images)) => images,
        Err(fault) => return refusal(host, &fault),
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let images_len: usize = images.iter().map(|image| image.png.len().div_ceil(3) * 4 + 32).sum();
    let mut body = Json::default();
    body.reserve(images_len + 64);
    body.object(|o| {
        o.key("created").raw(now.as_secs().to_string().as_bytes());
        o.key("data").array(|data| {
            for image in &images {
                data.object(|item| {
                    item.key("b64_json").base64_bytes(&image.png);
                });
            }
        });
    });
    let headers = vec![("Content-Type", b"application/json".to_vec())];
    Ok(Answer { headers, ..Answer::ok(body.into_bytes()?) })
}
