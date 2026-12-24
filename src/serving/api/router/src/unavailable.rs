//! What the routes of a service answer that this server does not have, and the
//! voice page.

use crate::app::Call;
use crate::host::{Host, Raised};
use crate::memory::copy;
use crate::reply::{Answer, Answered};

fn unavailable(message: &'static [u8], code: &'static str) -> Answer {
    Answer::error(503, message, "server_error", code)
}

pub fn images<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(unavailable(b"image service is not configured", "image_service_unavailable"))
}

pub fn speech<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(unavailable(b"Qwen3-TTS audio service is not configured", "tts_service_unavailable"))
}

pub fn transcription<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(unavailable(b"Qwen3-ASR service is not configured", "asr_service_unavailable"))
}

pub fn speech_socket<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(unavailable(b"TTS is not configured", "tts_service_unavailable"))
}

pub fn realtime<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(unavailable(b"ASR is not configured", "asr_service_unavailable"))
}

/// The voice page holds no data; it opens its WebSocket when the user
/// connects.
pub fn voice_page<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(Answer {
        headers: vec![
            ("Content-Type", b"text/html; charset=utf-8".to_vec()),
            ("Cache-Control", b"no-store".to_vec()),
        ],
        ..Answer::ok(copy(gufo_audio::VOICE_PAGE)?)
    })
}

/// The answer for a path that no route takes.
pub fn no_route<'a>(_host: &'a Host, _call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(Answer::error(404, b"no route for this path", "invalid_request_error", "not_found"))
}
