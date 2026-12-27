//! The WebSocket routes: the opening handshake and the sessions of
//! `/v1/audio/speech/stream` and `/v1/realtime`. The sessions themselves are
//! in `gufo-audio`.

use crate::app::Call;
use crate::ffi::GUFO_API_LOG_INFO;
use crate::host::{Host, Raised};
use crate::memory::{copy, no_memory};
use crate::reply::{Answer, Answered, Socket, SocketFailed};
use gufo_audio::{Failure, SocketEnd, serve_conversation, serve_speech, serve_transcription};
use gufo_http::request::{Lookup, has_token, query_param};
use gufo_http_server::GufoWsSession;
use gufo_websocket::{accept_key, is_key};

/// The close code of a session that failed.
const INTERNAL_ERROR: u16 = 1011;

fn refused(body: &'static [u8], code: &'static str) -> Result<Answered<'static>, Raised> {
    Ok(Answer { status: 400, error_code: Some(code.into()), ..Answer::ok(copy(body)?) })
}

/// Answers the opening handshake of `call`, after which `serve` has the
/// socket.
pub fn upgrade<'a>(
    call: &'a Call<'a>,
    serve: impl FnOnce(&GufoWsSession) -> Result<(), SocketFailed> + 'a,
) -> Result<Answered<'a>, Raised> {
    let key = call.header("Sec-WebSocket-Key");
    let valid = call.method == "GET"
        && has_token(call.header("Upgrade"), b"websocket")
        && has_token(call.header("Connection"), b"upgrade")
        && call.header("Sec-WebSocket-Version") == b"13"
        && matches!(call.header("Content-Length"), b"" | b"0")
        && is_key(key);
    if !valid {
        return refused(
            br#"{"error":{"message":"invalid WebSocket handshake","code":"invalid_websocket"}}"#,
            "invalid_websocket",
        );
    }
    let mut headers = vec![
        ("Upgrade", b"websocket".to_vec()),
        ("Connection", b"Upgrade".to_vec()),
        ("Sec-WebSocket-Accept", accept_key(key).to_vec()),
    ];
    // Browser Realtime clients offer "realtime" (and carry their API key as a
    // second protocol); the handshake must select one they offered.
    if has_token(call.header("Sec-WebSocket-Protocol"), b"realtime") {
        headers.push(("Sec-WebSocket-Protocol", b"realtime".to_vec()));
    }
    Ok(Answered {
        status: 101,
        headers,
        socket: Some(Socket(Box::new(serve))),
        ..Answer::ok(Vec::new())
    })
}

pub fn speech<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(speaker) = host.speech() else { return Ok(Answer::without_body(503)) };
    upgrade(call, move |socket| {
        let log = |line: &str| {
            let line = format!("request={} {line}", call.id);
            host.log(GUFO_API_LOG_INFO, "tts", line.as_bytes());
        };
        match serve_speech(speaker, socket, &log) {
            SocketEnd::Closed => {}
            SocketEnd::Failed => socket.close(INTERNAL_ERROR),
            SocketEnd::Raised => return Err(SocketFailed::Unknown),
        }
        Ok(())
    })
}

pub fn realtime<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let Some(transcriber) = host.transcriber() else { return Ok(Answer::without_body(503)) };
    let parameter = |name: &[u8]| match query_param(call.query.as_bytes(), name) {
        Lookup::Found(value) => Ok(value),
        Lookup::Missing => Ok(Vec::new()),
        Lookup::NoMemory => Err(no_memory()),
    };
    let (model, intent) = (parameter(b"model")?, parameter(b"intent")?);
    if (!model.is_empty() && !transcriber.serves(&model))
        || !matches!(intent.as_slice(), b"" | b"transcription")
    {
        return refused(
            br#"{"error":{"message":"unsupported realtime model or intent","code":"invalid_model"}}"#,
            "invalid_model",
        );
    }
    // Without an intent, models that hear and speak hold a conversation.
    let converses = intent.is_empty() && transcriber.converses();
    upgrade(call, move |socket| {
        let log = |line: &str| {
            let line = format!("request={} {line}", call.id);
            host.log(GUFO_API_LOG_INFO, "asr", line.as_bytes());
        };
        let served = if converses {
            serve_conversation(transcriber, socket, call.id, &log)
        } else {
            serve_transcription(transcriber, socket, call.id, &log)
        };
        let served = served.map_err(|failure| match failure {
            Failure::Failed(reason) | Failure::Threw(reason) => {
                SocketFailed::Raised(Raised(reason.into_bytes()))
            }
            Failure::Raised => SocketFailed::Unknown,
        })?;
        if !served {
            socket.close(INTERNAL_ERROR);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::GufoApiCancel;
    use http::{HeaderMap, HeaderName, HeaderValue};

    const OFFER: [(&str, &str); 5] = [
        ("upgrade", "h2c, WebSocket"),
        ("connection", "keep-alive, Upgrade"),
        ("sec-websocket-version", "13"),
        ("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ("sec-websocket-protocol", "realtime, openai-insecure-api-key.k"),
    ];

    /// The status, own headers and logged code of an answer.
    type Seen = (u16, Vec<(&'static str, Vec<u8>)>, Option<String>);

    /// Answers `OFFER` after `change`.
    fn answer(method: &str, change: Option<(&'static str, &str)>) -> Seen {
        let mut headers = HeaderMap::new();
        for (name, value) in OFFER.into_iter().chain(change) {
            headers.insert(HeaderName::from_static(name), HeaderValue::from_str(value).unwrap());
        }
        let call = Call {
            id: "r1",
            method,
            path: "/v1/realtime",
            query: "",
            client: "",
            headers: &headers,
            body: b"",
            cancel: GufoApiCancel {
                cancelled: None,
                context: std::ptr::null(),
                retain: None,
                release: None,
            },
        };
        let answer = upgrade(&call, |_| Ok(())).unwrap_or_else(|_| panic!("raised"));
        assert_eq!(answer.socket.is_some(), answer.status == 101);
        (answer.status, answer.headers, answer.error_code.map(Into::into))
    }

    #[test]
    fn a_complete_handshake_is_accepted_with_the_offered_protocol() {
        let accepted = |protocol: bool| {
            let mut headers = vec![
                ("Upgrade", b"websocket".to_vec()),
                ("Connection", b"Upgrade".to_vec()),
                ("Sec-WebSocket-Accept", b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=".to_vec()),
            ];
            headers.extend(protocol.then(|| ("Sec-WebSocket-Protocol", b"realtime".to_vec())));
            (101, headers, None)
        };
        assert_eq!(answer("GET", None), accepted(true));
        assert_eq!(answer("GET", Some(("content-length", "0"))), accepted(true));
        assert_eq!(answer("GET", Some(("sec-websocket-protocol", "chat"))), accepted(false));
    }

    #[test]
    fn a_defective_handshake_is_refused_and_logged_with_its_code() {
        let refused = (400, Vec::new(), Some("invalid_websocket".to_owned()));
        assert_eq!(answer("POST", None), refused);
        assert_eq!(answer("HEAD", None), refused);
        for change in [
            ("upgrade", "websockets"),
            ("connection", "keep-alive"),
            ("sec-websocket-version", "12"),
            ("sec-websocket-key", ""),
            ("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZR=="),
            ("content-length", "1"),
        ] {
            assert_eq!(answer("GET", Some(change)), refused, "{change:?}");
        }
    }
}
