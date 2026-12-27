//! A route's answer, before the headers every reply carries.

use crate::host::Raised;
use crate::json;
use gufo_http_server::{Delivered, GufoWsSession};
use std::borrow::Cow;
use std::fmt::{Debug, Formatter};
use std::fs::File;

/// Sends a piece of a streamed body; false once the client has left.
pub type Write<'w> = dyn FnMut(&[u8]) -> bool + Send + 'w;

/// Makes a body and sends it piece by piece.
pub type Run<'a> = dyn FnOnce(&mut Write<'_>) -> Result<Ended, Broken> + 'a;

/// Why a streamed body was never finished.
pub enum Broken {
    Raised(Raised),
    /// Nothing was sent yet: this goes out in the stream's place.
    Instead(Box<Answer>),
}

impl From<Raised> for Broken {
    fn from(raised: Raised) -> Self {
        Self::Raised(raised)
    }
}

/// What the model behind a socket raised.
pub enum SocketFailed {
    Raised(Raised),
    /// An exception without a message.
    Unknown,
}

/// Serves the socket of an upgraded connection.
pub struct Socket<'a>(pub Box<Serve<'a>>);

type Serve<'a> = dyn FnOnce(&GufoWsSession) -> Result<(), SocketFailed> + 'a;

impl Debug for Socket<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("Socket")
    }
}

/// A body made while it is sent.
pub struct Stream<'a> {
    /// Server-sent events, kept alive with pings.
    pub events: bool,
    /// Sends the headers with the first piece, so that `run` can still fail
    /// with an answer of its own.
    pub defer: bool,
    pub run: Box<Run<'a>>,
}

impl<'a> Stream<'a> {
    /// Its answer as server-sent events.
    pub fn answer(self) -> Answered<'a> {
        Answered {
            headers: vec![
                ("Content-Type", b"text/event-stream".to_vec()),
                ("Cache-Control", b"no-cache".to_vec()),
                ("X-Accel-Buffering", b"no".to_vec()),
            ],
            stream: Some(self),
            ..Answer::ok(Vec::new())
        }
    }
}

impl Debug for Stream<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stream").field("events", &self.events).finish_non_exhaustive()
    }
}

/// How a streamed body ended.
#[derive(Debug, Default)]
pub struct Ended {
    /// What the log line adds.
    pub details: Vec<u8>,
    /// Why the body is not what was asked for.
    pub error_code: Option<Cow<'static, str>>,
    /// The body itself told the client of the error, so it is not cut.
    pub error_sent: bool,
}

/// An answer that borrows nothing.
pub type Answer = Answered<'static>;

#[derive(Debug)]
pub struct Answered<'a> {
    pub status: u16,
    pub headers: Vec<(&'static str, Vec<u8>)>,
    pub body: Vec<u8>,
    /// Sent instead of `body`, from its start. The open file stays readable
    /// when it is deleted meanwhile, and never sits in memory as a whole.
    pub file: Option<File>,
    /// Sent instead of `body`, under a status that is already decided.
    pub stream: Option<Stream<'a>>,
    /// Runs once the connection is upgraded, under status 101.
    pub socket: Option<Socket<'a>>,
    /// What the log line of a success adds.
    pub details: Vec<u8>,
    /// The `code` of an error body, for the log.
    pub error_code: Option<Cow<'static, str>>,
    /// The model gave the request up, which the log tells from a refusal.
    pub failed: bool,
    pub delivered: Option<Delivered>,
}

#[cfg(test)]
impl Answered<'_> {
    /// The answer of a route that does not stream.
    pub fn whole(self) -> Answer {
        assert!(self.stream.is_none());
        let Self { status, headers, body, file, details, error_code, failed, delivered, .. } = self;
        Answered {
            status,
            headers,
            body,
            file,
            stream: None,
            socket: None,
            details,
            error_code,
            failed,
            delivered,
        }
    }
}

impl Answer {
    pub fn ok(body: Vec<u8>) -> Self {
        Self {
            status: 200,
            headers: Vec::new(),
            body,
            file: None,
            stream: None,
            socket: None,
            details: Vec::new(),
            error_code: None,
            failed: false,
            delivered: None,
        }
    }

    /// An error in the API's shape, whose `message` is one of the server's
    /// fixed texts.
    pub fn error(status: u16, message: &[u8], kind: &str, code: &'static str) -> Self {
        Self::error_from(status, message, kind, code).unwrap_or_else(|_| Self::without_body(status))
    }

    /// The reply left when not even a short text finds memory.
    pub fn without_body(status: u16) -> Self {
        Self { status, ..Self::ok(Vec::new()) }
    }

    /// An error whose `message` may repeat a part of the request.
    pub fn error_from(
        status: u16,
        message: &[u8],
        kind: &str,
        code: impl Into<Cow<'static, str>>,
    ) -> Result<Self, Raised> {
        let code = code.into();
        let body = json::object(|o| {
            o.key("error").object(|e| {
                e.key("message").string(message);
                e.key("type").string(kind.as_bytes());
                e.key("code").string(code.as_bytes());
            });
        })?;
        Ok(Self { status, error_code: Some(code), ..Self::ok(body) })
    }

    /// An error of the embedding and rerank routes with a fixed text.
    pub fn service_error(status: u16, message: &[u8], code: &'static str) -> Self {
        Self::service_error_from(status, message, code)
            .unwrap_or_else(|_| Self::without_body(status))
    }

    /// As `service_error`, for a `message` that may repeat a part of the
    /// request.
    pub fn service_error_from(
        status: u16,
        message: &[u8],
        code: &'static str,
    ) -> Result<Self, Raised> {
        let body = json::object(|o| {
            o.key("error").object(|e| {
                e.key("message").string(message);
                let client = status < 500;
                e.key("type").string(if client {
                    b"invalid_request_error"
                } else {
                    b"server_error"
                });
                e.key("code").string(code.as_bytes());
                e.key("param").raw(b"null");
            });
        })?;
        let headers = vec![("Content-Type", b"application/json".to_vec())];
        Ok(Self { status, headers, error_code: Some(code.into()), ..Self::ok(body) })
    }

    /// Health and readiness share this body with every model route once the
    /// device is lost: `status` as they report it, `error` as the API does.
    pub fn device_lost(message: &[u8]) -> Self {
        let code = "device_lost";
        let error = Self::error(503, message, "server_error", code);
        let body = json::object(|o| {
            o.key("status").string(code.as_bytes());
            o.key("error").object(|e| {
                e.key("message").string(message);
                e.key("type").string(b"server_error");
                e.key("code").string(code.as_bytes());
            });
        })
        .unwrap_or_default();
        Self { body, ..error }
    }

    /// The answer to a request the transport could not read whole.
    pub fn refused(status: u16) -> Self {
        let client = "invalid_request_error";
        match status {
            413 => Self::error(413, b"request body is too large", client, "payload_too_large"),
            431 => Self::error(
                431,
                b"request has more than 100 header fields",
                client,
                "request_header_fields_too_large",
            ),
            400 => Self::error(400, b"malformed request", client, "bad_request"),
            _ => Self::error(500, b"internal server error", "internal_error", "server_exception"),
        }
    }
}
