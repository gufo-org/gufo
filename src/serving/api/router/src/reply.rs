//! A route's answer, before the headers every reply carries.

use crate::host::Raised;
use crate::json;
use std::borrow::Cow;
use std::fs::File;

#[derive(Debug)]
pub struct Answer {
    pub status: u16,
    pub headers: Vec<(&'static str, Vec<u8>)>,
    pub body: Vec<u8>,
    /// Sent instead of `body`, from its start. The open file stays readable
    /// when it is deleted meanwhile, and never sits in memory as a whole.
    pub file: Option<File>,
    /// What the log line of a success adds.
    pub details: Vec<u8>,
    /// The `code` of an error body, for the log.
    pub error_code: Option<Cow<'static, str>>,
}

impl Answer {
    pub fn ok(body: Vec<u8>) -> Self {
        Self {
            status: 200,
            headers: Vec::new(),
            body,
            file: None,
            details: Vec::new(),
            error_code: None,
        }
    }

    /// An error in the API's shape, whose `message` is one of the server's
    /// fixed texts.
    pub fn error(status: u16, message: &[u8], kind: &str, code: &'static str) -> Self {
        Self::error_from(status, message, kind, code).unwrap_or_else(|_| Self::without_body(status))
    }

    /// The reply left when not even a short text finds memory.
    fn without_body(status: u16) -> Self {
        Self { status, ..Self::ok(Vec::new()) }
    }

    /// An error whose `message` may repeat a part of the request.
    pub fn error_from(
        status: u16,
        message: &[u8],
        kind: &str,
        code: &'static str,
    ) -> Result<Self, Raised> {
        let body = json::object(|o| {
            o.key("error").object(|e| {
                e.key("message").string(message);
                e.key("type").string(kind.as_bytes());
                e.key("code").string(code.as_bytes());
            });
        })?;
        Ok(Self { status, error_code: Some(code.into()), ..Self::ok(body) })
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
