//! The headers every reply carries, CORS included.

use crate::reply::{Answer, Answered};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};

/// Headers a browser may send cross-origin when its preflight names none.
/// `Authorization` is accepted (and ignored) so browser SDKs that always send
/// it still pass their CORS preflight.
const DEFAULT_ALLOW_HEADERS: &[u8] = b"Content-Type, Authorization, Range";

/// RFC 9110 5.6.2 tchar.
fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

/// The header names a preflight asks for (every
/// `Access-Control-Request-Headers` field joined) as "a, b, c", or `None` when
/// it names none or an entry is not an RFC 9110 token. Empty list elements are
/// skipped, as RFC 9110 5.6.1.2 requires of a recipient. Browser SDKs add their
/// own headers (the `OpenAI` SDK sends `x-stainless-*`), so echoing the checked
/// names lets every such client through without a list to keep current; the
/// wildcard `*` would not do, because it never covers Authorization.
fn requested_headers(headers: &HeaderMap) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    for value in headers.get_all("access-control-request-headers") {
        for entry in value.as_bytes().split(|&byte| byte == b',') {
            let blank = |byte: &u8| matches!(byte, b' ' | b'\t');
            let Some(first) = entry.iter().position(|byte| !blank(byte)) else { continue };
            let last = entry.iter().rposition(|byte| !blank(byte)).unwrap_or(first);
            let entry = &entry[first..=last];
            if !entry.iter().all(|&byte| is_token_byte(byte)) {
                return None;
            }
            if !out.is_empty() {
                out.extend_from_slice(b", ");
            }
            out.extend_from_slice(entry);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The reply to a CORS preflight: 204 for every path, so each route a browser
/// calls passes without a route list here.
pub fn preflight(headers: &HeaderMap) -> Answer {
    let allowed = requested_headers(headers).unwrap_or_else(|| DEFAULT_ALLOW_HEADERS.to_vec());
    Answer {
        status: 204,
        // The allowed headers follow the request; the origin is always `*`.
        headers: vec![
            ("Access-Control-Allow-Headers", allowed),
            ("Vary", b"Access-Control-Request-Headers".to_vec()),
        ],
        ..Answer::ok(Vec::new())
    }
}

/// `answer`'s headers after the ones every reply starts with.
fn all_headers<'a>(answer: &'a Answered<'_>) -> Vec<(&'static str, &'a [u8])> {
    let has = |name: &str| answer.headers.iter().any(|(own, _)| own.eq_ignore_ascii_case(name));
    let mut out: Vec<(&'static str, &[u8])> = Vec::with_capacity(answer.headers.len() + 5);
    // An upgraded connection has no body.
    if answer.socket.is_none() && !has("Content-Type") {
        out.push(("Content-Type", b"application/json"));
    }
    out.push(("Access-Control-Allow-Origin", b"*"));
    out.push(("Access-Control-Allow-Methods", b"GET, POST, DELETE, OPTIONS"));
    if !has("Access-Control-Allow-Headers") {
        out.push(("Access-Control-Allow-Headers", DEFAULT_ALLOW_HEADERS));
    }
    out.extend(answer.headers.iter().map(|(name, value)| (*name, value.as_slice())));
    out
}

/// The headers in the transport's form, with the request's ID last.
pub fn header_list(answer: &Answered<'_>, request_id: &str) -> Vec<(HeaderName, HeaderValue)> {
    let id = ("X-Request-ID", request_id.as_bytes());
    all_headers(answer)
        .into_iter()
        .chain([id])
        .filter_map(|(name, value)| {
            Some((name.parse().ok()?, HeaderValue::from_bytes(value).ok()?))
        })
        .collect()
}

/// The whole reply as bytes, for a health poll that no request slot serves.
pub fn frame(answer: &Answer) -> Vec<u8> {
    let reason = StatusCode::from_u16(answer.status)
        .ok()
        .and_then(|status| status.canonical_reason())
        .unwrap_or_default();
    let mut out = format!("HTTP/1.1 {} {reason}\r\n", answer.status).into_bytes();
    for (name, value) in all_headers(answer) {
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(value);
        out.extend_from_slice(b"\r\n");
    }
    let end = format!("Content-Length: {}\r\nConnection: close\r\n\r\n", answer.body.len());
    out.extend_from_slice(end.as_bytes());
    out.extend_from_slice(&answer.body);
    out
}
