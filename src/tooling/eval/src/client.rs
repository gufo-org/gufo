//! The OpenAI-compatible client of `gufo eval`, over `gufo-http-client`.

use gufo_http_client::{Abort, Head, Hooks, Method, Request, fetch};
use std::time::{Duration, Instant};

/// The most a response body may hold.
const MAXIMUM_RESPONSE_BYTES: u64 = 64 << 20;
/// Connecting, and a whole GET, may take at most this long.
const CONNECT_AND_GET_TIMEOUT: Duration = Duration::from_millis(30_000);
/// A non-streaming completion may stay silent while it generates 16K tokens.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// One response, or the transport failure that prevented it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HttpResult {
    pub transport_ok: bool,
    /// 0 on a transport failure.
    pub status_code: u16,
    /// Empty on a transport failure.
    pub body: Vec<u8>,
    /// The client's failure name, such as `request_timeout`.
    pub transport_code: String,
    pub elapsed_ms: f64,
}

/// Sends requests below one API root, with an optional bearer token.
pub struct HttpClient {
    base_url: String,
    bearer_token: String,
    request_timeout: Duration,
}

impl HttpClient {
    /// A client for `base_url` without its trailing slashes; POSTs may take
    /// `request_timeout` (positive).
    pub fn new(base_url: &str, bearer_token: &str, request_timeout: Duration) -> Self {
        assert!(!request_timeout.is_zero(), "eval request timeout must be positive and bounded");
        Self {
            base_url: normalize_base_url(base_url).to_owned(),
            bearer_token: bearer_token.to_owned(),
            request_timeout,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn get(&self, relative_path: &str) -> HttpResult {
        self.request(Method::Get, relative_path, b"")
    }

    pub fn post_json(&self, relative_path: &str, body: &[u8]) -> HttpResult {
        self.request(Method::Post, relative_path, body)
    }

    /// The settings of one request, for the request and its tests.
    pub(crate) fn settings(&self, method: Method) -> (Vec<(&'static str, String)>, Duration) {
        let mut headers = vec![
            ("User-Agent", "gufo-eval/1".to_owned()),
            ("Accept", "application/json".to_owned()),
        ];
        if method == Method::Post {
            headers.push(("Content-Type", "application/json".to_owned()));
        }
        if !self.bearer_token.is_empty() {
            headers.push(("Authorization", format!("Bearer {}", self.bearer_token)));
        }
        let timeout = match method {
            Method::Post => self.request_timeout,
            Method::Get => self.request_timeout.min(CONNECT_AND_GET_TIMEOUT),
        };
        (headers, timeout)
    }

    fn request(&self, method: Method, relative_path: &str, body: &[u8]) -> HttpResult {
        let mut url = self.base_url.clone();
        if !relative_path.starts_with('/') {
            url.push('/');
        }
        url.push_str(relative_path);
        let (headers, timeout) = self.settings(method);
        let headers: Vec<(&[u8], &[u8])> =
            headers.iter().map(|(name, value)| (name.as_bytes(), value.as_bytes())).collect();
        let request = Request {
            method,
            url: &url,
            headers: &headers,
            body,
            connect_timeout: CONNECT_AND_GET_TIMEOUT,
            total_timeout: Some(timeout),
            max_body_bytes: MAXIMUM_RESPONSE_BYTES,
            https_only: false,
            direct: false,
            max_redirects: 0,
            low_speed: None,
        };
        let mut result = HttpResult::default();
        let mut head = |_: &Head| Ok::<(), Abort>(());
        let mut sink = |bytes: &[u8]| {
            result.body.extend_from_slice(bytes);
            Ok::<(), Abort>(())
        };
        let started = Instant::now();
        let outcome = fetch(
            &request,
            Hooks { head: Some(&mut head), body: &mut sink, allow: None, cancelled: None },
        );
        result.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        match outcome {
            Ok(status) => {
                result.transport_ok = true;
                result.status_code = status;
            }
            Err(error) => {
                result.body.clear();
                result.transport_code = error.code().to_string_lossy().into_owned();
            }
        }
        result
    }
}

/// Checks that `base_url` is an http(s) URL with a host and without a
/// query, fragment or credentials.
pub fn validate_base_url(base_url: &str) -> Result<(), &'static str> {
    let Some(scheme_end) = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))
        .map(|rest| base_url.len() - rest.len())
    else {
        return Err("--base-url must use http:// or https://");
    };
    if base_url.contains(['?', '#']) {
        return Err("--base-url must not contain a query or fragment");
    }
    let rest = &base_url[scheme_end..];
    let authority = rest.find('/').map_or(rest, |end| &rest[..end]);
    if authority.is_empty() {
        return Err("--base-url is missing a host");
    }
    if authority.contains('@') {
        return Err("--base-url must not embed credentials");
    }
    Ok(())
}

/// `base_url` without trailing slashes.
pub fn normalize_base_url(base_url: &str) -> &str {
    base_url.trim_end_matches('/')
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
