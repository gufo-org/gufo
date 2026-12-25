#![allow(unsafe_code)]

mod fetch;
mod ffi;
mod proxy;
mod redirect;

use std::collections::HashMap;
use std::time::Duration;

use gufo_testing::{CA, LONG, Server, TempDir};

use crate::error::Error;
use crate::{Abort, Allow, Head, Hooks, Method, Request};

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
    let map: HashMap<String, String> =
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    move |name| map.get(name).cloned()
}

/// Answers each connection with `response`, whatever it asks.
fn serve(response: impl Into<Vec<u8>>) -> Server {
    let response = response.into();
    Server::new(move |_| response.clone())
}

/// Accepts connections and never answers, not even a TLS handshake.
fn silent() -> Server {
    Server::raw(|_stream| {
        std::thread::sleep(LONG);
        Ok(())
    })
}

/// A GET with generous limits.
fn get(url: &str) -> Request<'_> {
    Request {
        method: Method::Get,
        url,
        headers: &[],
        body: b"",
        connect_timeout: Duration::from_secs(5),
        total_timeout: Some(Duration::from_secs(5)),
        max_body_bytes: 1 << 20,
        https_only: false,
        direct: false,
        max_redirects: 0,
        low_speed: None,
    }
}

/// Runs `request` with the test CA as the only root and `extra` variables.
/// Returns the result, the body and the URL the head callback saw.
fn run(request: &Request, extra: &[(&str, &str)]) -> (Result<u16, Error>, Vec<u8>, String) {
    run_with(request, extra, None)
}

fn run_with(
    request: &Request,
    extra: &[(&str, &str)],
    allow: Option<Allow>,
) -> (Result<u16, Error>, Vec<u8>, String) {
    let (mut body, mut url) = (Vec::new(), String::new());
    let mut sink = |bytes: &[u8]| -> Result<(), Abort> {
        body.extend_from_slice(bytes);
        Ok(())
    };
    let mut head = |head: &Head| -> Result<(), Abort> {
        assert!(url.is_empty(), "one head per call");
        url = head.url.to_owned();
        if head.headers.contains_key("x-abort") { Err(Abort) } else { Ok(()) }
    };
    let dir = TempDir::new("http-client");
    let ca = dir.write("ca.pem", CA);
    let mut pairs = vec![("NIX_SSL_CERT_FILE", ca.to_str().unwrap())];
    pairs.extend_from_slice(extra);
    let hooks = Hooks { head: Some(&mut head), body: &mut sink, allow, cancelled: None };
    let result = crate::fetch::run(request, hooks, &env(&pairs));
    (result, body, url)
}
