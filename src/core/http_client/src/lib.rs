//! The HTTP/1.1 client behind `gufo eval`: hyper over tokio, with rustls for
//! HTTPS. It reads proxies from the environment as curl does, follows no
//! redirects and reports each failure as a named code.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod connect;
mod error;
mod fetch;
mod ffi;
mod proxy;
#[cfg(test)]
mod tests;
mod tls;

use std::time::Duration;

pub use error::Error;

/// Reads an environment variable; tests inject their own.
type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Receives the response body; `Err` stops the transfer.
pub type Sink<'a> = &'a mut dyn FnMut(&[u8]) -> Result<(), Abort>;

/// Returned by a body sink to stop the transfer.
#[derive(Debug)]
pub struct Abort;

/// The request method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

/// One request over a new connection.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub method: Method,
    /// An absolute `http://` or `https://` URL.
    pub url: &'a str,
    pub headers: &'a [(&'a [u8], &'a [u8])],
    /// Sent with POST only.
    pub body: &'a [u8],
    /// Resolve, TCP, proxy and TLS together.
    pub connect_timeout: Duration,
    /// The whole call, from its start.
    pub total_timeout: Duration,
    pub max_body_bytes: u64,
}

/// Sends `request` with the proxy the environment selects and streams the
/// response body to `sink`. Returns the status code.
pub fn fetch(request: &Request, sink: Sink) -> Result<u16, Error> {
    fetch::run(request, sink, &|name| std::env::var(name).ok())
}
