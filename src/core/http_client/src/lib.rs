//! The HTTP/1.1 client behind Gufo's outgoing requests: hyper over tokio,
//! with rustls for HTTPS. It reads proxies from the environment and follows
//! redirects as curl does, and reports each failure as a named code.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod connect;
mod error;
mod fetch;
mod ffi;
mod proxy;
mod redirect;
#[cfg(test)]
mod tests;
mod tls;

use std::net::IpAddr;
use std::time::Duration;

pub use error::Error;

/// Reads an environment variable; tests inject their own.
type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Receives the response body; `Err` stops the transfer.
pub type Sink<'a> = &'a mut dyn FnMut(&[u8]) -> Result<(), Abort>;

/// Receives the final response's head before its body; `Err` stops the
/// transfer.
pub type HeadSink<'a> = &'a mut dyn FnMut(&Head) -> Result<(), Abort>;

/// The final response's head.
pub struct Head<'a> {
    pub status: u16,
    /// The URL after redirects.
    pub url: &'a str,
    pub headers: &'a http::HeaderMap,
}

/// Whether to connect to an address, with its IPv6 scope ID (else 0).
pub type Allow<'a> = &'a dyn Fn(IpAddr, u32) -> bool;

/// The callbacks of one call.
pub struct Hooks<'a> {
    pub head: Option<HeadSink<'a>>,
    pub body: Sink<'a>,
    /// Filters every resolved address of every hop; requires `direct`.
    pub allow: Option<Allow<'a>>,
    /// Polled about once a second; `true` stops the call as `Aborted`.
    pub cancelled: Option<&'a dyn Fn() -> bool>,
}

/// Returned by a callback to stop the transfer.
#[derive(Debug)]
pub struct Abort;

/// The request method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

/// One request; each hop uses a new connection.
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
    /// The whole call, from its start; `None` is no limit.
    pub total_timeout: Option<Duration>,
    pub max_body_bytes: u64,
    /// Refuses `http://`, also as a redirect target.
    pub https_only: bool,
    /// Ignores the proxy variables.
    pub direct: bool,
    /// Redirects to follow, GET only; 0 returns a 3xx as the status.
    pub max_redirects: u32,
    /// Fails when fewer than this many bytes arrive in any such window,
    /// also while connecting and waiting for the head.
    pub low_speed: Option<(u64, Duration)>,
}

/// Sends `request` with the proxy the environment selects and streams the
/// final response to `hooks`. Returns the status code.
pub fn fetch(request: &Request, hooks: Hooks) -> Result<u16, Error> {
    fetch::run(request, hooks, &|name| std::env::var(name).ok())
}
