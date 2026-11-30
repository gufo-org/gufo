//! Failure names. Errors carry a code only, never URL or token text.

use std::error::Error as StdError;
use std::ffi::CStr;
use std::{fmt, io};

/// Why a request failed; `code()` is its stable name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The connect or the total deadline passed.
    RequestTimeout,
    InvalidRequest,
    /// A SOCKS, HTTPS or unknown proxy scheme.
    ProxyUnsupported,
    /// The proxy refused or broke the CONNECT tunnel.
    ProxyFailed,
    ResolveFailed,
    ConnectFailed,
    /// The address filter refused every address of the target.
    AddressRefused,
    TlsFailed,
    CertificateInvalid,
    TlsRootsUnavailable,
    TransferFailed,
    /// The connection closed before the response was complete.
    ResponseIncomplete,
    ProtocolError,
    ResponseTooLarge,
    /// More redirects than the request allows.
    TooManyRedirects,
    /// A redirect to a refused scheme or an unusable `Location`.
    RedirectRefused,
    InternalError,
    /// The body sink stopped the transfer.
    Aborted,
}

impl Error {
    /// The failure's name.
    pub fn code(self) -> &'static CStr {
        match self {
            Self::RequestTimeout => c"request_timeout",
            Self::InvalidRequest => c"invalid_request",
            Self::ProxyUnsupported => c"proxy_unsupported",
            Self::ProxyFailed => c"proxy_failed",
            Self::ResolveFailed => c"resolve_failed",
            Self::ConnectFailed => c"connect_failed",
            Self::AddressRefused => c"address_refused",
            Self::TlsFailed => c"tls_failed",
            Self::CertificateInvalid => c"certificate_invalid",
            Self::TlsRootsUnavailable => c"tls_roots_unavailable",
            Self::TransferFailed => c"transfer_failed",
            Self::ResponseIncomplete => c"response_incomplete",
            Self::ProtocolError => c"protocol_error",
            Self::ResponseTooLarge => c"response_too_large",
            Self::TooManyRedirects => c"too_many_redirects",
            Self::RedirectRefused => c"redirect_refused",
            Self::InternalError => c"internal_error",
            Self::Aborted => c"aborted",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code().to_str().unwrap_or_default())
    }
}

impl StdError for Error {}

/// Names a failure from its source chain: a crate `Error` placed in it (by the
/// resolver or the connector), then rustls, hyper and timeout causes.
/// `fallback` names anything else, by the phase that failed.
pub(crate) fn classify(error: &(dyn StdError + 'static), fallback: Error) -> Error {
    let mut next = Some(error);
    while let Some(error) = next {
        if let Some(&code) = error.downcast_ref::<Error>() {
            return code;
        }
        if let Some(tls) = error.downcast_ref::<rustls::Error>() {
            return match tls {
                rustls::Error::InvalidCertificate(_) => Error::CertificateInvalid,
                _ => Error::TlsFailed,
            };
        }
        if let Some(hyper) = error.downcast_ref::<hyper::Error>() {
            if hyper.is_incomplete_message() {
                return Error::ResponseIncomplete;
            }
            if hyper.is_parse() {
                return Error::ProtocolError;
            }
        }
        next = error.source();
        if let Some(io) = error.downcast_ref::<io::Error>() {
            match io.kind() {
                io::ErrorKind::TimedOut => return Error::RequestTimeout,
                // A body cut short; a handshake cut short stays a TLS failure.
                io::ErrorKind::UnexpectedEof if fallback == Error::TransferFailed => {
                    return Error::ResponseIncomplete;
                }
                _ => {}
            }
            // `io::Error::source` skips the wrapped error itself.
            if let Some(inner) = io.get_ref() {
                next = Some(inner);
            }
        }
    }
    fallback
}
