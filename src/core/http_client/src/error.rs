//! Failure names. Errors carry a code only, never URL or token text.

use std::error::Error as StdError;
use std::ffi::CStr;
use std::{fmt, io};

/// Declares `Error` and the stable name `code()` returns for each variant.
macro_rules! codes {
    ($($(#[$doc:meta])* $variant:ident = $code:literal,)*) => {
        /// Why a request failed; `code()` is its stable name.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Error { $($(#[$doc])* $variant,)* }

        impl Error {
            /// The failure's name.
            pub fn code(self) -> &'static CStr {
                match self { $(Self::$variant => $code,)* }
            }
        }
    };
}

codes! {
    /// The connect or the total deadline passed.
    RequestTimeout = c"request_timeout",
    InvalidRequest = c"invalid_request",
    /// A SOCKS4, HTTPS or unknown proxy scheme.
    ProxyUnsupported = c"proxy_unsupported",
    /// The proxy refused or broke the CONNECT or SOCKS5 tunnel.
    ProxyFailed = c"proxy_failed",
    ResolveFailed = c"resolve_failed",
    ConnectFailed = c"connect_failed",
    /// The address filter refused every address of the target.
    AddressRefused = c"address_refused",
    TlsFailed = c"tls_failed",
    CertificateInvalid = c"certificate_invalid",
    TlsRootsUnavailable = c"tls_roots_unavailable",
    TransferFailed = c"transfer_failed",
    /// Below the low-speed limit for a whole window.
    TransferTooSlow = c"transfer_too_slow",
    /// The connection closed before the response was complete.
    ResponseIncomplete = c"response_incomplete",
    ProtocolError = c"protocol_error",
    ResponseTooLarge = c"response_too_large",
    /// More redirects than the request allows.
    TooManyRedirects = c"too_many_redirects",
    /// A redirect to a refused scheme or an unusable `Location`.
    RedirectRefused = c"redirect_refused",
    InternalError = c"internal_error",
    /// A callback stopped the transfer.
    Aborted = c"aborted",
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
