//! HTTP/1.1 transport and WebSocket upgrade driver built on `tokio` and `hyper`,
//! exposed to C++ via a narrow C ABI.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod application;
mod bridge;
mod connection;
mod forwarded;
mod listener;
mod loading;
mod platform;
mod websocket;

use std::ffi::{c_int, c_void};
use std::sync::Arc;
use std::time::Duration;

use gufo_ffi::{guard, guard_or, input};

pub use application::{Application, BoxError, Exchange, HandlerRequest, Reply, ReplyFuture};
pub use bridge::{GufoHttpCancel, GufoHttpResponder, HeartbeatCallback, ResponseBody};
pub use listener::GufoHttpServer;
pub use loading::GufoLoadingResponder;
pub use platform::is_listen_address;
pub use websocket::GufoWsSession;

use connection::ConnectionOptions;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoHttpSliceView {
    pub data: *const u8,
    pub len: usize,
}

pub type GufoHttpBytesSink = Option<extern "C" fn(*mut c_void, *const u8, usize)>;
#[repr(C)]
pub struct GufoHttpServerConfig {
    pub host: *const u8,
    pub host_len: usize,
    pub port: c_int,
    pub max_request_body_bytes: usize,
    pub max_connections: usize,
    pub sse_heartbeat_interval_ms: u64,
    pub keep_alive: c_int,
    pub keep_alive_idle_timeout_ms: u64,
    pub max_requests_per_connection: usize,
    /// How long a client may leave a response unread, with every buffer full,
    /// before its connection fails; 0 for the transport's 120 s.
    pub write_stall_timeout_ms: u64,
}

/// # Safety
/// `host` must be valid for `host_len` bytes (or null when `host_len == 0`).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_is_listen_address(host: *const u8, host_len: usize) -> c_int {
    guard_or(0, || {
        // SAFETY: caller guarantees `host` is valid for `host_len` bytes.
        let bytes = unsafe { input(host, host_len) }?;
        let Ok(s) = std::str::from_utf8(bytes) else {
            return None;
        };
        Some(c_int::from(platform::parse_listen_address(s, 0).is_some()))
    })
}

impl GufoHttpServer {
    /// Binds and listens as `config` asks; the error is the message to show.
    ///
    /// # Safety
    /// `config.host` must be valid for `config.host_len` bytes.
    #[allow(unsafe_code)]
    pub unsafe fn with_application(
        config: &GufoHttpServerConfig,
        application: Arc<dyn Application>,
    ) -> Result<Self, String> {
        // SAFETY: the caller guarantees `host` is valid for `host_len` bytes.
        let host = unsafe { input(config.host, config.host_len) }.ok_or("invalid host pointer")?;
        let host = std::str::from_utf8(host).map_err(|_| "host is not valid UTF-8")?;
        let options = ConnectionOptions {
            max_request_body_bytes: config.max_request_body_bytes,
            max_connections: config.max_connections.max(1),
            sse_heartbeat_interval: Duration::from_millis(config.sse_heartbeat_interval_ms),
            keep_alive: config.keep_alive != 0,
            keep_alive_idle_timeout: Duration::from_millis(config.keep_alive_idle_timeout_ms),
            max_requests_per_connection: config.max_requests_per_connection.max(1),
            write_stall_timeout: match config.write_stall_timeout_ms {
                0 => connection::STALL_TIMEOUT,
                ms => Duration::from_millis(ms),
            },
            application,
        };
        Self::start(host, config.port, options)
    }
}

/// # Safety
/// `server` must be a valid pointer returned by `gufo_api_server_start`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_server_port(server: *const GufoHttpServer) -> c_int {
    guard(0, || {
        if server.is_null() {
            return 0;
        }
        // SAFETY: caller guarantees `server` is valid.
        c_int::from(unsafe { &*server }.port())
    })
}

/// # Safety
/// `server` must be a valid pointer returned by `gufo_api_server_start`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_server_run(server: *mut GufoHttpServer) -> c_int {
    guard(-1, || {
        if server.is_null() {
            return -1;
        }
        // SAFETY: caller guarantees `server` is valid and alive for the duration of `run`.
        match unsafe { &*server }.run() {
            Ok(()) => 0,
            Err(_) => -1,
        }
    })
}

/// # Safety
/// `server` must be null or a valid pointer returned by `gufo_api_server_start`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_server_stop(server: *mut GufoHttpServer) {
    guard((), || {
        if !server.is_null() {
            // SAFETY: caller guarantees `server` is valid.
            unsafe { &*server }.stop();
        }
    });
}

gufo_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `gufo_api_server_start`.
    gufo_http_server_free(GufoHttpServer)
}

/// # Safety
/// `cancel` must be null, borrowed for this call, or retained and still owned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_cancel_is_cancelled(cancel: *const GufoHttpCancel) -> c_int {
    guard(0, || {
        if cancel.is_null() {
            return 0;
        }
        // SAFETY: the caller keeps the flag alive for this call.
        c_int::from(unsafe { &*cancel }.is_cancelled())
    })
}

/// # Safety
/// `cancel` must be null, borrowed for this call, or retained and still owned.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_cancel_retain(
    cancel: *const GufoHttpCancel,
) -> *const GufoHttpCancel {
    guard(std::ptr::null(), || {
        if !cancel.is_null() {
            // SAFETY: the transport supplies Arc::as_ptr and the caller
            // guarantees a live owner throughout this call.
            unsafe { Arc::increment_strong_count(cancel) };
        }
        cancel
    })
}

/// # Safety
/// `cancel` must be null or a reference owned through `gufo_http_cancel_retain`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_cancel_release(cancel: *const GufoHttpCancel) {
    guard((), || {
        if !cancel.is_null() {
            // SAFETY: the caller transfers one retained strong reference.
            unsafe { Arc::decrement_strong_count(cancel) };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(unsafe_code)]
    fn retained_cancel_keeps_the_shared_flag_alive() {
        let (_shutdown, stopped) = tokio::sync::watch::channel(false);
        let transport = Arc::new(GufoHttpCancel::new(stopped));
        let lifetime = Arc::downgrade(&transport);
        // SAFETY: the transport owns the borrowed flag during retain, and
        // each later query uses the retained strong reference.
        unsafe {
            let retained = gufo_http_cancel_retain(Arc::as_ptr(&transport));
            assert!(!retained.is_null());
            assert_eq!(gufo_http_cancel_is_cancelled(retained), 0);
            transport.cancel();
            drop(transport);
            assert_eq!(gufo_http_cancel_is_cancelled(retained), 1);
            gufo_http_cancel_release(retained);
        }
        assert!(lifetime.upgrade().is_none());
    }

    #[test]
    fn a_server_stop_cancels_every_request_at_once() {
        let (shutdown, stopped) = tokio::sync::watch::channel(false);
        let requests = [(); 3].map(|()| GufoHttpCancel::new(stopped.clone()));
        requests[0].cancel();
        assert_eq!(requests.each_ref().map(GufoHttpCancel::is_cancelled), [true, false, false]);
        // No connection has dropped its request yet.
        assert!(shutdown.send(true).is_ok());
        assert!(requests.iter().all(GufoHttpCancel::is_cancelled));
    }
}

/// # Safety
/// `session` must be null or valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ws_session_is_closed(session: *const GufoWsSession) -> c_int {
    guard(1, || {
        if session.is_null() {
            return 1;
        }
        // SAFETY: caller guarantees `session` is valid.
        c_int::from(unsafe { &*session }.is_closed())
    })
}

/// # Safety
/// `host` must be valid for `host_len` bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_loading_responder_start(
    host: *const u8,
    host_len: usize,
    port: c_int,
) -> *mut GufoLoadingResponder {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: caller guarantees `host` is valid for `host_len`.
        let bytes = unsafe { input(host, host_len) }?;
        let Ok(host_str) = std::str::from_utf8(bytes) else {
            return None;
        };
        Some(match GufoLoadingResponder::start(host_str, port) {
            Some(r) => Box::into_raw(Box::new(r)),
            None => std::ptr::null_mut(),
        })
    })
}

/// # Safety
/// `responder` must be null or valid; `message` must be valid for `message_len`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_loading_responder_set_progress(
    responder: *mut GufoLoadingResponder,
    progress: f64,
    message: *const u8,
    message_len: usize,
) {
    guard((), || {
        if responder.is_null() {
            return;
        }
        // SAFETY: caller guarantees `message` is valid for `message_len`.
        let Some(bytes) = (unsafe { input(message, message_len) }) else {
            return;
        };
        let msg = std::str::from_utf8(bytes).unwrap_or("");
        // SAFETY: caller guarantees `responder` is valid.
        unsafe { &*responder }.set_progress(progress, msg);
    });
}

/// # Safety
/// `responder` must be null or valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_loading_responder_stop(responder: *mut GufoLoadingResponder) {
    guard((), || {
        if !responder.is_null() {
            // SAFETY: caller guarantees `responder` is valid; `stop` takes `&self`.
            unsafe { &*responder }.stop();
        }
    });
}

gufo_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `gufo_loading_responder_start`.
    gufo_loading_responder_free(GufoLoadingResponder)
}
