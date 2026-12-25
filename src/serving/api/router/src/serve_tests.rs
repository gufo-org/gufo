//! The order in which a server listens, stops and ends, with a process of the
//! test's own. The real process is in tests/cli/serve/server_program_test.py.
#![allow(unsafe_code)]

use crate::serve::{GufoServedModel, GufoServerProcess, serve};
use crate::tests::table;
use gufo_ffi::input;
use gufo_http_server::{GufoHttpServerConfig, GufoHttpSliceView};
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Set once the server listens.
static SIGNAL: AtomicI32 = AtomicI32::new(0);

fn saw(what: impl Into<String>) {
    SEEN.lock().unwrap().push(what.into());
}

unsafe extern "C" fn handle_signals(on: bool) {
    saw(if on { "signals on" } else { "signals off" });
}

unsafe extern "C" fn signal() -> c_int {
    SIGNAL.load(Ordering::SeqCst)
}

unsafe extern "C" fn raise() {
    saw("raised");
}

unsafe extern "C" fn handled() {
    saw("handled");
}

unsafe extern "C" fn now() -> i64 {
    7
}

unsafe extern "C" fn log(level: u32, component: GufoHttpSliceView, text: GufoHttpSliceView) {
    let [component, text] = [component, text].map(|view| {
        // SAFETY: the server lends both texts for the call.
        let bytes = unsafe { input(view.data, view.len) }.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    });
    assert_eq!(component, "server");
    saw(format!("{level} {text}"));
    // Only now: the server can see the signal at once, on another thread.
    if text.starts_with("event=listening") {
        SIGNAL.store(15, Ordering::SeqCst);
    }
}

unsafe extern "C" fn device_lost(_: *mut c_void) -> bool {
    saw("asked the model");
    false
}

unsafe extern "C" fn stopped(_: *mut c_void) {
    saw("stopped");
}

fn served(host: &'static str, port: c_int) -> GufoServedModel {
    GufoServedModel {
        routes: table(std::ptr::null_mut()),
        config: GufoHttpServerConfig {
            host: host.as_ptr(),
            host_len: host.len(),
            port,
            max_request_body_bytes: 1000,
            max_connections: 2,
            sse_heartbeat_interval_ms: 15_000,
            keep_alive: 1,
            keep_alive_idle_timeout_ms: 5_000,
            max_requests_per_connection: 100,
            write_stall_timeout_ms: 0,
        },
        process: GufoServerProcess {
            handle_signals: Some(handle_signals),
            signal: Some(signal),
            raise_signal: Some(raise),
            signal_handled: Some(handled),
            monotonic_us: Some(now),
            log: Some(log),
        },
        context: std::ptr::null_mut(),
        device_lost: Some(device_lost),
        stopped: Some(stopped),
    }
}

/// Ends the test program if the server does not: a server that ignores the
/// signal would hold the test for ever.
fn limited<T>(call: impl FnOnce() -> T) -> T {
    let (done, end) = channel::<()>();
    std::thread::spawn(move || {
        if end.recv_timeout(Duration::from_secs(20)) == Err(RecvTimeoutError::Timeout) {
            // The test harness would keep what `eprintln!` says.
            let _ = std::io::stderr().write_all(b"the server did not stop within 20 seconds\n");
            std::process::exit(1);
        }
    });
    let result = call();
    drop(done);
    result
}

#[test]
fn a_server_handles_signals_before_it_says_that_it_listens() {
    // A server that does not start leaves the signals alone, and its model
    // does not hear of a stop.
    // SAFETY: the callbacks are static, and so are the addresses.
    let failed = unsafe { serve(&served("192.0.2.1", 0)) }.unwrap_err();
    assert!(failed.starts_with("bind() failed on 192.0.2.1:0"), "{failed}");
    assert_eq!(*SEEN.lock().unwrap(), [""; 0]);

    // SAFETY: as above.
    assert_eq!(limited(|| unsafe { serve(&served("::1", 0)) }), Ok(0));
    let mut seen = std::mem::take(&mut *SEEN.lock().unwrap());
    // The system chose the port.
    let (before, after) = seen[1].split_once("[::1]:").unwrap();
    let (port, after) = after.split_once(' ').unwrap();
    assert_ne!(port.parse::<u16>().unwrap(), 0);
    seen[1] = format!("{before}[::1]:N {after}");
    assert_eq!(
        seen,
        [
            "signals on",
            "1 event=listening monotonic_us=7 address=http://[::1]:N max_connections=2 \
             max_body_bytes=1000",
            "1 event=shutdown_requested signal=15",
            "handled",
            "signals off",
            "asked the model",
            "stopped",
        ]
    );
}
