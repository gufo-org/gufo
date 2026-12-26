//! The order in which a server listens, stops and ends, with a process of the
//! test's own. The real process is in tests/cli/dispatch/serve/server_program_test.py.
#![allow(unsafe_code)]

use crate::serve::{GufoServedModel, GufoServerProcess, serve, serve_on};
use crate::tests::table;
use gufo_ffi::input;
use gufo_http_server::{
    Application, Exchange, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView, ReplyFuture,
};
use http::Request;
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Set once the server listens.
static SIGNAL: AtomicI32 = AtomicI32::new(0);

/// The tests share the process of the callbacks, so one runs at a time.
fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    let alone = ALONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    SEEN.lock().unwrap().clear();
    SIGNAL.store(0, Ordering::SeqCst);
    alone
}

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
    let _alone = alone();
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

/// Panics where the listener asks it for a lost device.
struct Panics;

impl Application for Panics {
    fn call(&self, _: Request<Exchange>) -> ReplyFuture {
        unreachable!("no request comes")
    }

    fn device_lost(&self) -> bool {
        // Unlike `panic!` without a backtrace: that takes over 100 MiB, and
        // another test measures the memory of this process.
        std::panic::resume_unwind(Box::new("the listener's own"))
    }

    fn liveness(&self) -> Option<Vec<u8>> {
        None
    }
}

#[test]
fn a_server_that_fails_is_no_normal_stop() {
    let _alone = alone();
    let mut model = served("127.0.0.1", 0);
    // Without a signal, or it could stop the server before that fails.
    model.process.signal = None;
    // SAFETY: the callbacks are static, and so is the address.
    let start = |app| unsafe { GufoHttpServer::with_application(&model.config, app) }.unwrap();
    let ran = start(Arc::new(Panics));
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ran.run())).is_err());
    for (server, why) in [
        (start(Arc::new(Panics)), "the HTTP server panicked"),
        (ran, "HTTP server has already been run"),
    ] {
        // SAFETY: as above.
        assert_eq!(limited(|| unsafe { serve_on(server, &model) }), Ok(1));
        let seen = std::mem::take(&mut *SEEN.lock().unwrap());
        let failed = format!("3 event=server_failed exit_status=1 reason={why}");
        assert_eq!(seen.last(), Some(&failed), "{seen:?}");
        assert!(!seen.contains(&"stopped".to_owned()), "{seen:?}");
    }
}

unsafe extern "C" fn lost(_: *mut c_void) -> bool {
    true
}

#[test]
fn a_lost_device_comes_before_a_failed_server() {
    const SERVE: &str = "GUFO_TEST_SERVE_LOST";
    let _alone = alone();
    if std::env::var_os(SERVE).is_none() {
        // The loss ends the process, so the server runs in one of its own.
        let ended = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "serve_tests::a_lost_device_comes_before_a_failed_server"])
            .env(SERVE, "1")
            .output()
            .unwrap();
        assert_eq!(ended.status.code(), Some(75), "{ended:?}");
        return;
    }
    let mut model = served("127.0.0.1", 0);
    model.process.signal = None;
    model.device_lost = Some(lost);
    // SAFETY: the callbacks are static, and so is the address.
    let server = unsafe { GufoHttpServer::with_application(&model.config, Arc::new(Panics)) };
    // SAFETY: as above.
    let ended = limited(|| unsafe { serve_on(server.unwrap(), &model) });
    unreachable!("the server ended with {ended:?}");
}
