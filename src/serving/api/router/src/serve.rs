//! `gufo serve` once its model is loaded: the listener, the signals, a lost
//! device, and how the process ends.

use crate::ffi::{GufoApiHost, start};
use crate::host::Host;
use gufo_ffi::{guard, guard_or, input};
use gufo_http_server::{GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{Builder, sleep};
use std::time::{Duration, Instant};

/// Exit status after the GPU context is lost (EX_TEMPFAIL). Only a new process
/// recovers, so a supervisor must restart it.
const DEVICE_LOST: c_int = 75;
/// Exit status after the HTTP server failed.
const FAILED: c_int = 1;
/// How long the shutdown after a lost device may take: joining requests or
/// freeing device memory may block on the dead device.
const LOST_LIMIT: Duration = Duration::from_secs(10);
/// How long requests may still answer once the device is lost.
const ANSWER_LIMIT: Duration = Duration::from_secs(1);
const POLL: Duration = Duration::from_millis(50);

const INFO: u32 = 1;
const ERROR: u32 = 3;

/// What the server needs of its process.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoServerProcess {
    pub handle_signals: Option<unsafe extern "C" fn(on: bool)>,
    pub signal: Option<unsafe extern "C" fn() -> c_int>,
    pub raise_signal: Option<unsafe extern "C" fn()>,
    pub signal_handled: Option<unsafe extern "C" fn()>,
    pub monotonic_us: Option<unsafe extern "C" fn() -> i64>,
    pub log: Option<
        unsafe extern "C" fn(level: u32, component: GufoHttpSliceView, text: GufoHttpSliceView),
    >,
}

/// A loaded model and the routes that serve it.
#[repr(C)]
pub struct GufoServedModel {
    pub routes: GufoApiHost,
    pub config: GufoHttpServerConfig,
    pub process: GufoServerProcess,
    pub context: *mut c_void,
    pub device_lost: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub stopped: Option<unsafe extern "C" fn(context: *mut c_void)>,
}

/// Set by `gufo_api_device_lost`. The loss ends the process, so one flag does.
static LOST: AtomicBool = AtomicBool::new(false);

fn exit_now() -> ! {
    #[allow(unsafe_code)]
    unsafe extern "C" {
        fn _exit(status: c_int) -> !;
    }
    // Releasing model state on a lost device crashes; the kernel reclaims it.
    // SAFETY: ends the process without running any of its destructors.
    #[allow(unsafe_code)]
    unsafe {
        _exit(DEVICE_LOST)
    }
}

#[allow(unsafe_code)]
impl GufoServerProcess {
    fn log(&self, level: u32, text: &str) {
        let view = |text: &str| GufoHttpSliceView { data: text.as_ptr(), len: text.len() };
        if let Some(log) = self.log {
            // SAFETY: the texts are valid for the call.
            unsafe { log(level, view("server"), view(text)) }
        }
    }

    /// The signal that asked the server to stop, or 0.
    fn signal(&self) -> c_int {
        // SAFETY: the callback takes nothing and is valid for the process.
        self.signal.map_or(0, |signal| unsafe { signal() })
    }

    /// Stops the server after a signal or a lost device, until `done`.
    fn watch(&self, server: &GufoHttpServer, done: &AtomicBool) {
        let mut lost_since = None;
        while !done.load(Ordering::Acquire) {
            // The request that found the loss still answers.
            if LOST.load(Ordering::Acquire) {
                let since = *lost_since.get_or_insert_with(Instant::now);
                if (!server.is_answering() || since.elapsed() >= ANSWER_LIMIT)
                    && let Some(raise) = self.raise_signal
                {
                    // SAFETY: as in `signal`.
                    unsafe { raise() }
                }
            }
            let signal = self.signal();
            if signal != 0 {
                self.log(INFO, &format!("event=shutdown_requested signal={signal}"));
                gufo_peers::set_state(gufo_peers::State::Stopping);
                server.stop();
                if let Some(handled) = self.signal_handled {
                    // SAFETY: as in `signal`.
                    unsafe { handled() }
                }
                return;
            }
            sleep(POLL);
        }
    }
}

/// Handles signals while it lives.
struct Signals(unsafe extern "C" fn(on: bool));

#[allow(unsafe_code)]
impl Signals {
    fn new(handle: unsafe extern "C" fn(on: bool)) -> Self {
        // SAFETY: the callback is valid for the process.
        unsafe { handle(true) }
        Self(handle)
    }
}

#[allow(unsafe_code)]
impl Drop for Signals {
    fn drop(&mut self) {
        // SAFETY: as in `new`.
        unsafe { (self.0)(false) }
    }
}

/// Serves until a signal, or `stop` from elsewhere, ended the last request, or
/// until the server failed, which is the inner result.
fn run(
    server: &GufoHttpServer,
    host: &str,
    config: &GufoHttpServerConfig,
    process: &GufoServerProcess,
) -> Result<Result<(), String>, String> {
    let signals = process.handle_signals.map(Signals::new);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        if signals.is_some() {
            let watch = || process.watch(server, &done);
            Builder::new()
                .name("signals".to_owned())
                .spawn_scoped(scope, watch)
                .map_err(|error| format!("cannot watch for signals: {error}"))?;
        }
        // SAFETY: the callback is valid for the process.
        #[allow(unsafe_code)]
        let now = process.monotonic_us.map_or(0, |now| unsafe { now() });
        let host = if host.contains(':') { format!("[{host}]") } else { host.to_owned() };
        process.log(
            INFO,
            &format!(
                "event=listening monotonic_us={now} address=http://{host}:{} max_connections={} \
                 max_body_bytes={}",
                server.port(),
                config.max_connections,
                config.max_request_body_bytes
            ),
        );
        gufo_peers::set_state(gufo_peers::State::Ready);
        // The watch ends even if the server panics.
        let ended = guard(Err("the HTTP server panicked".to_owned()), || server.run());
        done.store(true, Ordering::Release);
        Ok(ended)
    })
}

/// Serves a loaded model until the process should end. The exit status, 1 after
/// the server failed, or why it did not start.
///
/// # Safety
/// `served` and what it points to are valid for the call, from any thread.
#[allow(unsafe_code)]
pub unsafe fn serve(served: &GufoServedModel) -> Result<c_int, String> {
    // SAFETY: as the caller guarantees.
    let server = unsafe { start(&served.config, &served.routes) }?;
    // SAFETY: as the caller guarantees.
    unsafe { serve_on(server, served) }
}

/// `serve` on a server that has its listener.
///
/// # Safety
/// As for `serve`.
#[allow(unsafe_code)]
pub(crate) unsafe fn serve_on(
    server: GufoHttpServer,
    served: &GufoServedModel,
) -> Result<c_int, String> {
    let GufoServedModel { routes, config, process, .. } = served;
    // SAFETY: as the caller guarantees.
    let host = unsafe { input(config.host, config.host_len) };
    let host = String::from_utf8_lossy(host.unwrap_or_default());
    let ended = run(&server, &host, config, process)?;
    // Joins every request thread, also those a failed server left, so no
    // callback of a route outlives it.
    drop(server);
    // The models are asked as well: a signal from outside can stop the server
    // after a job or the scheduler recorded the loss but before a request or
    // the listener reported it.
    // SAFETY: as the caller guarantees.
    let jobs_lost = unsafe { Host::new(routes) }.is_some_and(|host| host.models_lost());
    // SAFETY: as the caller guarantees.
    let model_lost = served.device_lost.is_some_and(|lost| unsafe { lost(served.context) });
    if LOST.load(Ordering::Acquire) || jobs_lost || model_lost {
        exit_now();
    }
    if let Err(why) = ended {
        // Not a normal stop: `stopped` stays uncalled, and the caller unloads.
        process.log(ERROR, &format!("event=server_failed exit_status={FAILED} reason={why}"));
        return Ok(FAILED);
    }
    if let Some(stopped) = served.stopped {
        // SAFETY: as the caller guarantees.
        unsafe { stopped(served.context) }
    }
    Ok(0)
}

/// # Safety
/// `server`, `config` and `process` are valid, `server` until the call ends.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_server_run(
    server: *const GufoHttpServer,
    config: *const GufoHttpServerConfig,
    process: *const GufoServerProcess,
) {
    guard((), || {
        // SAFETY: as the caller guarantees.
        let Some((server, config, process)) = (unsafe {
            server.as_ref().and_then(|server| Some((server, config.as_ref()?, process.as_ref()?)))
        }) else {
            return;
        };
        // SAFETY: as above; the address is part of the configuration.
        let host = unsafe { input(config.host, config.host_len) }.unwrap_or_default();
        let _ = run(server, &String::from_utf8_lossy(host), config, process);
    });
}

/// # Safety
/// `served` is valid for the call, as `serve` needs it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_serve(served: *const GufoServedModel) -> c_int {
    guard_or(1, || {
        // SAFETY: as the caller guarantees.
        unsafe { serve(served.as_ref()?) }.ok()
    })
}

/// # Safety
/// `process` is valid until the process ends.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_device_lost(process: *const GufoServerProcess) {
    guard((), || {
        LOST.store(true, Ordering::Release);
        // Arm the limit before logging or shutdown: neither a blocked log sink
        // nor a dead-device join may prevent the forced exit.
        let limit = || {
            sleep(LOST_LIMIT);
            exit_now()
        };
        if Builder::new().name("device-lost".to_owned()).spawn(limit).is_err() {
            exit_now();
        }
        // SAFETY: as the caller guarantees.
        let Some(process) = (unsafe { process.as_ref() }) else { return };
        process.log(
            ERROR,
            &format!(
                "event=device_lost_shutdown exit_status={DEVICE_LOST} timeout_s={}",
                LOST_LIMIT.as_secs()
            ),
        );
    });
}
