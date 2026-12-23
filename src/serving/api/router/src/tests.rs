//! Limits, timeouts and shutdown hold alike for a route answered in Rust and
//! one that falls through to C++. `http_replies_test` covers the replies.

use crate::app::Api;
use crate::ffi::{GufoApiHost, GufoApiJobs, GufoApiModelFn, GufoApiRequestLog};
use crate::host::{Host, view};
use bytes::Bytes;
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpRequestView, GufoHttpResponder, GufoHttpServer,
    GufoHttpServerConfig, GufoHttpSliceView, gufo_http_server_port, gufo_http_server_run,
    gufo_http_server_stop,
};
use std::ffi::{c_int, c_void};
use std::hint::black_box;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A route answered in Rust and one that is not; both wait at the gate.
const ROUTES: [&str; 2] = ["/ready", "/unported"];
const LONG: Duration = Duration::from_secs(20);

#[derive(Default)]
struct State {
    held: bool,
    waiting: usize,
    served: usize,
}

/// Holds handlers while closed.
#[derive(Default)]
struct Gate {
    state: Mutex<State>,
    changed: Condvar,
}

impl Gate {
    fn hold(&self, held: bool) {
        self.state.lock().unwrap().held = held;
        self.changed.notify_all();
    }

    fn pass(&self) {
        let mut state = self.state.lock().unwrap();
        state.waiting += 1;
        self.changed.notify_all();
        state = self.changed.wait_while(state, |state| state.held).unwrap();
        state.waiting -= 1;
        state.served += 1;
        self.changed.notify_all();
    }

    fn wait(&self, ready: impl Fn(&State) -> bool) {
        let state = self.state.lock().unwrap();
        let (_state, timeout) =
            self.changed.wait_timeout_while(state, LONG, |state| !ready(state)).unwrap();
        assert!(!timeout.timed_out());
    }
}

/// Uses 6 MiB of the 8 MiB of stack a handler has; the runtime's default is 2.
fn use_deep_stack(start: usize) {
    let frame = black_box([0u8; 16 << 10]);
    let here = frame.as_ptr().addr();
    if start.abs_diff(here) < 6 << 20 {
        use_deep_stack(start);
    }
    black_box(&frame);
}

#[allow(unsafe_code)]
fn enter(context: *mut c_void) {
    // SAFETY: the context is the server's gate, alive until the server is dropped.
    unsafe { &*context.cast::<Gate>() }.pass();
    let start = 0u8;
    use_deep_stack((&raw const start).addr());
}

#[allow(unsafe_code)]
extern "C" fn handle(
    context: *mut c_void,
    _request: *const GufoHttpRequestView,
    responder: *mut GufoHttpResponder,
) {
    enter(context);
    // SAFETY: the transport passes a responder valid for this call.
    let responder = unsafe { &mut *responder };
    responder.respond_buffered(200, Vec::new(), Bytes::from_static(b"unported"));
}

extern "C" fn device_lost(_: *mut c_void) -> c_int {
    0
}
extern "C" fn jobs(_: *mut c_void, _: *mut GufoApiJobs) {}
extern "C" fn ready(
    context: *mut c_void,
    model: GufoHttpBytesSink,
    _: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    enter(context);
    model.unwrap()(out, b"m".as_ptr(), 1);
    1
}
extern "C" fn models(
    _: *mut c_void,
    _: GufoApiModelFn,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    0
}
extern "C" fn log_enabled(_: *mut c_void, _: u32) -> c_int {
    0
}
extern "C" fn log(_: *mut c_void, _: u32, _: GufoHttpSliceView, _: GufoHttpSliceView) {}
extern "C" fn log_request(_: *mut c_void, _: *const GufoApiRequestLog) {}

struct Server {
    server: Arc<GufoHttpServer>,
    gate: Arc<Gate>,
    port: u16,
    run: Option<JoinHandle<()>>,
}

#[allow(unsafe_code)]
impl Server {
    fn start(max_connections: usize) -> Self {
        Self::with_body_limit(max_connections, 1024)
    }

    fn with_body_limit(max_connections: usize, max_request_body_bytes: usize) -> Self {
        let gate = Arc::new(Gate::default());
        let table = GufoApiHost {
            context: Arc::as_ptr(&gate).cast_mut().cast(),
            device_lost_message: view(b"lost"),
            handle: Some(handle),
            device_lost: Some(device_lost),
            jobs: Some(jobs),
            ready: Some(ready),
            models: Some(models),
            props: None,
            slots: None,
            metrics: None,
            log_enabled: Some(log_enabled),
            log: Some(log),
            log_request: Some(log_request),
        };
        let address = "127.0.0.1";
        let config = GufoHttpServerConfig {
            host: address.as_ptr(),
            host_len: address.len(),
            port: 0,
            max_request_body_bytes,
            max_connections,
            sse_heartbeat_interval_ms: 1000,
            keep_alive: 1,
            keep_alive_idle_timeout_ms: 200,
            max_requests_per_connection: 3,
            write_stall_timeout_ms: 0,
        };
        // SAFETY: the callbacks are static, and `Server` keeps the gate.
        let host = unsafe { Host::new(&table) }.unwrap();
        // SAFETY: the address is a static string.
        let server = unsafe { GufoHttpServer::with_application(&config, Arc::new(Api::new(host))) };
        let server = Arc::new(server.unwrap());
        // SAFETY: the server is alive; so for the calls below.
        let port = unsafe { gufo_http_server_port(Arc::as_ptr(&server)) };
        let running = Arc::clone(&server);
        let run = std::thread::spawn(move || {
            // SAFETY: as above.
            assert_eq!(unsafe { gufo_http_server_run(Arc::as_ptr(&running).cast_mut()) }, 0);
        });
        Self { server, gate, port: u16::try_from(port).unwrap(), run: Some(run) }
    }

    fn stop(&self) {
        // SAFETY: the server is alive.
        unsafe { gufo_http_server_stop(Arc::as_ptr(&self.server).cast_mut()) };
    }

    fn send(&self, request: &str) -> TcpStream {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(LONG)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream
    }

    fn get(&self, path: &str) -> TcpStream {
        self.send(&format!("GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"))
    }

    /// The status of `path` once a connection is free for it.
    fn status_when_free(&self, path: &str) -> u16 {
        let start = Instant::now();
        loop {
            let status = status(self.get(path));
            if status != 503 || start.elapsed() > LONG {
                return status;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.gate.hold(false);
        self.stop();
        if let Some(run) = self.run.take() {
            let _ = run.join();
        }
    }
}

/// Everything until the connection closes.
fn read(mut stream: TcpStream) -> String {
    let mut reply = Vec::new();
    if let Err(error) = stream.read_to_end(&mut reply) {
        assert_eq!(error.kind(), ErrorKind::ConnectionReset);
    }
    String::from_utf8(reply).unwrap()
}

fn status(stream: TcpStream) -> u16 {
    read(stream).split(' ').nth(1).map_or(0, |status| status.parse().unwrap())
}

#[test]
fn the_connection_limit_counts_running_handlers() {
    for path in ROUTES {
        let server = Server::start(2);
        server.gate.hold(true);
        let held = [server.get(path), server.get(path)];
        server.gate.wait(|state| state.waiting == 2);
        for other in ROUTES {
            assert_eq!(status(server.get(other)), 503, "{other} beside {path}");
        }
        server.gate.hold(false);
        for stream in held {
            assert_eq!(status(stream), 200, "{path}");
        }
        assert_eq!(server.status_when_free(path), 200);
    }
}

#[test]
fn a_client_that_leaves_keeps_its_place_until_the_handler_returns() {
    for path in ROUTES {
        let server = Server::start(1);
        server.gate.hold(true);
        let client = server.get(path);
        server.gate.wait(|state| state.waiting == 1);
        client.shutdown(Shutdown::Both).unwrap();
        drop(client);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(status(server.get(path)), 503, "{path}");
        server.gate.hold(false);
        assert_eq!(server.status_when_free(path), 200, "{path}");
    }
}

#[test]
fn refused_requests_reach_no_handler() {
    let server = Server::start(4);
    for path in ROUTES {
        let large = format!("POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: 1025\r\n\r\n");
        assert_eq!(status(server.send(&large)), 413, "{path}");
        let fields = "X-A: 1\r\n".repeat(101);
        let many = format!("GET {path} HTTP/1.1\r\nHost: t\r\n{fields}\r\n");
        assert_eq!(status(server.send(&many)), 431, "{path}");
    }
    assert_eq!(server.gate.state.lock().unwrap().served, 0);
}

#[test]
fn connections_close_when_idle_and_after_their_last_request() {
    for path in ROUTES {
        let server = Server::start(4);
        let request = format!("GET {path} HTTP/1.1\r\nHost: t\r\n\r\n");
        let start = Instant::now();
        let reply = read(server.send(&request));
        assert!(reply.starts_with("HTTP/1.1 200 "), "{path}: {reply}");
        assert!(start.elapsed() >= Duration::from_millis(200), "{path}");
        let replies = read(server.send(&request.repeat(5)));
        assert_eq!(replies.matches("HTTP/1.1 200 ").count(), 3, "{path}: {replies}");
    }
}

#[test]
fn stopping_waits_for_running_handlers() {
    for path in ROUTES {
        let mut server = Server::start(4);
        server.gate.hold(true);
        let client = server.get(path);
        server.gate.wait(|state| state.waiting == 1);
        server.stop();
        let run = server.run.take().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!run.is_finished(), "{path}");
        assert!(TcpStream::connect(("127.0.0.1", server.port)).is_err(), "{path}");
        server.gate.hold(false);
        run.join().unwrap();
        assert_eq!(server.gate.state.lock().unwrap().served, 1, "{path}");
        drop(client);
    }
}

/// Resident memory of this process.
#[cfg(target_os = "linux")]
fn resident_kib() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:")).unwrap();
    line.trim().trim_end_matches(" kB").parse().unwrap()
}

#[test]
fn announced_bodies_that_never_arrive_use_no_memory() {
    const CLIENTS: usize = 128;
    for path in ROUTES {
        let server = Server::with_body_limit(CLIENTS, 128 << 20);
        let announce =
            format!("POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n", 128 << 20);
        #[cfg(target_os = "linux")]
        let before = resident_kib();
        let clients: Vec<_> = (0..CLIENTS).map(|_| server.send(&announce)).collect();
        // The limit counts them all, so one more is refused.
        let start = Instant::now();
        while status(server.get(path)) != 503 {
            assert!(start.elapsed() < LONG, "{path}");
        }
        std::thread::sleep(Duration::from_millis(100));
        // Their buffers claim 512 MiB of address space.
        #[cfg(target_os = "linux")]
        {
            let grown = resident_kib().saturating_sub(before);
            println!("{path}: {CLIENTS} clients, {grown} KiB resident");
            assert!(grown < 64 << 10, "{path}: {grown} KiB");
        }
        drop(clients);
        assert_eq!(server.status_when_free(path), 200, "{path}");
    }
}
