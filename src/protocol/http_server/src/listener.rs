//! TCP listener, tokio runtime, accept loop, connection limit enforcement,
//! periodic device-loss polling, and graceful shutdown.

use std::net::TcpListener as StdTcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::net::TcpListener;
use tokio::runtime::{Builder, Runtime};
use tokio::sync::watch;

use crate::connection::{
    ConnSlot, ConnectionContext, ConnectionOptions, ConnectionTracker, LivenessProbes,
    reject_overloaded, serve_connection, serve_liveness_probe,
};
use crate::platform::{bind_tcp_listener, is_addr_in_use, parse_listen_address};

/// Stack of the threads that run handlers. Synchronous model code runs on
/// them; it had 8 MiB on the C++ server's threads, and tokio gives 2 MiB. Only
/// the pages a handler touches use memory.
const HANDLER_STACK_BYTES: usize = 8 << 20;

pub struct GufoHttpServer {
    runtime: Runtime,
    listener: Mutex<Option<StdTcpListener>>,
    port: u16,
    options: Arc<ConnectionOptions>,
    stopped: Arc<AtomicBool>,
    shutdown_tx: watch::Sender<bool>,
    tracker: Arc<ConnectionTracker>,
}

impl GufoHttpServer {
    pub(crate) fn start(host: &str, port: i32, options: ConnectionOptions) -> Result<Self, String> {
        let port_u16 = u16::try_from(port).map_err(|_| {
            "host must be an IPv4 or IPv6 address and port must be between 0 and 65535".to_string()
        })?;
        let addr = parse_listen_address(host, port_u16).ok_or_else(|| {
            "host must be an IPv4 or IPv6 address and port must be between 0 and 65535".to_string()
        })?;
        let std_listener = bind_tcp_listener(addr, 128).map_err(|err| {
            let mut msg = format!("bind() failed on {host}:{port_u16} ({err})");
            if is_addr_in_use(&err) {
                msg.push_str(": the port is already in use, another server (gufo?) listens on it");
            }
            msg
        })?;
        let bound_port =
            std_listener.local_addr().map_err(|err| format!("getsockname() failed: {err}"))?.port();

        let runtime = Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("gufo-http")
            .thread_stack_size(HANDLER_STACK_BYTES)
            .enable_io()
            .enable_time()
            .build()
            .map_err(|err| format!("failed to start tokio runtime: {err}"))?;

        let (shutdown_tx, _) = watch::channel(false);

        Ok(Self {
            runtime,
            listener: Mutex::new(Some(std_listener)),
            port: bound_port,
            options: Arc::new(options),
            stopped: Arc::new(AtomicBool::new(false)),
            shutdown_tx,
            tracker: Arc::new(ConnectionTracker::new()),
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn run(&self) -> Result<(), String> {
        let std_listener = {
            let mut guard =
                self.listener.lock().map_err(|_| "listener lock poisoned".to_string())?;
            guard.take().ok_or_else(|| "HTTP server has already been run".to_string())?
        };

        let stopped = Arc::clone(&self.stopped);
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let tracker = Arc::clone(&self.tracker);
        let options = Arc::clone(&self.options);
        let handle = self.runtime.handle().clone();
        let probes = Arc::new(LivenessProbes::default());

        self.runtime.block_on(async move {
            let listener = TcpListener::from_std(std_listener)
                .map_err(|err| format!("configure HTTP listener: {err}"))?;

            let mut device_tick = tokio::time::interval(Duration::from_millis(100));
            device_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            while !*shutdown_rx.borrow() && !stopped.load(Ordering::Acquire) {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        break;
                    }
                    _ = device_tick.tick() => {
                        let _ = options.application.device_lost();
                    }
                    accepted = listener.accept() => {
                        let Ok((stream, peer_addr)) = accepted else {
                            if stopped.load(Ordering::Acquire) {
                                break;
                            }
                            continue;
                        };
                        if stopped.load(Ordering::Acquire) {
                            break;
                        }
                        match tracker.try_admit(options.max_connections) {
                            Some((conn_id, evict)) => {
                                let ctx = ConnectionContext {
                                    slot: Arc::new(ConnSlot::new(Arc::clone(&tracker), conn_id)),
                                    evict,
                                    shutdown: shutdown_rx.clone(),
                                    options: Arc::clone(&options),
                                    runtime: handle.clone(),
                                };
                                tokio::spawn(async move {
                                    serve_connection(stream, Some(peer_addr), ctx).await;
                                });
                            }
                            // No lane free: the connection may still be a
                            // liveness poll, which has to be answerable on a
                            // busy server, so it is judged outside the tracker,
                            // in a slot taken here - before the task exists -
                            // so the drain below can never miss it.
                            None => match probes.try_acquire() {
                                Some(slot) => {
                                    let application = Arc::clone(&options.application);
                                    tokio::spawn(serve_liveness_probe(stream, application, slot));
                                }
                                None => {
                                    tokio::spawn(reject_overloaded(stream));
                                }
                            },
                        }
                    }
                }
            }
            // Like the joins of the C++ transport, return only once every
            // connection and the handlers it started have finished, so no
            // handler or device-loss hook outlives `run`.
            drop(listener);
            while !tracker.is_empty() || !probes.is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Ok(())
        })
    }

    /// Whether a request is being answered, or a connection may bring one.
    pub fn is_answering(&self) -> bool {
        self.tracker.is_answering()
    }

    pub fn stop(&self) {
        // Every connection task watches the shutdown flag and closes at once,
        // or as soon as an answer finished before is written.
        if !self.stopped.swap(true, Ordering::AcqRel) {
            let _ = self.shutdown_tx.send(true);
        }
    }
}

impl Drop for GufoHttpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::{Application, Exchange, ReplyFuture};
    use bytes::Bytes;
    use http::Request;
    use http_body_util::BodyExt;
    use socket2::SockRef;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Instant;

    /// More than the sockets of a connection hold.
    const LARGE: usize = 32 << 20;

    /// A stream that fits into the buffer of a connection, but not into its
    /// socket with a `SMALL` send buffer.
    const STREAM: usize = 384 << 10;
    const SMALL: usize = 16 << 10;

    /// Answers `/large` at once, `/pieces` as a stream, and anything else after
    /// the stop.
    struct Answers {
        large: Bytes,
        began: Mutex<Sender<()>>,
    }

    impl Application for Answers {
        fn call(&self, request: Request<Exchange>) -> ReplyFuture {
            let (head, exchange) = request.into_parts();
            let (large, began) = (self.large.clone(), self.began.lock().unwrap().clone());
            let reply = exchange.run(head, move |request, responder| {
                if request.path() == "/pieces" {
                    responder.respond_stream(200, Vec::new(), false, |write| {
                        large[..STREAM].chunks(64 << 10).all(write)
                    });
                    // The client may be gone by now.
                    let _ = began.send(());
                    return;
                }
                began.send(()).unwrap();
                while request.path() != "/large" && !request.cancel.is_cancelled() {
                    std::thread::yield_now();
                }
                responder.respond_buffered(200, Vec::new(), large);
            });
            Box::pin(async move { reply.await.map(|body| body.map_err(Into::into).boxed_unsync()) })
        }

        fn device_lost(&self) -> bool {
            false
        }

        fn liveness(&self) -> Option<Vec<u8>> {
            None
        }
    }

    /// Runs a server for `clients` connections while `test` uses it. A request
    /// tells `test` that it began, or for `/pieces` that it ended.
    fn served<T>(
        clients: usize,
        send_buffer: Option<usize>,
        test: impl FnOnce(&GufoHttpServer, &Receiver<()>) -> T,
    ) -> T {
        let (began, begins) = channel();
        let answers = Answers { large: vec![b'x'; LARGE].into(), began: Mutex::new(began) };
        let options = ConnectionOptions {
            max_request_body_bytes: 0,
            max_connections: clients,
            sse_heartbeat_interval: Duration::ZERO,
            keep_alive: true,
            keep_alive_idle_timeout: Duration::from_secs(20),
            max_requests_per_connection: 9,
            write_stall_timeout: Duration::from_secs(20),
            application: Arc::new(answers),
        };
        let server = GufoHttpServer::start("127.0.0.1", 0, options).unwrap();
        if let Some(size) = send_buffer {
            // Its connections inherit it.
            let listener = server.listener.lock().unwrap();
            SockRef::from(listener.as_ref().unwrap()).set_send_buffer_size(size).unwrap();
        }
        std::thread::scope(|scope| {
            let run = scope.spawn(|| server.run());
            let made = test(&server, &begins);
            run.join().unwrap().unwrap();
            made
        })
    }

    fn send(server: &GufoHttpServer, request: &str, keep: &str) -> TcpStream {
        let mut client = TcpStream::connect(("127.0.0.1", server.port())).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(client, "GET {request}\r\nHost: t\r\nConnection: {keep}\r\n\r\n").unwrap();
        client
    }

    /// Stops a server while its clients have one request each, and returns
    /// what `then` makes of them and how long the server took to end.
    fn stopped<T>(
        paths: &[&str],
        keep: &str,
        then: impl FnOnce(Vec<TcpStream>) -> T,
    ) -> (T, Duration) {
        let mut start = Instant::now();
        let made = served(paths.len(), None, |server, begins| {
            let clients = paths.iter().map(|path| {
                let client = send(server, &format!("{path} HTTP/1.1"), keep);
                begins.recv().unwrap();
                if *path == "/large" {
                    // The answer has begun.
                    client.peek(&mut [0]).unwrap();
                }
                client
            });
            let clients = clients.collect();
            server.stop();
            start = Instant::now();
            then(clients)
        });
        (made, start.elapsed())
    }

    fn read(mut client: TcpStream) -> usize {
        let mut reply = Vec::new();
        let _ = client.read_to_end(&mut reply);
        reply.windows(4).position(|end| end == b"\r\n\r\n").map_or(0, |at| reply.len() - at - 4)
    }

    #[test]
    fn only_a_finished_answer_is_written_after_the_stop() {
        for keep in ["close", "keep-alive"] {
            let (sizes, took) = stopped(&["/large", "/late", "/large"], keep, |clients| {
                std::thread::sleep(Duration::from_millis(100));
                clients.into_iter().map(read).collect::<Vec<_>>()
            });
            assert_eq!(sizes, [LARGE, 0, LARGE], "{keep}");
            assert!(took < Duration::from_secs(2), "{keep}: {took:?}");
        }
    }

    /// Its end is the end of the connection, although the client asks for more.
    #[test]
    fn a_finished_stream_for_an_old_client_is_written_after_the_stop() {
        let size = served(1, Some(SMALL), |server, ended| {
            let client = send(server, "/pieces HTTP/1.0", "keep-alive");
            ended.recv().unwrap();
            // The last pieces leave the queue for the buffer of the connection.
            std::thread::sleep(Duration::from_millis(50));
            server.stop();
            std::thread::sleep(Duration::from_millis(50));
            read(client)
        });
        assert_eq!(size, STREAM);
    }

    #[test]
    fn clients_that_never_read_hold_the_stop_for_two_seconds_together() {
        for keep in ["close", "keep-alive"] {
            let (_clients, took) = stopped(&["/large"; 8], keep, |clients| clients);
            // Windows takes a whole answer into the socket with one send,
            // whatever its size, so nothing may be left to wait for.
            if cfg!(not(windows)) {
                assert!(took >= Duration::from_millis(1900), "{keep}: {took:?}");
            }
            assert!(took < Duration::from_secs(4), "{keep}: {took:?}");
        }
    }
}
