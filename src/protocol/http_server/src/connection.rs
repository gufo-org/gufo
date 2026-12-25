//! Per-connection hyper HTTP/1.1 driver, request framing checks and keep-alive
//! parking.

use std::collections::HashMap;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::{HeaderValue, Request, Response, StatusCode, Version};
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Limited};
use hyper::body::{Body, Frame, Incoming, SizeHint};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;
use tokio::runtime::Handle;
use tokio::sync::{Notify, watch};
use tokio::time::Sleep;

use crate::application::{Application, BoxError, Exchange, Reply};
use crate::bridge::{GufoHttpCancel, ResponseBody};

/// A request body that stops arriving, or a client that stops reading its
/// response, fails after this long without progress, like the socket timeouts
/// the C++ transport set. `ConnectionOptions::write_stall_timeout` replaces it
/// for responses.
pub(crate) const STALL_TIMEOUT: Duration = Duration::from_secs(120);

pub(crate) struct ConnectionOptions {
    pub(crate) max_request_body_bytes: usize,
    pub(crate) max_connections: usize,
    pub(crate) sse_heartbeat_interval: Duration,
    pub(crate) keep_alive: bool,
    pub(crate) keep_alive_idle_timeout: Duration,
    pub(crate) max_requests_per_connection: usize,
    pub(crate) write_stall_timeout: Duration,
    pub(crate) application: Arc<dyn Application>,
}

struct TrackedConnection {
    serving: bool,
    parked_since: Option<Instant>,
    /// A response ended while only part of the next request head had
    /// arrived: the connection still holds a serving slot while hyper waits
    /// for the rest, which the keep-alive idle timeout bounds.
    waiting_since: Option<Instant>,
    evict: Arc<Notify>,
}

/// Tracks active and parked keep-alive connections to enforce `max_connections`
/// and evict the longest-idle parked connection when a new client arrives.
pub(crate) struct ConnectionTracker {
    next_id: AtomicUsize,
    conns: Mutex<HashMap<usize, TrackedConnection>>,
    /// Running handlers. One still logs its answer after the last byte.
    handlers: AtomicUsize,
}

/// Counts a handler while it lives.
pub(crate) struct RunningHandler(Arc<ConnectionTracker>);

impl Drop for RunningHandler {
    fn drop(&mut self) {
        self.0.handlers.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ConnectionTracker {
    pub(crate) fn new() -> Self {
        Self {
            next_id: AtomicUsize::new(1),
            conns: Mutex::new(HashMap::new()),
            handlers: AtomicUsize::new(0),
        }
    }

    /// Tries to admit a new connection. Returns `Some((id, evict_notify))` if
    /// admitted, or `None` if `max_connections` active connections are already
    /// serving.
    pub(crate) fn try_admit(&self, max_connections: usize) -> Option<(usize, Arc<Notify>)> {
        let mut guard = self.conns.lock().ok()?;
        let serving = guard.values().filter(|c| c.serving).count();
        if serving >= max_connections {
            return None;
        }
        let parked = guard.values().filter(|c| c.parked_since.is_some()).count();
        if serving + parked >= max_connections {
            let oldest_id = guard
                .iter()
                .filter_map(|(&id, c)| c.parked_since.map(|t| (id, t)))
                .min_by_key(|&(_, t)| t)
                .map(|(id, _)| id);
            if let Some(id) = oldest_id
                && let Some(entry) = guard.get_mut(&id)
            {
                entry.parked_since = None;
                entry.evict.notify_one();
            }
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let evict = Arc::new(Notify::new());
        guard.insert(
            id,
            TrackedConnection {
                serving: true,
                parked_since: None,
                waiting_since: None,
                evict: Arc::clone(&evict),
            },
        );
        Some((id, evict))
    }

    fn set_state(&self, id: usize, serving: bool, parked: bool) {
        if let Ok(mut guard) = self.conns.lock()
            && let Some(entry) = guard.get_mut(&id)
        {
            entry.serving = serving;
            entry.parked_since = parked.then(Instant::now);
            entry.waiting_since = None;
        }
    }

    /// The connection holds its slot while the next request head arrives.
    fn set_waiting(&self, id: usize) {
        if let Ok(mut guard) = self.conns.lock()
            && let Some(entry) = guard.get_mut(&id)
        {
            entry.waiting_since = Some(Instant::now());
        }
    }

    /// When the current parked, or waiting, state exceeds `timeout`.
    fn wait_deadline(&self, id: usize, timeout: Duration) -> Option<Instant> {
        self.conns.lock().ok().and_then(|guard| {
            guard
                .get(&id)
                .and_then(|entry| entry.parked_since.or(entry.waiting_since))
                .map(|since| since + timeout)
        })
    }

    fn remove(&self, id: usize) {
        if let Ok(mut guard) = self.conns.lock() {
            guard.remove(&id);
        }
    }

    /// Whether a request is being answered, or a connection may bring one.
    pub(crate) fn is_answering(&self) -> bool {
        self.handlers.load(Ordering::Acquire) > 0
            || self.conns.lock().is_ok_and(|guard| guard.values().any(|c| c.serving))
    }

    /// True once every admitted connection and the handlers it started have
    /// finished.
    pub(crate) fn is_empty(&self) -> bool {
        self.conns.lock().map_or(true, |guard| guard.is_empty())
    }
}

/// An admitted connection's entry in the tracker. The connection task and
/// every handler it starts hold the slot, so a handler still running after
/// its client left, or a WebSocket session after the upgrade, keeps the
/// entry until it returns.
pub(crate) struct ConnSlot {
    tracker: Arc<ConnectionTracker>,
    id: usize,
    /// Signalled each time the connection parks or starts waiting for the
    /// rest of a next request head, for its idle timer.
    wait: Notify,
    /// The last request that reached its handler, until the next one arrives.
    request: Mutex<Option<Arc<GufoHttpCancel>>>,
}

impl ConnSlot {
    pub(crate) fn new(tracker: Arc<ConnectionTracker>, id: usize) -> Self {
        Self { tracker, id, wait: Notify::new(), request: Mutex::new(None) }
    }

    /// A request is in progress: it counts toward the limit.
    fn mark_serving(&self) {
        self.set_request(None);
        self.tracker.set_state(self.id, true, false);
    }

    pub(crate) fn run_handler(&self) -> RunningHandler {
        self.tracker.handlers.fetch_add(1, Ordering::AcqRel);
        RunningHandler(Arc::clone(&self.tracker))
    }

    pub(crate) fn set_request(&self, request: Option<Arc<GufoHttpCancel>>) {
        if let Ok(mut current) = self.request.lock() {
            *current = request;
        }
    }

    /// Whether the last request has its whole answer, which may not be written
    /// yet.
    fn answer_finished(&self) -> bool {
        self.request.lock().is_ok_and(|request| request.as_ref().is_some_and(|r| r.finished()))
    }

    /// The connection waits idle for its next request and may be evicted.
    fn mark_parked(&self) {
        self.tracker.set_state(self.id, false, true);
        self.wait.notify_one();
    }

    /// The response ended with only part of the next request head
    /// buffered: the connection still counts toward the limit, so unlike a
    /// parked connection it cannot be evicted, but the idle timeout bounds
    /// how long it may keep holding its slot for the rest of that head.
    fn mark_waiting(&self) {
        self.tracker.set_waiting(self.id);
        self.wait.notify_one();
    }

    /// Resolves once the connection has stayed parked, or kept its slot for
    /// a partially delivered next request head, for `timeout`. A new
    /// request or an eviction leaves that state and restarts the wait.
    async fn idle_expired(&self, timeout: Duration) {
        loop {
            match self.tracker.wait_deadline(self.id, timeout) {
                Some(deadline) => {
                    if Instant::now() >= deadline {
                        return;
                    }
                    tokio::time::sleep_until(deadline.into()).await;
                }
                None => self.wait.notified().await,
            }
        }
    }

    /// The response is done and the connection is closing.
    fn mark_released(&self) {
        self.tracker.set_state(self.id, false, false);
    }

    fn is_released(&self) -> bool {
        self.tracker.conns.lock().is_ok_and(|conns| {
            conns.get(&self.id).is_some_and(|c| !c.serving && c.parked_since.is_none())
        })
    }
}

impl Drop for ConnSlot {
    fn drop(&mut self) {
        self.tracker.remove(self.id);
    }
}

/// What the connection's slot becomes once a response body has been written.
#[derive(Clone, Copy)]
enum AfterResponse {
    /// Idle keep-alive: parked and evictable.
    Park,
    /// The connection closes after this response.
    Release,
    /// An upgraded session continues: the connection stays serving.
    Keep,
    /// Bytes after the request head already arrived, so the connection stays
    /// serving rather than evictable; how much of the next head actually
    /// arrived is unknown, so its wait is held to the keep-alive idle
    /// timeout, released when the next request dispatches.
    KeepWaiting,
}

/// A response body that updates the connection slot once hyper has finished
/// with it, so a streamed response counts as serving until its last chunk.
pub(crate) struct ConnectionBody {
    inner: UnsyncBoxBody<Bytes, BoxError>,
    slot: Arc<ConnSlot>,
    after: AfterResponse,
}

impl Drop for ConnectionBody {
    fn drop(&mut self) {
        match self.after {
            AfterResponse::Park => self.slot.mark_parked(),
            AfterResponse::Release => self.slot.mark_released(),
            AfterResponse::Keep => {}
            AfterResponse::KeepWaiting => self.slot.mark_waiting(),
        }
    }
}

impl Body for ConnectionBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.get_mut().inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Writes an immediate 503 overloaded response and closes the socket when
/// `max_connections` is reached. The only answer this file still composes: a
/// health poll is answered by `Application::liveness`, so its headers cannot drift from the dispatched route's.
pub(crate) async fn reject_overloaded(mut stream: TcpStream) {
    let body = r#"{"error":{"message":"connection limit reached","type":"server_error","code":"overloaded"}}"#;
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// The routes a supervisor polls to decide whether the process is alive, and
/// the only ones answerable outside the request pipeline: readiness reads C++
/// service state that only the handler can see.
const LIVENESS_PATHS: [&str; 4] = ["/", "/health", "/v1/health", "/healthz"];

/// A request line that has not begun within this long marks a connection that
/// is not going to ask anything, so it is refused and closed like any other
/// overflow. The bound covers only the wait for that line. Writing the answer
/// cannot hang the way a long response could: a health reply is a few hundred
/// bytes, so it lands in the socket buffer even for a client that never reads,
/// and `write_all` returns.
const LIVENESS_HEAD_TIMEOUT: Duration = Duration::from_millis(500);

/// Bytes read while looking for the request line. A health poll's is far
/// shorter; a connection that needs more is not one we answer here.
const LIVENESS_HEAD_LIMIT: usize = 1024;

/// How many connections the accept loop may hold outside the tracker while it
/// decides which of them are health polls. Bounded so that connections which
/// arrive and go nowhere cannot pin sockets, and so `run` still drains
/// promptly at shutdown.
const MAX_LIVENESS_PROBES: usize = 8;

/// Counts the connections being answered outside the tracker, so an
/// unadmitted flood stays bounded. Kept apart from `ConnectionTracker`: a
/// probe never occupies a request lane, which is the whole point.
#[derive(Default)]
pub(crate) struct LivenessProbes {
    held: Mutex<usize>,
}

/// A held probe slot, released once its connection has been answered.
pub(crate) struct LivenessProbeSlot {
    probes: Arc<LivenessProbes>,
}

impl LivenessProbes {
    /// Takes a probe slot, or `None` when they are all held; a connection that
    /// finds none gets the ordinary overloaded refusal. Only the accept loop
    /// acquires, so the count it publishes can only be lowered concurrently.
    pub(crate) fn try_acquire(self: &Arc<Self>) -> Option<LivenessProbeSlot> {
        let mut held = self.held.lock().ok()?;
        if *held >= MAX_LIVENESS_PROBES {
            return None;
        }
        *held += 1;
        Some(LivenessProbeSlot { probes: Arc::clone(self) })
    }

    /// Whether every probe has been answered, so shutdown waits for them the
    /// way it waits for tracked connections: no device-loss hook may outlive
    /// `run`.
    pub(crate) fn is_empty(&self) -> bool {
        self.held.lock().is_ok_and(|held| *held == 0)
    }
}

impl Drop for LivenessProbeSlot {
    fn drop(&mut self) {
        if let Ok(mut held) = self.probes.held.lock() {
            *held -= 1;
        }
    }
}

/// Answers a connection the tracker refused. Liveness is settled outside the
/// request lanes because a poller that reads the 503 as "down" restarts a
/// server that is serving correctly, which is the same reason `loading.rs`
/// answers pollers during a model load. Anything that is not a health poll
/// keeps the refusal it gets today. `_slot` is held for the whole exchange,
/// which is what bounds how many connections are answered here at once.
pub(crate) async fn serve_liveness_probe(
    mut stream: TcpStream,
    application: Arc<dyn Application>,
    _slot: LivenessProbeSlot,
) {
    // A head that never arrives is a refusal, not a silence: falling through
    // keeps the byte-identical 503 a client that connects and says nothing
    // gets today.
    let head = tokio::time::timeout(LIVENESS_HEAD_TIMEOUT, read_head(&mut stream))
        .await
        .unwrap_or_default();
    if !is_liveness_head(&head) {
        reject_overloaded(stream).await;
        return;
    }
    // The application composes the whole reply in the one function the
    // dispatched `/health` route uses, headers included, and these bytes are
    // what reaches the poller: a saturated server cannot then answer a poller
    // differently from an idle one. Loss is still consulted, inside that
    // function, by the call that fires the shutdown hook. No answer closes the
    // poll unanswered, because the overloaded refusal on `/health` is the
    // failure this path exists to prevent.
    if let Some(answer) = application.liveness() {
        let _ = stream.write_all(&answer).await;
    }
    let _ = stream.shutdown().await;
}

/// The request line, once it has arrived whole. One empty line ahead of it is
/// skipped, which is all the pipeline skips (RFC 9112, and
/// `docs/internal/server.md`); a head leading with a second one yields an empty
/// line, which matches no health path and so keeps the refusal - the same
/// reading `src/protocol/http/src/request.rs` gives it.
fn request_line(head: &[u8]) -> Option<&[u8]> {
    let head = match head {
        [b'\r', b'\n', rest @ ..] | [b'\n', rest @ ..] => rest,
        rest => rest,
    };
    let end = head.iter().position(|byte| *byte == b'\n')?;
    Some(&head[..end])
}

/// Reads until the request line is whole: it may arrive split across segments,
/// which is how the loading responder's test sends a head during a model load.
async fn read_head(stream: &mut TcpStream) -> Vec<u8> {
    let mut head = Vec::new();
    let mut buf = [0u8; 256];
    while request_line(&head).is_none() && head.len() < LIVENESS_HEAD_LIMIT {
        let Ok(read) = stream.read(&mut buf).await else {
            break;
        };
        if read == 0 {
            break;
        }
        head.extend_from_slice(&buf[..read]);
    }
    head
}

/// Whether the request line is a health poll, with no tolerance the C++ handler
/// does not also show: GET, origin-form path, query ignored, version required.
/// Origin form is pinned by the path list itself, every entry of which begins
/// with `/`, so an absolute-form target - which the parser refuses - matches
/// none of them and this lane cannot become an alternative router.
/// Reading no further than this line is what keeps an unread body out of the
/// connection, and a poll misread here still gets the refusal it gets today.
fn is_liveness_head(head: &[u8]) -> bool {
    let Some(raw) = request_line(head) else {
        return false;
    };
    let Ok(line) = std::str::from_utf8(raw) else {
        return false;
    };
    let mut fields = line.split(' ');
    if fields.next() != Some("GET") {
        return false;
    }
    let (Some(target), Some(version)) = (fields.next(), fields.next()) else {
        return false;
    };
    let path = target.split('?').next().unwrap_or("");
    version.starts_with("HTTP/") && LIVENESS_PATHS.contains(&path)
}

pub(crate) struct ConnectionContext {
    pub(crate) slot: Arc<ConnSlot>,
    pub(crate) evict: Arc<Notify>,
    pub(crate) shutdown: watch::Receiver<bool>,
    pub(crate) options: Arc<ConnectionOptions>,
    pub(crate) runtime: Handle,
}

struct TrackedStream {
    inner: TcpStream,
    pipelined: Arc<AtomicBool>,
    /// Armed while a write cannot make progress; a client that stops reading
    /// for `stall_timeout` fails the connection, which cancels its handler.
    write_stall: Option<Pin<Box<Sleep>>>,
    stall_timeout: Duration,
}

impl TrackedStream {
    fn track_write<T>(
        &mut self,
        cx: &mut Context<'_>,
        res: Poll<io::Result<T>>,
    ) -> Poll<io::Result<T>> {
        if res.is_ready() {
            self.write_stall = None;
            return res;
        }
        let stall = self
            .write_stall
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(self.stall_timeout)));
        if stall.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "client stopped reading the response",
            )));
        }
        Poll::Pending
    }
}

impl AsyncRead for TrackedStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let res = Pin::new(&mut self.inner).poll_read(cx, buf);
        if let Poll::Ready(Ok(())) = &res {
            let newly_read = &buf.filled()[before..];
            if let Some(pos) = memchr::memmem::find(newly_read, b"\r\n\r\n")
                && pos + 4 < newly_read.len()
            {
                self.pipelined.store(true, Ordering::Release);
            }
        }
        res
    }
}

impl AsyncWrite for TrackedStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let res = Pin::new(&mut self.inner).poll_write(cx, buf);
        self.track_write(cx, res)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let res = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        self.track_write(cx, res)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

pub(crate) async fn serve_connection(
    stream: TcpStream,
    peer_addr: Option<std::net::SocketAddr>,
    ctx: ConnectionContext,
) {
    let ConnectionContext { slot, evict, mut shutdown, options, runtime } = ctx;
    let _ = stream.set_nodelay(true);
    // The client is chosen per request: a local proxy names each one it serves.
    let peer_ip = peer_addr.map(|addr| addr.ip());
    let served_count = Arc::new(AtomicUsize::new(0));
    let pipelined = Arc::new(AtomicBool::new(false));

    let io = TokioIo::new(TrackedStream {
        inner: stream,
        pipelined: Arc::clone(&pipelined),
        write_stall: None,
        stall_timeout: options.write_stall_timeout,
    });
    let mut builder = http1::Builder::new();
    builder.keep_alive(true).title_case_headers(true).max_headers(101).timer(TokioTimer::new());
    // hyper times every request head, including the wait before it, with one
    // timeout. It gets the stall allowance, so a first request may arrive as
    // late as before; the keep-alive idle limit is timed separately, from the
    // moment a response parks the connection or leaves it holding a slot for
    // the rest of a partially delivered next head.
    let idle_timeout = (options.keep_alive && !options.keep_alive_idle_timeout.is_zero())
        .then_some(options.keep_alive_idle_timeout);
    builder.header_read_timeout(idle_timeout.map_or(STALL_TIMEOUT, |idle| idle.max(STALL_TIMEOUT)));

    let slot_svc = Arc::clone(&slot);
    let options_svc = Arc::clone(&options);
    let runtime_svc = runtime.clone();
    let shutdown_svc = shutdown.clone();
    let served_svc = Arc::clone(&served_count);
    let pipelined_svc = Arc::clone(&pipelined);

    let service = service_fn(move |req: Request<Incoming>| {
        let slot = Arc::clone(&slot_svc);
        let options = Arc::clone(&options_svc);
        let runtime = runtime_svc.clone();
        let shutdown = shutdown_svc.clone();
        let served = Arc::clone(&served_svc);
        let pipelined = Arc::clone(&pipelined_svc);
        async move {
            slot.mark_serving();
            let n = served.fetch_add(1, Ordering::AcqRel) + 1;
            let client_wants_keep = client_requests_keep_alive(&req);
            let old_client = req.version() == Version::HTTP_10;
            let force_close = !options.keep_alive
                || !client_wants_keep
                || n >= options.max_requests_per_connection;
            let has_body = req.headers().contains_key(http::header::CONTENT_LENGTH)
                || req.headers().contains_key(http::header::TRANSFER_ENCODING);
            let resp = handle_hyper_request(
                req,
                peer_ip,
                force_close,
                &options,
                &runtime,
                shutdown,
                Arc::clone(&slot),
            )
            .await;
            let saw_trailing = pipelined.swap(false, Ordering::AcqRel);
            // Only the end of the connection ends a body without a length for a
            // client of HTTP/1.0, whatever the header says.
            let closing = resp
                .headers()
                .get(http::header::CONNECTION)
                .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"close"))
                || (old_client
                    && resp.body().size_hint().exact().is_none()
                    && !resp.headers().contains_key(http::header::CONTENT_LENGTH));
            let after = if resp.status() == StatusCode::SWITCHING_PROTOCOLS {
                AfterResponse::Keep
            } else if closing {
                AfterResponse::Release
            } else if !has_body && saw_trailing {
                AfterResponse::KeepWaiting
            } else {
                AfterResponse::Park
            };
            Ok::<_, std::convert::Infallible>(resp.map(|inner| ConnectionBody {
                inner,
                slot,
                after,
            }))
        }
    });

    let mut conn = Box::pin(builder.serve_connection(io, service).with_upgrades());
    tokio::select! {
        _ = &mut conn => {}
        _ = async {
            match idle_timeout {
                Some(timeout) => slot.idle_expired(timeout).await,
                None => std::future::pending().await,
            }
        } => {
            Pin::as_mut(&mut conn).graceful_shutdown();
            let _ = tokio::time::timeout(Duration::from_secs(2), &mut conn).await;
        }
        _ = evict.notified() => {
            Pin::as_mut(&mut conn).graceful_shutdown();
            let _ = tokio::time::timeout(Duration::from_secs(2), &mut conn).await;
        }
        // Shutdown closes the connection at once, like the C++ transport's
        // socket shutdown: dropping it cancels a request in progress, so
        // `run` returns as soon as handlers observe the cancellation. Only an
        // answer that was finished before is still written, for a short time
        // that starts for all connections with the shutdown.
        // `wait_for` also sees a shutdown sent before this task first ran.
        _ = async { drop(shutdown.wait_for(|stopped| *stopped).await) } => {
            if slot.answer_finished() {
                // After the last answer of a connection hyper closes by itself,
                // and would now close before it has written its buffer.
                if !slot.is_released() {
                    Pin::as_mut(&mut conn).graceful_shutdown();
                }
                let _ = tokio::time::timeout(Duration::from_secs(2), &mut conn).await;
            }
        }
    }
}

fn client_requests_keep_alive(req: &Request<Incoming>) -> bool {
    let conn_has = |token: &str| {
        req.headers()
            .get_all(http::header::CONNECTION)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .any(|v| v.split(',').any(|item| item.trim().eq_ignore_ascii_case(token)))
    };
    if req.version() == Version::HTTP_11 { !conn_has("close") } else { conn_has("keep-alive") }
}

/// Status a request is refused with before its handler runs, or `None`.
fn reject_head(req: &Request<Incoming>, options: &ConnectionOptions) -> Option<u16> {
    if req.headers().len() > 100 {
        return Some(431);
    }
    // A chunked body, as aiohttp streams an upload, is held to the same limit
    // while it is read (413 past it). Other transfer codings, which handlers
    // could not undo, are refused, and so is Content-Length beside
    // Transfer-Encoding (RFC 9112 6.3). hyper drops a Content-Length that
    // follows Transfer-Encoding and frames that request as chunked.
    let mut codings = req.headers().get_all(http::header::TRANSFER_ENCODING).iter();
    if let Some(coding) = codings.next() {
        let chunked_only = codings.next().is_none()
            && coding.as_bytes().trim_ascii().eq_ignore_ascii_case(b"chunked");
        if !chunked_only || req.headers().contains_key(http::header::CONTENT_LENGTH) {
            return Some(400);
        }
    }
    if let Some(cl_val) = req.headers().get(http::header::CONTENT_LENGTH) {
        let Some(cl) = cl_val.to_str().ok().and_then(|s| s.trim().parse::<u64>().ok()) else {
            return Some(400);
        };
        if cl > options.max_request_body_bytes as u64 {
            return Some(413);
        }
    }
    None
}

/// Memory a declared body length claims before the body arrives; a longer body
/// grows from there as it is read.
const MAX_BODY_RESERVE: usize = 4 << 20;

/// What to reserve for a body whose length the client may have declared.
fn body_reserve(declared: Option<u64>) -> usize {
    let declared = declared.and_then(|len| usize::try_from(len).ok()).unwrap_or(0);
    declared.min(MAX_BODY_RESERVE)
}

/// Reads a whole request body. Each frame must arrive within the stall
/// timeout. Errors carry the status the request is refused with.
async fn read_body(body: Incoming, limit: usize) -> Result<Bytes, u16> {
    // Growing in steps would copy a large body several times into fresh pages.
    let mut out: Vec<u8> = Vec::new();
    if out.try_reserve(body_reserve(body.size_hint().exact())).is_err() {
        return Err(500);
    }
    let mut body = Limited::new(body, limit);
    loop {
        let frame = match tokio::time::timeout(STALL_TIMEOUT, body.frame()).await {
            Err(_) => return Err(400),
            Ok(None) => break,
            Ok(Some(Err(err))) => {
                return Err(if err.downcast_ref::<http_body_util::LengthLimitError>().is_some() {
                    413
                } else {
                    400
                });
            }
            Ok(Some(Ok(frame))) => frame,
        };
        if let Ok(data) = frame.into_data() {
            if out.try_reserve(data.len()).is_err() {
                return Err(500);
            }
            out.extend_from_slice(&data);
        }
    }
    Ok(Bytes::from(out))
}

async fn handle_hyper_request(
    mut req: Request<Incoming>,
    peer: Option<std::net::IpAddr>,
    force_close: bool,
    options: &ConnectionOptions,
    runtime: &Handle,
    shutdown: watch::Receiver<bool>,
    slot: Arc<ConnSlot>,
) -> Reply {
    // A refused request still reaches the application, which answers it with
    // the same headers, request ID and log line as any other response.
    let mut rejection = reject_head(&req, options);

    let is_upgrade = rejection.is_none()
        && req.headers().get(http::header::UPGRADE).and_then(|v| v.to_str().ok()).is_some_and(
            |v| v.split(',').any(|token| token.trim().eq_ignore_ascii_case("websocket")),
        );
    let upgrade = if is_upgrade { Some(hyper::upgrade::on(&mut req)) } else { None };

    let (head, incoming) = req.into_parts();
    let body = if rejection.is_some() || is_upgrade {
        Bytes::new()
    } else {
        match read_body(incoming, options.max_request_body_bytes).await {
            Ok(bytes) => bytes,
            Err(status) => {
                rejection = Some(status);
                Bytes::new()
            }
        }
    };
    let exchange = Exchange {
        body,
        rejection,
        peer,
        upgrade,
        // Unread or partial body bytes cannot be followed by another request.
        force_close: force_close || rejection.is_some() || is_upgrade,
        sse_heartbeat_interval: options.sse_heartbeat_interval,
        runtime: runtime.clone(),
        shutdown,
        slot,
    };
    options.application.call(Request::from_parts(head, exchange)).await
}

pub(crate) fn json_error(
    status: StatusCode,
    message: &str,
    err_type: &str,
    code: &str,
    close: bool,
) -> Response<ResponseBody> {
    let body =
        format!(r#"{{"error":{{"message":"{message}","type":"{err_type}","code":"{code}"}}}}"#,);
    let mut builder = Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(http::header::CONTENT_LENGTH, body.len().to_string());
    if close {
        builder = builder.header(http::header::CONNECTION, HeaderValue::from_static("close"));
    }
    builder
        .body(ResponseBody::Full(Some(Bytes::from(body))))
        .unwrap_or_else(|_| Response::new(ResponseBody::Empty))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_length_claims_little_memory() {
        assert_eq!(body_reserve(None), 0);
        assert_eq!(body_reserve(Some(100)), 100);
        assert_eq!(body_reserve(Some(128 << 20)), 4 << 20);
    }

    #[tokio::test]
    async fn stalled_client_fails_the_write() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let client =
            TcpStream::connect(listener.local_addr().expect("address")).await.expect("connect");
        let (server, _) = listener.accept().await.expect("accept");
        let mut stream = TrackedStream {
            inner: server,
            pipelined: Arc::new(AtomicBool::new(false)),
            write_stall: None,
            stall_timeout: Duration::from_millis(100),
        };
        // The client never reads, so the socket buffers fill and stay full.
        let chunk = vec![0u8; 1 << 20];
        let error = loop {
            if let Err(error) = stream.write_all(&chunk).await {
                break error;
            }
        };
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        drop(client);
    }

    /// Answers health polls with `0`, or not at all.
    struct Health(Option<&'static [u8]>);

    impl Application for Health {
        fn call(&self, _request: Request<Exchange>) -> crate::application::ReplyFuture {
            unreachable!("no request is dispatched")
        }
        fn device_lost(&self) -> bool {
            false
        }
        fn liveness(&self) -> Option<Vec<u8>> {
            self.0.map(<[u8]>::to_vec)
        }
    }

    const ANSWER: Health = Health(Some(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"));

    /// Polls a probe connection that sent `request`, and returns every byte
    /// the transport wrote before it closed.
    async fn probe_sent(request: &[u8], application: Health) -> Vec<u8> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let mut client =
            TcpStream::connect(listener.local_addr().expect("address")).await.expect("connect");
        client.write_all(request).await.expect("send head");
        let (server, _) = listener.accept().await.expect("accept");
        let probes = Arc::new(LivenessProbes::default());
        let slot = probes.try_acquire().expect("a probe slot");
        serve_liveness_probe(server, Arc::new(application), slot).await;
        let mut written = Vec::new();
        client.read_to_end(&mut written).await.expect("read the answer");
        written
    }

    /// The health poll every other case here stands in for.
    const HEALTH: &[u8] = b"GET /health HTTP/1.1\r\n\r\n";

    /// Asserts the bytes are the ordinary overloaded refusal, unchanged.
    fn assert_refusal(written: &[u8]) {
        let refusal = String::from_utf8_lossy(written);
        assert!(refusal.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(refusal.contains("Retry-After: 1\r\n"));
        assert!(refusal.ends_with("\"code\":\"overloaded\"}}"));
    }

    #[tokio::test]
    async fn the_probe_writes_the_answer_it_was_given_and_nothing_else() {
        let written = probe_sent(HEALTH, ANSWER).await;
        assert_eq!(written, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}".as_slice());
    }

    #[tokio::test]
    async fn a_probe_with_no_answer_is_closed_unanswered() {
        // Not the overloaded refusal: that is the very reading of "down" this
        // path exists to remove.
        let written = probe_sent(HEALTH, Health(None)).await;
        assert!(written.is_empty());
    }

    #[tokio::test]
    async fn a_connection_that_sends_nothing_is_refused_after_the_head_timeout() {
        // The wait for a request line is the one thing this lane adds to an
        // overflow connection, so its expiry is pinned: same bytes, up to 500
        // ms later, and the call returns rather than hanging.
        let started = std::time::Instant::now();
        let written = probe_sent(b"", ANSWER).await;
        assert_refusal(&written);
        assert!(started.elapsed() >= LIVENESS_HEAD_TIMEOUT);
    }

    #[tokio::test]
    async fn a_request_that_is_not_a_health_poll_is_refused() {
        // The assertion that nothing but a health poll is answerable off this
        // lane.
        let written = probe_sent(b"GET /v1/models HTTP/1.1\r\n\r\n", ANSWER).await;
        assert_refusal(&written);
    }

    #[tokio::test]
    async fn a_head_the_parser_refuses_is_refused_here_too() {
        // Two empty lines ahead of the request line, and an absolute-form
        // target: `src/protocol/http/src/request.rs` declares both malformed,
        // so a saturated server must not answer either one 200.
        let blanks = probe_sent(b"\r\n\r\nGET /health HTTP/1.1\r\n\r\n", ANSWER).await;
        assert_refusal(&blanks);
        let absolute = probe_sent(b"GET http://h/health HTTP/1.1\r\n\r\n", ANSWER).await;
        assert_refusal(&absolute);
        // One empty line stays acceptable, because the pipeline accepts it.
        let one_blank = probe_sent(b"\r\nGET /health HTTP/1.1\r\n\r\n", ANSWER).await;
        assert!(one_blank.starts_with(b"HTTP/1.1 200 OK\r\n"));
    }
}
