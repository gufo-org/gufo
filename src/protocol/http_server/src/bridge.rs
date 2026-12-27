//! Bridge between hyper's async request/response pipeline and C++ handlers
//! running on blocking threads.

use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Response, StatusCode};
use hyper::body::{Body, Frame, SizeHint};
use hyper::upgrade::OnUpgrade;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{Instant, Sleep};

use crate::websocket::{GufoWsSession, IDLE_TIMEOUT, WsHandler, run_websocket_session};

/// Bounded channel capacity for streaming responses. Keeps memory bounded while
/// letting the producer run ahead of socket flushes by a few chunks.
const STREAM_CHANNEL_CAPACITY: usize = 4;

const SSE_PING: &[u8] = b": ping\n\n";
/// A watched body goes to hyper in pieces of at most this size, so that hyper
/// stops taking it while the client does not read.
const WATCHED_PIECE_BYTES: usize = 64 * 1024;

/// Shared cancellation flag. The transport and its observers own Arc refs.
pub struct GufoHttpCancel {
    cancelled: AtomicBool,
    shutdown: watch::Receiver<bool>,
    /// What came first, the end of the answer or the news of the server stop.
    first: AtomicU8,
}

const NEITHER: u8 = 0;
const STOP_SEEN: u8 = 1;
const FINISHED: u8 = 2;

impl GufoHttpCancel {
    pub(crate) fn new(shutdown: watch::Receiver<bool>) -> Self {
        Self { cancelled: AtomicBool::new(false), shutdown, first: AtomicU8::new(NEITHER) }
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// A server stop cancels every request at once. Each connection drops its
    /// own request a little later, and one that ends first must not let
    /// another start work.
    pub(crate) fn is_cancelled(&self) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return true;
        }
        let stopped = *self.shutdown.borrow();
        if stopped {
            self.comes_first(STOP_SEEN);
        }
        stopped
    }

    /// The connection is about to close without another byte. What a handler
    /// that saw the stop still sends must not get ahead of that.
    pub(crate) fn stop_seen(&self) -> bool {
        self.first.load(Ordering::Acquire) == STOP_SEEN
    }

    /// The answer is whole. False when the handler saw the stop before, which
    /// may have cut it short. Any other still goes out after a stop.
    fn finish(&self) -> bool {
        self.comes_first(FINISHED)
    }

    pub(crate) fn finished(&self) -> bool {
        self.first.load(Ordering::Acquire) == FINISHED
    }

    fn comes_first(&self, this: u8) -> bool {
        let set = self.first.compare_exchange(NEITHER, this, Ordering::AcqRel, Ordering::Acquire);
        set.is_ok() || set == Err(this)
    }
}

/// Called with each piece and ping of a stream, in the order the client gets
/// them (used by `--trace` to record a response).
pub struct SentCallback(Box<OnSent>);
type OnSent = dyn Fn(&[u8]) + Send;

/// Two threads add to a stream: the handler queues pieces, the connection sends
/// pings. Each reports what it adds under this lock, so that no other piece or
/// ping gets between the report and its place in the stream. Empty once the
/// handler is done.
type SharedSent = Arc<Mutex<Option<SentCallback>>>;

impl SentCallback {
    pub fn from_fn(call: impl Fn(&[u8]) + Send + 'static) -> Self {
        Self(Box::new(call))
    }

    fn notify(&self, bytes: &[u8]) {
        (self.0)(bytes);
    }
}

/// Told once hyper is done with a response body: true when it took the body to
/// its end, false when the response never got that far. Told false too when it
/// is dropped before any response was made.
pub struct Delivered(Option<Box<dyn FnOnce(bool) + Send>>);

impl Delivered {
    pub fn new(report: impl FnOnce(bool) + Send + 'static) -> Self {
        Self(Some(Box::new(report)))
    }

    fn report(&mut self, whole: bool) {
        if let Some(report) = self.0.take() {
            report(whole);
        }
    }
}

impl fmt::Debug for Delivered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Delivered")
    }
}

impl Drop for Delivered {
    fn drop(&mut self) {
        self.report(false);
    }
}

pub struct Watched {
    body: ResponseBody,
    ended: bool,
    delivered: Delivered,
}

impl Drop for Watched {
    fn drop(&mut self) {
        self.delivered.report(self.ended);
    }
}

/// Error returned from `ResponseBody::poll_frame` when a streaming response
/// fails mid-stream and must remain unterminated (e.g. raw PCM audio).
#[derive(Debug)]
pub struct StreamAbortError;

impl fmt::Display for StreamAbortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stream aborted before completion")
    }
}

impl std::error::Error for StreamAbortError {}

pub enum StreamItem {
    Chunk(Bytes),
    /// `true` = normal EOF (send terminating chunk); `false` = abort without
    /// terminating chunk.
    End(bool),
}

pub enum ResponseBody {
    Empty,
    Full(Option<Bytes>),
    Watched(Box<Watched>),
    Stream {
        rx: mpsc::Receiver<StreamItem>,
        heartbeat: Option<Pin<Box<Sleep>>>,
        heartbeat_interval: Duration,
        on_sent: Option<SharedSent>,
        cancel: Arc<GufoHttpCancel>,
        done: bool,
        yielded_chunk: bool,
        pending_abort: bool,
    },
}

impl ResponseBody {
    fn watched(self, delivered: Option<Delivered>) -> Self {
        match delivered {
            Some(delivered) => {
                let ended = self.is_end_stream();
                Self::Watched(Box::new(Watched { body: self, ended, delivered }))
            }
            None => self,
        }
    }
}

impl Drop for ResponseBody {
    fn drop(&mut self) {
        if let Self::Stream { cancel, done, .. } = self
            && !*done
        {
            cancel.cancel();
        }
    }
}

impl Body for ResponseBody {
    type Data = Bytes;
    type Error = StreamAbortError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        match this {
            Self::Empty => Poll::Ready(None),
            Self::Full(opt) => match opt.take() {
                Some(bytes) if !bytes.is_empty() => Poll::Ready(Some(Ok(Frame::data(bytes)))),
                _ => Poll::Ready(None),
            },
            Self::Watched(watched) => {
                if let ResponseBody::Full(Some(bytes)) = &mut watched.body
                    && bytes.len() > WATCHED_PIECE_BYTES
                {
                    let piece = bytes.split_to(WATCHED_PIECE_BYTES);
                    return Poll::Ready(Some(Ok(Frame::data(piece))));
                }
                let polled = Pin::new(&mut watched.body).poll_frame(cx);
                // hyper does not poll again once the body says it is at its end.
                match &polled {
                    Poll::Ready(None) => watched.ended = true,
                    Poll::Ready(Some(Ok(_))) => watched.ended = watched.body.is_end_stream(),
                    Poll::Ready(Some(Err(_))) => watched.ended = false,
                    Poll::Pending => {}
                }
                polled
            }
            Self::Stream {
                rx,
                heartbeat,
                heartbeat_interval,
                on_sent,
                cancel,
                done,
                yielded_chunk,
                pending_abort,
            } => {
                if *done {
                    return Poll::Ready(None);
                }
                if *pending_abort {
                    *done = true;
                    return Poll::Ready(Some(Err(StreamAbortError)));
                }
                let item = rx.poll_recv(cx);
                if cancel.stop_seen() {
                    return Poll::Pending;
                }
                match item {
                    Poll::Ready(Some(StreamItem::Chunk(bytes))) => {
                        if let Some(sleep) = heartbeat.as_mut() {
                            sleep.as_mut().reset(Instant::now() + *heartbeat_interval);
                        }
                        if bytes.is_empty() {
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                        *yielded_chunk = true;
                        Poll::Ready(Some(Ok(Frame::data(bytes))))
                    }
                    Poll::Ready(Some(StreamItem::End(complete))) => {
                        if complete {
                            *done = true;
                            Poll::Ready(None)
                        } else if *yielded_chunk {
                            *yielded_chunk = false;
                            *pending_abort = true;
                            cx.waker().wake_by_ref();
                            Poll::Pending
                        } else {
                            *done = true;
                            Poll::Ready(Some(Err(StreamAbortError)))
                        }
                    }
                    Poll::Ready(None) => {
                        *done = true;
                        Poll::Ready(None)
                    }
                    Poll::Pending => {
                        if !heartbeat_interval.is_zero() {
                            let sleep = heartbeat.get_or_insert_with(|| {
                                Box::pin(tokio::time::sleep(*heartbeat_interval))
                            });
                            if sleep.as_mut().poll(cx).is_ready() {
                                let sent = on_sent.as_ref().and_then(|sent| sent.lock().ok());
                                // A piece reported since `rx` was polled goes
                                // out first.
                                if sent.is_some() && !rx.is_empty() {
                                    cx.waker().wake_by_ref();
                                    return Poll::Pending;
                                }
                                sleep.as_mut().reset(Instant::now() + *heartbeat_interval);
                                if let Some(callback) = sent.as_ref().and_then(|s| s.as_ref()) {
                                    callback.notify(SSE_PING);
                                }
                                return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                                    SSE_PING,
                                )))));
                            }
                        }
                        Poll::Pending
                    }
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Full(opt) => opt.as_ref().is_none_or(Bytes::is_empty),
            Self::Watched(watched) => watched.body.is_end_stream(),
            Self::Stream { done, .. } => *done,
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            Self::Empty => SizeHint::with_exact(0),
            Self::Full(Some(bytes)) => SizeHint::with_exact(bytes.len() as u64),
            Self::Full(None) => SizeHint::with_exact(0),
            Self::Watched(watched) => watched.body.size_hint(),
            Self::Stream { .. } => SizeHint::default(),
        }
    }
}

/// Per-request responder passed to the C++ handler on a blocking thread.
pub struct GufoHttpResponder {
    tx: Option<oneshot::Sender<Response<ResponseBody>>>,
    upgrade: Option<OnUpgrade>,
    runtime: Handle,
    shutdown: watch::Receiver<bool>,
    cancel: Arc<GufoHttpCancel>,
    is_head: bool,
    force_close: bool,
    sse_heartbeat_interval: Duration,
    delivered: Option<Delivered>,
}

impl GufoHttpResponder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        tx: oneshot::Sender<Response<ResponseBody>>,
        upgrade: Option<OnUpgrade>,
        runtime: Handle,
        shutdown: watch::Receiver<bool>,
        cancel: Arc<GufoHttpCancel>,
        is_head: bool,
        force_close: bool,
        sse_heartbeat_interval: Duration,
    ) -> Self {
        Self {
            tx: Some(tx),
            upgrade,
            runtime,
            shutdown,
            cancel,
            is_head,
            force_close,
            sse_heartbeat_interval,
            delivered: None,
        }
    }

    pub fn on_delivered(&mut self, delivered: Delivered) {
        self.delivered = Some(delivered);
    }

    pub(crate) fn has_responded(&self) -> bool {
        self.tx.is_none()
    }

    /// Sends the whole response; false when the client has left, or does not
    /// get it because the handler saw the server stop.
    pub fn respond_buffered(
        &mut self,
        status: u16,
        headers: Vec<(HeaderName, HeaderValue)>,
        body: Bytes,
    ) -> bool {
        let Some(tx) = self.tx.take() else {
            return false;
        };
        let status_code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut builder = Response::builder().status(status_code);
        if let Some(map) = builder.headers_mut() {
            apply_headers(map, headers);
            if status_code != StatusCode::NO_CONTENT
                && status_code != StatusCode::NOT_MODIFIED
                && !status_code.is_informational()
                && !map.contains_key(http::header::CONTENT_LENGTH)
                && let Ok(val) = HeaderValue::from_str(&body.len().to_string())
            {
                map.insert(http::header::CONTENT_LENGTH, val);
            }
            if !map.contains_key(http::header::CONNECTION) {
                map.insert(
                    http::header::CONNECTION,
                    if self.force_close {
                        HeaderValue::from_static("close")
                    } else {
                        HeaderValue::from_static("keep-alive")
                    },
                );
            }
        }
        let resp_body = if self.is_head
            || status_code == StatusCode::NO_CONTENT
            || status_code == StatusCode::NOT_MODIFIED
            || status_code.is_informational()
        {
            ResponseBody::Empty
        } else {
            ResponseBody::Full(Some(body))
        }
        .watched(self.delivered.take());
        let Ok(response) = builder.body(resp_body) else {
            return false;
        };
        let finished = self.cancel.finish();
        tx.send(response).is_ok() && finished
    }

    /// Sends a response whose body `write` hands over in pieces, each when the
    /// client has room for it; its writer returns false once the client has
    /// left. `write` returns whether the body is whole; the client sees any
    /// other as cut. An event stream gets pings while it is silent. False as
    /// for `respond_buffered`.
    pub fn respond_stream(
        &mut self,
        status: u16,
        headers: Vec<(HeaderName, HeaderValue)>,
        events: bool,
        write: impl FnOnce(&mut (dyn FnMut(&[u8]) -> bool + Send)) -> bool,
    ) -> bool {
        let Some(mut stream) = self.respond_stream_begin(status, headers, events, false, None)
        else {
            return false;
        };
        let whole = write(&mut |data| stream.write(data));
        stream.finish(whole)
    }

    /// As `respond_stream`, for a body that can fail before its first piece:
    /// with `defer_headers` nothing is sent until then, and after such a
    /// failure the request can still get another response. The error comes
    /// back with whether the response had begun.
    pub fn try_respond_stream<E>(
        &mut self,
        status: u16,
        headers: Vec<(HeaderName, HeaderValue)>,
        events: bool,
        defer_headers: bool,
        on_sent: Option<SentCallback>,
        write: impl FnOnce(&mut (dyn FnMut(&[u8]) -> bool + Send)) -> Result<bool, E>,
    ) -> Result<bool, (E, bool)> {
        let Some(mut stream) =
            self.respond_stream_begin(status, headers, events, defer_headers, on_sent)
        else {
            return Ok(false);
        };
        match write(&mut |data| stream.write(data)) {
            Ok(whole) => Ok(stream.finish(whole)),
            Err(error) if stream.started => {
                stream.finish(false);
                Err((error, true))
            }
            Err(error) => {
                stream.abort_deferred(self);
                Err((error, false))
            }
        }
    }

    pub(crate) fn respond_stream_begin(
        &mut self,
        status: u16,
        headers: Vec<(HeaderName, HeaderValue)>,
        is_sse: bool,
        defer_headers: bool,
        on_sent: Option<SentCallback>,
    ) -> Option<GufoHttpStream> {
        let tx = self.tx.take()?;
        let (chunk_tx, chunk_rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        let heartbeat_interval = if is_sse && !self.sse_heartbeat_interval.is_zero() {
            self.sse_heartbeat_interval
        } else {
            Duration::ZERO
        };

        let on_sent = on_sent.map(|callback| Arc::new(Mutex::new(Some(callback))));
        let pending_head = PendingStreamHead {
            status,
            headers,
            force_close: self.force_close || self.is_head,
            chunk_rx: Some(chunk_rx),
            heartbeat_interval,
            on_sent: on_sent.clone(),
            cancel: Arc::clone(&self.cancel),
            delivered: self.delivered.take(),
        };

        let mut stream = GufoHttpStream {
            responder_tx: Some(tx),
            pending_head: Some(pending_head),
            chunk_tx,
            runtime: self.runtime.clone(),
            cancel: Arc::clone(&self.cancel),
            on_sent,
            started: false,
            connected: true,
        };

        if !defer_headers {
            stream.commit_headers();
        }
        Some(stream)
    }

    pub(crate) fn restore_tx(&mut self, tx: oneshot::Sender<Response<ResponseBody>>) {
        self.tx = Some(tx);
    }

    /// Sends the upgrade response, then runs the session on this handler
    /// thread once hyper hands over the connection. Returns after the session
    /// ends, so the request is logged, traced and counted for its whole
    /// duration.
    /// Upgrades the connection with status 101 and runs `serve` on this thread
    /// until the session ends. False when the connection was not upgraded;
    /// `serve` then did not run.
    pub fn respond_socket<'a>(
        &mut self,
        headers: Vec<(HeaderName, HeaderValue)>,
        serve: impl FnOnce(&GufoWsSession) + 'a,
    ) -> bool {
        self.respond_websocket(101, headers, Box::new(move |session| serve(session)))
    }

    pub(crate) fn respond_websocket(
        &mut self,
        status: u16,
        headers: Vec<(HeaderName, HeaderValue)>,
        ws_handler: WsHandler<'_>,
    ) -> bool {
        let Some(tx) = self.tx.take() else {
            return false;
        };
        let Some(on_upgrade) = self.upgrade.take() else {
            return false;
        };
        let status_code = StatusCode::from_u16(status).unwrap_or(StatusCode::SWITCHING_PROTOCOLS);
        let mut builder = Response::builder().status(status_code);
        if let Some(map) = builder.headers_mut() {
            apply_headers(map, headers);
        }
        let Ok(response) = builder.body(ResponseBody::Empty) else {
            return false;
        };
        if tx.send(response).is_err() {
            return false;
        }
        let Ok(upgraded) = self.runtime.block_on(on_upgrade) else {
            return false;
        };
        run_websocket_session(
            upgraded,
            &self.runtime,
            self.shutdown.clone(),
            ws_handler,
            IDLE_TIMEOUT,
        );
        true
    }
}

struct PendingStreamHead {
    status: u16,
    headers: Vec<(HeaderName, HeaderValue)>,
    force_close: bool,
    chunk_rx: Option<mpsc::Receiver<StreamItem>>,
    heartbeat_interval: Duration,
    on_sent: Option<SharedSent>,
    cancel: Arc<GufoHttpCancel>,
    delivered: Option<Delivered>,
}

/// Active streaming response handle owned by the C++ handler during
/// `streaming_body`.
pub struct GufoHttpStream {
    responder_tx: Option<oneshot::Sender<Response<ResponseBody>>>,
    pending_head: Option<PendingStreamHead>,
    chunk_tx: mpsc::Sender<StreamItem>,
    runtime: Handle,
    cancel: Arc<GufoHttpCancel>,
    on_sent: Option<SharedSent>,
    started: bool,
    connected: bool,
}

impl Drop for GufoHttpStream {
    fn drop(&mut self) {
        if let Some(Ok(mut sent)) = self.on_sent.as_ref().map(|sent| sent.lock()) {
            *sent = None;
        }
    }
}

impl GufoHttpStream {
    fn commit_headers(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        let (Some(tx), Some(mut head)) = (self.responder_tx.take(), self.pending_head.take())
        else {
            self.connected = false;
            return;
        };
        let Some(chunk_rx) = head.chunk_rx.take() else {
            self.connected = false;
            return;
        };
        let status_code =
            StatusCode::from_u16(head.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut builder = Response::builder().status(status_code);
        if let Some(map) = builder.headers_mut() {
            apply_headers(map, head.headers);
            if !map.contains_key(http::header::CONNECTION) {
                map.insert(
                    http::header::CONNECTION,
                    if head.force_close {
                        HeaderValue::from_static("close")
                    } else {
                        HeaderValue::from_static("keep-alive")
                    },
                );
            }
        }
        let body = ResponseBody::Stream {
            rx: chunk_rx,
            heartbeat: None,
            heartbeat_interval: head.heartbeat_interval,
            on_sent: head.on_sent,
            cancel: head.cancel,
            done: false,
            yielded_chunk: false,
            pending_abort: false,
        }
        .watched(head.delivered);
        let Ok(response) = builder.body(body) else {
            self.connected = false;
            return;
        };
        if tx.send(response).is_err() {
            self.connected = false;
        }
    }

    pub(crate) fn write(&mut self, data: &[u8]) -> bool {
        if !self.connected {
            return false;
        }
        if !self.started {
            self.commit_headers();
            if !self.connected {
                return false;
            }
        }
        if data.is_empty() {
            return true;
        }
        const MAX_CHUNK_BYTES: usize = 64 * 1024;
        for piece in data.chunks(MAX_CHUNK_BYTES) {
            if !self.queue(piece) {
                self.connected = false;
                return false;
            }
        }
        true
    }

    /// Queues a piece once there is room, or returns false when the client has
    /// left. Only a piece that has its place in the queue is reported.
    fn queue(&self, piece: &[u8]) -> bool {
        let item = StreamItem::Chunk(Bytes::copy_from_slice(piece));
        let Some(sent) = &self.on_sent else {
            return self.chunk_tx.blocking_send(item).is_ok();
        };
        // The wait for room is over before the lock is taken: the connection
        // makes room, and may need the lock for a ping.
        let Ok(place) = self.runtime.block_on(self.chunk_tx.reserve()) else {
            return false;
        };
        let sent = sent.lock();
        if let Ok(Some(callback)) = sent.as_deref() {
            callback.notify(piece);
        }
        place.send(item);
        true
    }

    pub(crate) fn finish(mut self, complete: bool) -> bool {
        if !self.started && complete {
            self.commit_headers();
        }
        if complete && !self.cancel.finish() {
            self.connected = false;
        }
        if self.connected
            && self.started
            && self.chunk_tx.blocking_send(StreamItem::End(complete)).is_err()
        {
            self.connected = false;
        }
        self.connected
    }

    pub(crate) fn abort_deferred(mut self, responder: &mut GufoHttpResponder) {
        if !self.started
            && let Some(tx) = self.responder_tx.take()
        {
            responder.restore_tx(tx);
        }
    }
}

fn apply_headers(map: &mut HeaderMap, headers: Vec<(HeaderName, HeaderValue)>) {
    for (name, value) in headers {
        map.append(name, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    /// The ping is due while the piece is reported but not queued yet.
    #[tokio::test]
    async fn a_ping_due_while_a_piece_is_queued_is_reported_in_the_order_sent() {
        const PIECE: &[u8] = b"data: text\n\n";
        const INTERVAL: Duration = Duration::from_millis(1);
        let (answer, answered) = oneshot::channel();
        let (_stop, shutdown) = watch::channel(false);
        let cancel = Arc::new(GufoHttpCancel::new(shutdown.clone()));
        let runtime = Handle::current();
        let mut responder =
            GufoHttpResponder::new(answer, None, runtime, shutdown, cancel, false, false, INTERVAL);
        let reported = Arc::new(Mutex::new(Vec::new()));
        let report = Arc::clone(&reported);
        let on_sent = SentCallback::from_fn(move |bytes| {
            report.lock().unwrap().extend_from_slice(bytes);
            if bytes == PIECE {
                std::thread::sleep(50 * INTERVAL);
            }
        });
        let handler = std::thread::spawn(move || {
            responder.try_respond_stream(200, Vec::new(), true, false, Some(on_sent), |write| {
                Ok::<_, ()>(write(PIECE) && write(PIECE))
            })
        });
        let sent = answered.await.unwrap().into_body().collect().await.unwrap().to_bytes();
        assert_eq!(handler.join().unwrap(), Ok(true));
        assert_eq!(sent, reported.lock().unwrap().as_slice());
    }

    fn responder_with_hook(
        runtime: Handle,
    ) -> (
        GufoHttpResponder,
        oneshot::Receiver<Response<ResponseBody>>,
        std::sync::mpsc::Receiver<bool>,
    ) {
        let (answer, answered) = oneshot::channel();
        let (_stop, shutdown) = watch::channel(false);
        let cancel = Arc::new(GufoHttpCancel::new(shutdown.clone()));
        let mut responder = GufoHttpResponder::new(
            answer,
            None,
            runtime,
            shutdown,
            cancel,
            false,
            false,
            Duration::ZERO,
        );
        let (told, heard) = std::sync::mpsc::channel();
        responder.on_delivered(Delivered::new(move |whole| told.send(whole).unwrap()));
        (responder, answered, heard)
    }

    #[tokio::test]
    async fn a_buffered_body_is_delivered_once_hyper_took_its_only_frame() {
        for taken in [true, false] {
            let (mut responder, answered, heard) = responder_with_hook(Handle::current());
            responder.respond_buffered(200, Vec::new(), Bytes::from_static(b"audio"));
            let mut body = answered.await.unwrap().into_body();
            assert!(heard.try_recv().is_err(), "told before hyper was done");
            if taken {
                assert!(body.frame().await.unwrap().unwrap().is_data());
            }
            drop(body);
            assert_eq!(heard.try_recv(), Ok(taken));
        }
    }

    #[tokio::test]
    async fn a_large_buffered_body_goes_to_hyper_in_pieces_and_is_delivered_after_the_last() {
        const SIZE: usize = 3 * WATCHED_PIECE_BYTES + 5;
        let (mut responder, answered, heard) = responder_with_hook(Handle::current());
        responder.respond_buffered(200, Vec::new(), Bytes::from(vec![b'x'; SIZE]));
        let mut body = answered.await.unwrap().into_body();
        let mut sizes = Vec::new();
        while !body.is_end_stream() {
            let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
            sizes.push(frame.len());
            assert!(heard.try_recv().is_err(), "told before the last piece");
        }
        assert_eq!(sizes, [WATCHED_PIECE_BYTES, WATCHED_PIECE_BYTES, WATCHED_PIECE_BYTES, 5]);
        drop(body);
        assert_eq!(heard.try_recv(), Ok(true));
    }

    #[tokio::test]
    async fn a_streamed_body_is_delivered_only_when_it_ended_whole() {
        for whole in [true, false] {
            let (mut responder, answered, heard) = responder_with_hook(Handle::current());
            let handler = std::thread::spawn(move || {
                responder.respond_stream(200, Vec::new(), false, |write| write(b"piece") && whole)
            });
            let mut body = answered.await.unwrap().into_body();
            while let Some(Ok(_)) = body.frame().await {}
            assert!(heard.try_recv().is_err(), "told before hyper was done");
            drop(body);
            handler.join().unwrap();
            assert_eq!(heard.recv(), Ok(whole));
        }
    }

    #[tokio::test]
    async fn a_hook_of_a_response_never_made_is_told_it_was_not_delivered() {
        let (responder, _answered, heard) = responder_with_hook(Handle::current());
        drop(responder);
        assert_eq!(heard.recv(), Ok(false));
    }

    /// The connection still holds the stream, so only the stop tells.
    #[test]
    fn a_stream_of_a_handler_that_saw_the_stop_does_not_count_as_sent() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        for (stops, asks) in [(false, true), (true, false), (true, true)] {
            let (answer, mut answered) = oneshot::channel();
            let (stop, shutdown) = watch::channel(false);
            let cancel = Arc::new(GufoHttpCancel::new(shutdown.clone()));
            let mut responder = GufoHttpResponder::new(
                answer,
                None,
                runtime.handle().clone(),
                shutdown,
                Arc::clone(&cancel),
                false,
                false,
                Duration::ZERO,
            );
            let sent = responder.respond_stream(200, Vec::new(), false, |write| {
                stop.send_replace(stops);
                assert!(!asks || cancel.is_cancelled() == stops);
                write(b"text")
            });
            assert_eq!(sent, !(stops && asks));
            assert!(answered.try_recv().is_ok());
        }
    }
}
