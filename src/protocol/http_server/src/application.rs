//! What the transport serves: an [`Application`] answers each request, and an
//! [`Exchange`] carries what the transport knows of the request besides its
//! head. [`Exchange::run`] is the one hop to a blocking thread.

use std::ffi::c_int;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::request::Parts;
use http::{Method, Request, Response, StatusCode, Version};
use http_body_util::combinators::UnsyncBoxBody;
use hyper::upgrade::OnUpgrade;
use tokio::runtime::Handle;
use tokio::sync::{oneshot, watch};

use crate::bridge::{GufoHttpCancel, GufoHttpResponder, ResponseBody};
use crate::connection::{ConnSlot, json_error};
use crate::{GufoHttpHeaderView, GufoHttpRequestView, GufoHttpSliceView};

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;
pub type Reply = Response<UnsyncBoxBody<Bytes, BoxError>>;
pub type ReplyFuture = Pin<Box<dyn Future<Output = Reply> + Send>>;

pub trait Application: Send + Sync + 'static {
    /// Answers one request. Runs on an async worker, which it must not block.
    fn call(&self, request: Request<Exchange>) -> ReplyFuture;

    /// Whether the device is lost; the first call that finds it so starts the
    /// shutdown. The listener asks every 100 ms.
    fn device_lost(&self) -> bool;

    /// The whole reply to a health poll that found no connection free. It must
    /// not wait: no request slot bounds it. `None` closes the poll unanswered.
    fn liveness(&self) -> Option<Vec<u8>>;
}

/// A request's body and connection state, handed over by the transport.
pub struct Exchange {
    pub(crate) body: Bytes,
    /// The status the transport refused the request with before reading it
    /// whole. The body is then empty and the connection closes afterwards.
    pub(crate) rejection: Option<u16>,
    pub(crate) peer: Option<IpAddr>,
    pub(crate) upgrade: Option<OnUpgrade>,
    pub(crate) force_close: bool,
    pub(crate) sse_heartbeat_interval: Duration,
    pub(crate) runtime: Handle,
    pub(crate) shutdown: watch::Receiver<bool>,
    pub(crate) slot: Arc<ConnSlot>,
}

/// Cancels the request when its reply is no longer awaited.
struct CancelOnDrop {
    cancel: Arc<GufoHttpCancel>,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.cancel();
        }
    }
}

impl Exchange {
    pub fn rejection(&self) -> Option<u16> {
        self.rejection
    }

    /// Runs `handler` on a blocking thread and resolves to the response it
    /// sends. The connection stays counted until the handler returns, also
    /// when its client has left.
    pub async fn run<F>(self, head: Parts, handler: F) -> Response<ResponseBody>
    where
        F: FnOnce(&HandlerRequest, &mut GufoHttpResponder) + Send + 'static,
    {
        let cancel = Arc::new(GufoHttpCancel::new(self.shutdown.clone()));
        let mut guard = CancelOnDrop { cancel: Arc::clone(&cancel), armed: true };
        let (resp_tx, resp_rx) = oneshot::channel();
        let runtime = self.runtime.clone();
        runtime.spawn_blocking(move || {
            let Self {
                body,
                peer,
                upgrade,
                force_close,
                sse_heartbeat_interval,
                runtime,
                shutdown,
                slot,
                ..
            } = self;
            let _slot = slot;
            let client = peer.map_or_else(
                || "anonymous".to_string(),
                |ip| crate::forwarded::client_addr(ip, &head.headers).to_string(),
            );
            let mut responder = GufoHttpResponder::new(
                resp_tx,
                upgrade,
                runtime,
                shutdown,
                Arc::clone(&cancel),
                head.method == Method::HEAD,
                force_close,
                sse_heartbeat_interval,
            );
            let request = HandlerRequest { head, body, client, cancel };
            handler(&request, &mut responder);
            if !responder.has_responded() {
                let _ = responder.respond_buffered(
                    500,
                    Vec::new(),
                    Bytes::from_static(
                        br#"{"error":{"message":"handler did not send a response","type":"internal_error","code":"server_exception"}}"#,
                    ),
                );
            }
        });
        let reply = resp_rx.await;
        if guard.cancel.stop_seen() {
            return std::future::pending().await;
        }
        match reply {
            Ok(resp) => {
                guard.armed = false;
                resp
            }
            Err(_) => json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal server error",
                "internal_error",
                "server_exception",
                true,
            ),
        }
    }
}

/// A request as a blocking handler sees it.
pub struct HandlerRequest {
    head: Parts,
    body: Bytes,
    client: String,
    cancel: Arc<GufoHttpCancel>,
}

fn slice(bytes: &[u8]) -> GufoHttpSliceView {
    GufoHttpSliceView { data: bytes.as_ptr(), len: bytes.len() }
}

impl HandlerRequest {
    pub fn method(&self) -> &str {
        self.head.method.as_str()
    }

    pub fn path(&self) -> &str {
        self.head.uri.path()
    }

    pub fn query(&self) -> &str {
        self.head.uri.query().unwrap_or("")
    }

    pub fn headers(&self) -> &http::HeaderMap {
        &self.head.headers
    }

    /// The socket peer, or for a loopback peer the client a local proxy named
    /// in `X-Forwarded-For`.
    pub fn client(&self) -> &str {
        &self.client
    }

    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// The flag that is set once the client gives the request up; valid while
    /// the request is.
    pub fn cancel(&self) -> *const GufoHttpCancel {
        Arc::as_ptr(&self.cancel)
    }

    /// Passes the request to `call` in its C form, valid for that call.
    pub fn with_view<R>(&self, id: u64, call: impl FnOnce(&GufoHttpRequestView) -> R) -> R {
        let headers: Vec<GufoHttpHeaderView> = self
            .head
            .headers
            .iter()
            .map(|(name, value)| GufoHttpHeaderView {
                name: slice(name.as_str().as_bytes()),
                value: slice(value.as_bytes()),
            })
            .collect();
        call(&GufoHttpRequestView {
            method: slice(self.method().as_bytes()),
            path: slice(self.path().as_bytes()),
            query: slice(self.query().as_bytes()),
            body: slice(&self.body),
            headers: if headers.is_empty() { std::ptr::null() } else { headers.as_ptr() },
            headers_len: headers.len(),
            client_addr: slice(self.client.as_bytes()),
            http11: c_int::from(self.head.version == Version::HTTP_11),
            cancel: Arc::as_ptr(&self.cancel),
            id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::StreamItem;
    use crate::connection::ConnectionTracker;
    use http_body_util::BodyExt;
    use std::sync::Mutex;
    use tokio::sync::mpsc;
    use tokio::time::timeout;

    #[tokio::test]
    async fn an_answer_of_a_handler_that_saw_the_stop_is_not_sent() {
        for (stops, asks) in [(false, true), (true, false), (true, true)] {
            let (stop, shutdown) = watch::channel(false);
            let exchange = Exchange {
                body: Bytes::new(),
                rejection: None,
                peer: None,
                upgrade: None,
                force_close: false,
                sse_heartbeat_interval: Duration::ZERO,
                runtime: Handle::current(),
                shutdown,
                slot: Arc::new(ConnSlot::new(Arc::new(ConnectionTracker::new()), 0)),
            };
            let (start, started) = std::sync::mpsc::channel();
            let (answered, answer) = oneshot::channel();
            let head = Request::new(()).into_parts().0;
            let mut reply = Box::pin(exchange.run(head, move |request, responder| {
                assert!(started.recv().is_ok());
                assert!(!stops || stop.send(true).is_ok());
                assert!(!asks || request.cancel.is_cancelled() == stops);
                let _ = responder.respond_buffered(499, Vec::new(), Bytes::new());
                assert!(answered.send(stop).is_ok());
            }));
            assert!(timeout(Duration::ZERO, &mut reply).await.is_err());
            assert!(start.send(()).is_ok());
            let _stop = answer.await.expect("the handler answers");
            assert_eq!(timeout(Duration::ZERO, &mut reply).await.is_err(), stops && asks);
        }
    }

    #[tokio::test]
    async fn a_stream_sends_nothing_once_its_handler_saw_the_stop() {
        let (stop, shutdown) = watch::channel(false);
        let (items, rx) = mpsc::channel(4);
        let cancel = Arc::new(GufoHttpCancel::new(shutdown));
        let mut body = ResponseBody::Stream {
            rx,
            heartbeat: None,
            heartbeat_interval: Duration::ZERO,
            on_heartbeat: Arc::new(Mutex::new(None)),
            cancel: Arc::clone(&cancel),
            done: false,
            yielded_chunk: false,
            pending_abort: false,
        };
        assert!(stop.send(true).is_ok());
        for sent in [true, false] {
            assert!(items.try_send(StreamItem::Chunk(Bytes::from_static(b"text"))).is_ok());
            assert_eq!(timeout(Duration::ZERO, body.frame()).await.is_ok(), sent);
            assert!(cancel.is_cancelled());
        }
    }
}
