//! The router, and what every request shares: its number, log lines and
//! headers.

use crate::ffi::{GUFO_API_LOG_DEBUG, GUFO_API_LOG_ERROR, GUFO_API_LOG_INFO, GufoApiRequestLog};
use crate::host::{Host, Raised, view};
use crate::reply::Answer;
use crate::{health, llama, models, wire};
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, any};
use bytes::Bytes;
use gufo_http_server::{
    Application, Exchange, GufoHttpResponder, HandlerRequest, Reply, ReplyFuture, ResponseBody,
};
use http::Method;
use http::request::Parts;
use http_body_util::BodyExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tower_service::Service;

/// Requests are numbered across every server of the process.
static NEXT_REQUEST: AtomicU64 = AtomicU64::new(0);

fn next_request() -> u64 {
    NEXT_REQUEST.fetch_add(1, Ordering::Relaxed) + 1
}

/// Answers a request on a blocking thread: the callbacks may take locks.
type Route = fn(&Host, &HandlerRequest) -> Result<Answer, Raised>;

/// The exchange travels through the router beside the request, so its body is
/// neither wrapped nor copied.
#[derive(Clone)]
struct Pending(Arc<Mutex<Option<Exchange>>>);

/// The level of a request's log lines when nothing went wrong.
fn log_level(method: &str, path: &str) -> u32 {
    let info = matches!(method, "POST" | "DELETE")
        || matches!(path, "/v1/models" | "/v1/realtime" | "/v1/audio/speech/stream")
        || path.ends_with("/content");
    if info { GUFO_API_LOG_INFO } else { GUFO_API_LOG_DEBUG }
}

/// Runs a Rust route: logs, answers and logs again, as the C++ dispatch does
/// for its handlers.
fn answer(
    host: &Host,
    request: &HandlerRequest,
    responder: &mut GufoHttpResponder,
    refused: bool,
    route: impl FnOnce(&Host, &HandlerRequest) -> Result<Answer, Raised>,
) {
    let start = Instant::now();
    let id = format!("r{}", next_request());
    let (method, path) = (request.method(), request.path());
    let level = log_level(method, path);
    if !refused && host.log_enabled(level) {
        let bytes = request.body().len();
        let line =
            format!("request={id} event=received method={method} path={path} body_bytes={bytes}");
        host.log(level, "http", line.as_bytes());
    }
    let log_request = |status: u16, details: &str, outcome: &str, level: u32| {
        host.log_request(&GufoApiRequestLog {
            id: view(id.as_bytes()),
            method: view(method.as_bytes()),
            path: view(path.as_bytes()),
            status: i32::from(status),
            duration_ms: start.elapsed().as_secs_f64() * 1e3,
            details: view(details.as_bytes()),
            outcome: view(outcome.as_bytes()),
            level,
        });
    };
    let send = |responder: &mut GufoHttpResponder, answer: Answer| {
        let headers = wire::header_list(&answer, &id);
        responder.respond_buffered(answer.status, headers, Bytes::from(answer.body))
    };
    match route(host, request) {
        Ok(answer) => {
            let _ = host.device_lost();
            let status = answer.status;
            let details = answer.error_code.map(|code| format!(" error_code={code}"));
            let connected = send(responder, answer);
            if status >= 400 || !connected || host.log_enabled(level) {
                let outcome = if connected { "completed" } else { "disconnected" };
                log_request(status, details.as_deref().unwrap_or_default(), outcome, level);
            }
        }
        Err(Raised(message)) => {
            let message = if message.is_empty() { b"generation failed".to_vec() } else { message };
            let mut line = format!("request={id} event=server_exception reason=").into_bytes();
            line.extend_from_slice(&message);
            host.log(GUFO_API_LOG_ERROR, "http", &line);
            let answer = Answer::error(500, &message, "internal_error", "server_exception");
            log_request(500, "error_code=server_exception", "failed", GUFO_API_LOG_INFO);
            send(responder, answer);
        }
    }
    let _ = host.device_lost();
}

/// Runs the C++ handler of a request that no Rust route takes: the same single
/// hop to a blocking thread as a Rust route, with the body as it was read.
async fn handle_in_cpp(
    host: Arc<Host>,
    head: Parts,
    exchange: Exchange,
) -> http::Response<ResponseBody> {
    exchange
        .run(head, move |request, responder| {
            request.with_view(next_request(), |view| host.handle(view, responder));
        })
        .await
}

fn take_exchange(request: Request) -> (Parts, Option<Exchange>) {
    let (mut head, _) = request.into_parts();
    let exchange = head
        .extensions
        .remove::<Pending>()
        .and_then(|pending| pending.0.lock().ok().and_then(|mut exchange| exchange.take()));
    (head, exchange)
}

/// `Api::call` always attaches an exchange.
fn no_exchange() -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = http::StatusCode::INTERNAL_SERVER_ERROR;
    response
}

async fn fallback(State(host): State<Arc<Host>>, request: Request) -> Response {
    match take_exchange(request) {
        (head, Some(exchange)) => handle_in_cpp(host, head, exchange).await.map(Body::new),
        (_, None) => no_exchange(),
    }
}

/// A route for GET alone. It is registered for every method, because axum
/// would answer HEAD with it and other methods with 405; those requests go to
/// the C++ route table, which answers 404.
fn get(route: Route) -> MethodRouter<Arc<Host>> {
    any(move |State(host): State<Arc<Host>>, request: Request| async move {
        if request.method() != Method::GET {
            return fallback(State(host), request).await;
        }
        let (head, Some(exchange)) = take_exchange(request) else { return no_exchange() };
        exchange
            .run(head, move |request, responder| answer(&host, request, responder, false, route))
            .await
            .map(Body::new)
    })
}

pub struct Api {
    host: Arc<Host>,
    router: Router,
}

impl Api {
    pub fn new(host: Host) -> Self {
        let host = Arc::new(host);
        let mut router = Router::new().fallback(fallback);
        let mut add = |paths: &[&str], route: Route| {
            for path in paths {
                router = std::mem::take(&mut router).route(path, get(route));
            }
        };
        add(&["/", "/health", "/v1/health", "/healthz"], health::health);
        add(&["/ready", "/v1/ready", "/readyz"], health::ready);
        add(&["/v1/models", "/models"], models::models);
        if host.has_metrics() {
            add(&["/metrics", "/v1/metrics"], health::metrics);
        }
        if host.has_text() {
            add(&["/props"], llama::props);
            add(&["/slots", "/v1/slots"], llama::slots);
        }
        Self { router: router.with_state(Arc::clone(&host)), host }
    }
}

fn boxed<B>(response: http::Response<B>) -> Reply
where
    B: axum::body::HttpBody<Data = Bytes> + Send + 'static,
    B::Error: Into<gufo_http_server::BoxError>,
{
    response.map(|body| body.map_err(Into::into).boxed_unsync())
}

impl Application for Api {
    fn call(&self, request: http::Request<Exchange>) -> ReplyFuture {
        let (mut head, exchange) = request.into_parts();
        // Neither depends on the path, and a refused request must not reach a
        // route: its body is missing.
        let refused = exchange.rejection();
        if refused.is_some() || head.method == Method::OPTIONS {
            let host = Arc::clone(&self.host);
            let reply = exchange.run(head, move |request, responder| {
                answer(&host, request, responder, refused.is_some(), |_, request| {
                    Ok(refused.map_or_else(|| wire::preflight(request.headers()), Answer::refused))
                });
            });
            return Box::pin(async move { boxed(reply.await) });
        }
        head.extensions.insert(Pending(Arc::new(Mutex::new(Some(exchange)))));
        let reply = self.router.clone().call(Request::from_parts(head, Body::empty()));
        Box::pin(async move { boxed(reply.await.unwrap_or_else(|never| match never {})) })
    }

    fn device_lost(&self) -> bool {
        self.host.device_lost()
    }

    fn liveness(&self) -> Option<Vec<u8>> {
        Some(wire::frame(&health::answer(&self.host)))
    }
}
