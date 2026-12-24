//! The router, and what every request shares: its number, log lines and
//! headers.

use crate::ffi::{
    GUFO_API_LOG_DEBUG, GUFO_API_LOG_ERROR, GUFO_API_LOG_INFO, GufoApiCancel, GufoApiRequestLog,
};
use crate::host::{Host, Raised, view};
use crate::reply::{Answer, Answered, Broken, Ended, Socket, SocketFailed, Stream};
use crate::{
    cache_events, chat, completions, decision, embeddings, health, images, llama, media, models,
    rerank, sdapi, socket, speech, text, transcription, unavailable, video, wire,
};
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{MethodRouter, any};
use bytes::Bytes;
use gufo_http_server::{
    Application, Exchange, GufoHttpResponder, HandlerRequest, HeartbeatCallback, Reply,
    ReplyFuture, ResponseBody, gufo_http_cancel_is_cancelled, gufo_http_cancel_release,
    gufo_http_cancel_retain,
};
use http::header::{AsHeaderName, CONTENT_TYPE};
use http::request::Parts;
use http::{HeaderMap, HeaderValue, Method};
use http_body_util::BodyExt;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tower_service::Service;

/// Requests are numbered across every server of the process.
static NEXT_REQUEST: AtomicU64 = AtomicU64::new(0);

fn next_request() -> u64 {
    NEXT_REQUEST.fetch_add(1, Ordering::Relaxed) + 1
}

/// A request as a route sees it.
pub struct Call<'a> {
    /// As the log and `X-Request-Id` call it.
    pub id: &'a str,
    pub method: &'a str,
    pub path: &'a str,
    pub query: &'a str,
    /// Whom the scheduler counts the request to.
    pub client: &'a str,
    pub headers: &'a HeaderMap,
    pub body: &'a [u8],
    pub cancel: GufoApiCancel,
}

impl Call<'_> {
    /// The first header of that name, empty without one.
    pub fn header(&self, name: impl AsHeaderName) -> &[u8] {
        self.headers.get(name).map_or(b"", HeaderValue::as_bytes)
    }

    pub fn content_type(&self) -> &[u8] {
        self.header(CONTENT_TYPE)
    }
}

/// How much of a file is read at a time.
const FILE_CHUNK: usize = 1 << 16;

/// Sends `file` until its end, a read error, or the client leaves.
fn send_file(mut file: File, write: &mut dyn FnMut(&[u8]) -> bool) {
    let mut chunk = vec![0; FILE_CHUNK];
    loop {
        match file.read(&mut chunk) {
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Ok(0) | Err(_) => return,
            Ok(count) => {
                if !write(&chunk[..count]) {
                    return;
                }
            }
        }
    }
}

/// Answers a request on a blocking thread: the callbacks may take locks.
pub type Route = for<'a> fn(&'a Host, &'a Call<'a>) -> Result<Answered<'a>, Raised>;

#[derive(Clone, Copy, PartialEq)]
pub enum Methods {
    /// GET alone; the C++ route table answers other methods.
    Get,
    /// POST alone, as `Get`.
    Post,
    GetPost,
    /// Every method; the route refuses those it does not take.
    Any,
}

impl Methods {
    fn take(self, method: &str) -> bool {
        match self {
            Self::Get => method == "GET",
            Self::Post => method == "POST",
            Self::GetPost => matches!(method, "GET" | "POST"),
            Self::Any => true,
        }
    }
}

pub type Entry = (&'static [&'static str], Methods, Route);

const RERANK: &[&str] = &["/v1/rerank", "/v1/reranking", "/rerank", "/reranking", "/v2/rerank"];

/// The Rust routes of a server.
const IMAGES: &[&str] = &["/v1/images/generations", "/v1/images/edits"];

const SPEECH: &[&str] = &["/v1/audio/speech", "/v1/audio/voices"];

const SPEECH_SOCKET: &[&str] = &["/v1/audio/speech/stream"];

const REALTIME: &[&str] = &["/v1/realtime"];

const TRANSCRIPTIONS: &[&str] = &["/v1/audio/transcriptions"];

pub fn routes(host: &Host) -> Vec<Entry> {
    let mut routes: Vec<Entry> = vec![
        (&["/", "/health", "/v1/health", "/healthz"], Methods::Get, health::health),
        (&["/ready", "/v1/ready", "/readyz"], Methods::Get, health::ready),
        (&["/v1/models", "/models"], Methods::Get, models::models),
        (&["/v1/systemone"], Methods::Any, decision::decide),
    ];
    if host.has_metrics() {
        routes.push((&["/metrics", "/v1/metrics"], Methods::Get, health::metrics));
    }
    if host.has_text() {
        routes.push((&["/props"], Methods::Get, llama::props));
        routes.push((&["/slots", "/v1/slots"], Methods::Get, llama::slots));
    }
    if host.text().is_some() {
        let mut post = |path: &'static [&'static str], route: Route| {
            routes.push((path, Methods::Post, route));
        };
        post(&["/completion"], text::completion);
        post(&["/v1/chat/completions"], chat::completions);
        post(&["/v1/completions"], completions::completions);
        post(&["/v1/responses"], chat::responses);
        post(&["/v1/messages"], chat::messages);
        post(&["/tokenize"], text::tokenize);
        post(&["/apply-template"], text::apply_template);
        post(&["/v1/chat/completions/input_tokens"], text::count_chat);
        post(&["/v1/responses/input_tokens"], text::count_responses);
        post(&["/v1/messages/count_tokens"], text::count_messages);
        post(&["/infill"], text::unavailable);
        if host.embeddings().is_none() {
            post(&["/v1/embeddings"], text::unavailable);
        }
        if host.rerank().is_none() {
            post(RERANK, text::unavailable);
        }
        if host.images().is_none() {
            post(&["/sdapi/v1/txt2img", "/sdapi/v1/img2img"], text::unavailable);
            routes.push((&["/sdapi/v1/loras"], Methods::Get, text::unavailable_list));
        }
        routes.push((&["/lora-adapters"], Methods::GetPost, text::lora_adapters));
    }
    // Without the service the C++ route table answers these.
    if host.embeddings().is_some() {
        let paths = &["/v1/embeddings", "/embeddings", "/embedding"];
        routes.push((paths, Methods::Any, embeddings::embeddings));
    }
    if host.rerank().is_some() {
        routes.push((RERANK, Methods::Any, rerank::rerank));
    }
    if host.images().is_some() {
        routes.push((IMAGES, Methods::Any, images::images));
        routes.push((&["/sdapi/v1/", "/sdapi/v1/{*route}"], Methods::Any, sdapi::sdapi));
    } else {
        routes.push((IMAGES, Methods::Any, unavailable::images));
    }
    if host.media().is_some() {
        let paths = &[
            "/v1/images/upscale",
            "/v1/audio/music",
            "/v1/audio/music/",
            "/v1/audio/music/{*job}",
            "/v1/audio/sound-effects",
            "/v1/audio/sound-effects/",
            "/v1/audio/sound-effects/{*job}",
            "/v1/videos/upscale",
            "/v1/videos/upscale/",
            "/v1/videos/upscale/{*job}",
            "/v1/videos/interpolate",
            "/v1/videos/interpolate/",
            "/v1/videos/interpolate/{*job}",
            "/v1/3d/generations",
            "/v1/3d/generations/",
            "/v1/3d/generations/{*job}",
        ];
        routes.push((paths, Methods::Any, media::media));
    }
    routes.push((&["/v1/videos", "/v1/videos/", "/v1/videos/{*job}"], Methods::Any, video::video));
    if host.transcriber().is_some() {
        routes.push((TRANSCRIPTIONS, Methods::Any, transcription::transcriptions));
        routes.push((REALTIME, Methods::Any, socket::realtime));
    } else {
        routes.push((TRANSCRIPTIONS, Methods::Any, unavailable::transcription));
        routes.push((REALTIME, Methods::Any, unavailable::realtime));
    }
    if host.speech().is_some() {
        routes.push((SPEECH, Methods::Any, speech::speech));
        routes.push((SPEECH_SOCKET, Methods::Any, socket::speech));
    } else {
        routes.push((SPEECH, Methods::Any, unavailable::speech));
        routes.push((SPEECH_SOCKET, Methods::Any, unavailable::speech_socket));
    }
    if host.has_voice_page() {
        routes.push((&["/voice"], Methods::Get, unavailable::voice_page));
    }
    if host.cache_log().is_some() {
        routes.push((&["/cache"], Methods::Get, cache_events::listing));
        routes.push((&["/cache/events"], Methods::Get, cache_events::events));
    }
    routes
}

/// Whether the router's `pattern` takes `path`.
fn takes(pattern: &str, path: &str) -> bool {
    match pattern.split_once("{*") {
        Some((prefix, _)) => path.len() > prefix.len() && path.starts_with(prefix),
        None => path == pattern,
    }
}

/// The Rust route of a request, if it has one.
pub fn route_of(host: &Host, method: &str, path: &str) -> Option<Route> {
    routes(host)
        .into_iter()
        .find(|(paths, methods, _)| {
            paths.iter().any(|pattern| takes(pattern, path)) && methods.take(method)
        })
        .map(|(_, _, route)| route)
}

pub fn answer_call<'a>(host: &'a Host, call: &'a Call<'a>) -> Option<Result<Answered<'a>, Raised>> {
    route_of(host, call.method, call.path).map(|route| route(host, call))
}

/// The exchange travels through the router beside the request, so its body is
/// neither wrapped nor copied.
#[derive(Clone)]
struct Pending(Arc<Mutex<Option<Exchange>>>);

/// Text generation, whose bodies and replies `--trace` records. Media routes
/// carry payloads the trace does not explain.
fn is_traced(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/completion"
                | "/v1/completions"
                | "/v1/chat/completions"
                | "/v1/responses"
                | "/v1/messages"
        )
}

/// The level of a request's log lines when nothing went wrong.
fn log_level(method: &str, path: &str) -> u32 {
    let info = matches!(method, "POST" | "DELETE")
        || matches!(path, "/v1/models" | "/v1/realtime" | "/v1/audio/speech/stream")
        || path.ends_with("/content");
    if info { GUFO_API_LOG_INFO } else { GUFO_API_LOG_DEBUG }
}

extern "C" fn cancelled(context: *const c_void) -> c_int {
    // SAFETY: the context is the request's flag, alive while a route runs.
    #[allow(unsafe_code)]
    unsafe {
        gufo_http_cancel_is_cancelled(context.cast())
    }
}

extern "C" fn retain(context: *const c_void) -> *const c_void {
    // SAFETY: as for `cancelled`.
    #[allow(unsafe_code)]
    unsafe {
        gufo_http_cancel_retain(context.cast()).cast()
    }
}

extern "C" fn release(context: *const c_void) {
    // SAFETY: the context is a reference that `retain` returned.
    #[allow(unsafe_code)]
    unsafe {
        gufo_http_cancel_release(context.cast());
    }
}

fn request_cancel(request: &HandlerRequest) -> GufoApiCancel {
    GufoApiCancel {
        cancelled: Some(cancelled),
        context: request.cancel().cast(),
        retain: Some(retain),
        release: Some(release),
    }
}

/// Runs a Rust route: logs, answers and logs again, as the C++ dispatch does
/// for its handlers.
fn answer(
    host: &Host,
    request: &HandlerRequest,
    responder: &mut GufoHttpResponder,
    refused: bool,
    route: impl for<'a> FnOnce(&'a Host, &'a Call<'a>) -> Result<Answered<'a>, Raised>,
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
    let log_request = |status: u16, details: &[u8], outcome: &str, level: u32| {
        host.log_request(&GufoApiRequestLog {
            id: view(id.as_bytes()),
            method: view(method.as_bytes()),
            path: view(path.as_bytes()),
            status: i32::from(status),
            duration_ms: start.elapsed().as_secs_f64() * 1e3,
            details: view(details),
            outcome: view(outcome.as_bytes()),
            level,
        });
    };
    let send = |responder: &mut GufoHttpResponder, answer: Answered<'_>| {
        let headers = wire::header_list(&answer, &id);
        if let Some(file) = answer.file {
            return responder.respond_stream(answer.status, headers, false, |write| {
                send_file(file, write);
                true
            });
        }
        responder.respond_buffered(answer.status, headers, Bytes::from(answer.body))
    };
    let traced = !refused && is_traced(method, path) && host.trace_enabled();
    if traced {
        host.trace_request(&id, method, path, request.body());
    }
    let log_raised = |message: Vec<u8>, status: u16, outcome: &str| {
        let message = if message.is_empty() { b"generation failed".to_vec() } else { message };
        let mut line = format!("request={id} event=server_exception reason=").into_bytes();
        if line.try_reserve_exact(message.len()).is_ok() {
            line.extend_from_slice(&message);
        }
        host.log(GUFO_API_LOG_ERROR, "http", &line);
        log_request(status, b"error_code=server_exception", outcome, GUFO_API_LOG_INFO);
        message
    };
    let call = Call {
        id: &id,
        method,
        path,
        query: request.query(),
        client: request.client(),
        headers: request.headers(),
        body: request.body(),
        cancel: request_cancel(request),
    };
    let whole = |responder: &mut GufoHttpResponder, mut answer: Answered<'_>| {
        let status = answer.status;
        let _ = host.device_lost();
        let mut details = std::mem::take(&mut answer.details);
        if let Some(code) = answer.error_code.take() {
            details.extend_from_slice(format!(" error_code={code}").as_bytes());
        }
        // The model gave up: logged as an exception, before the reply.
        if answer.failed {
            log_request(status, details.trim_ascii_start(), "failed", GUFO_API_LOG_INFO);
            if traced {
                host.trace_response(&id, status, "failed", false, &answer.body);
            }
            send(responder, answer);
            return;
        }
        let body = traced.then(|| Bytes::from(std::mem::take(&mut answer.body)));
        let connected = match &body {
            Some(body) => {
                let headers = wire::header_list(&answer, &id);
                responder.respond_buffered(status, headers, body.clone())
            }
            None => send(responder, answer),
        };
        let outcome = if connected { "completed" } else { "disconnected" };
        if status >= 400 || !connected || host.log_enabled(level) {
            log_request(status, &details, outcome, level);
        }
        if let Some(body) = body {
            host.trace_response(&id, status, outcome, false, &body);
        }
    };
    let failed = |responder: &mut GufoHttpResponder, Raised(message): Raised| {
        let message = log_raised(message, 500, "failed");
        let (kind, code) = ("internal_error", "server_exception");
        let answer = Answer::error_from(500, &message, kind, code)
            .unwrap_or_else(|Raised(text)| Answer::error(500, &text, kind, code));
        if traced {
            host.trace_response(&id, 500, "failed", false, &answer.body);
        }
        send(responder, answer);
    };
    let streamed = |responder: &mut GufoHttpResponder, stream: Stream<'_>, status: u16, headers| {
        let Stream { events, defer, run } = stream;
        let sent = traced.then(|| Arc::new(Mutex::new(Vec::new())));
        let pings =
            sent.clone().map(|sent| HeartbeatCallback::from_fn(move |ping| record(&sent, ping)));
        let trace = |outcome: &str| {
            if let Some(sent) = &sent {
                let sent = sent.lock().map(|mut sent| std::mem::take(&mut *sent));
                host.trace_response(&id, status, outcome, true, &sent.unwrap_or_default());
            }
        };
        let mut ended = Ended::default();
        let written =
            responder.try_respond_stream(status, headers, events, defer, pings, |write| {
                ended = match &sent {
                    None => run(write),
                    Some(sent) => run(&mut |piece| {
                        let connected = write(piece);
                        if connected {
                            record(sent, piece);
                        }
                        connected
                    }),
                }?;
                let _ = host.device_lost();
                Ok(ended.error_code.is_none() || ended.error_sent)
            });
        match written {
            Ok(connected) => {
                let Ended { mut details, error_code, .. } = ended;
                let mut outcome = if connected { "completed" } else { "disconnected" };
                if let Some(code) = error_code {
                    outcome = "stream_error";
                    details.extend_from_slice(format!(" error_code={code}").as_bytes());
                }
                if !connected || host.log_enabled(level) {
                    log_request(status, &details, outcome, level);
                }
                trace(outcome);
            }
            Err((Broken::Instead(answer), false)) => whole(responder, *answer),
            Err((Broken::Raised(raised), false)) => failed(responder, raised),
            Err((broken, true)) => {
                match broken {
                    Broken::Raised(Raised(message)) => {
                        log_raised(message, status, "stream_error");
                    }
                    // Too late to send it; the log names its error.
                    Broken::Instead(answer) => {
                        let code = answer.error_code.unwrap_or_default();
                        let details = format!("error_code={code}");
                        log_request(status, details.as_bytes(), "stream_error", GUFO_API_LOG_INFO);
                    }
                }
                trace("stream_error");
            }
        }
    };
    let upgraded = |responder: &mut GufoHttpResponder, socket: Socket<'_>, headers| {
        const STATUS: u16 = 101;
        let mut served = Ok(());
        // The session runs in here; its request is logged once it ends.
        let connected = responder.respond_socket(headers, |session| served = (socket.0)(session));
        match served {
            Ok(()) => {
                let outcome = if connected { "completed" } else { "disconnected" };
                if !connected || host.log_enabled(level) {
                    log_request(STATUS, b"", outcome, level);
                }
            }
            Err(SocketFailed::Raised(Raised(message))) => {
                log_raised(message, STATUS, "stream_error");
            }
            Err(SocketFailed::Unknown) => {
                let details = b"error_code=server_exception";
                log_request(STATUS, details, "stream_error", GUFO_API_LOG_INFO);
            }
        }
    };
    match route(host, &call) {
        Ok(mut answer) if answer.socket.is_some() => {
            let headers = wire::header_list(&answer, &id);
            if let Some(socket) = answer.socket.take() {
                upgraded(responder, socket, headers);
            }
        }
        Ok(mut answer) => match answer.stream.take() {
            Some(stream) => {
                let headers = wire::header_list(&answer, &id);
                streamed(responder, stream, answer.status, headers);
            }
            None => whole(responder, answer),
        },
        Err(raised) => failed(responder, raised),
    }
    let _ = host.device_lost();
}

/// Adds what the client was sent to the trace, or drops it without memory.
fn record(sent: &Mutex<Vec<u8>>, piece: &[u8]) {
    if let Ok(mut sent) = sent.lock()
        && sent.try_reserve(piece.len()).is_ok()
    {
        sent.extend_from_slice(piece);
    }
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
        (head, Some(exchange)) if host.has_handler() => {
            handle_in_cpp(host, head, exchange).await.map(Body::new)
        }
        (head, Some(exchange)) => run_route(host, head, exchange, unavailable::no_route).await,
        (_, None) => no_exchange(),
    }
}

/// A route, registered for every method: axum would answer HEAD with a GET
/// route and other methods with 405. A method the route does not take gets
/// the 404 of a path without a route.
fn handler(methods: Methods, route: Route) -> MethodRouter<Arc<Host>> {
    any(move |State(host): State<Arc<Host>>, request: Request| async move {
        if !methods.take(request.method().as_str()) {
            return fallback(State(host), request).await;
        }
        let (head, Some(exchange)) = take_exchange(request) else { return no_exchange() };
        run_route(host, head, exchange, route).await
    })
}

async fn run_route(host: Arc<Host>, head: Parts, exchange: Exchange, route: Route) -> Response {
    exchange
        .run(head, move |request, responder| answer(&host, request, responder, false, route))
        .await
        .map(Body::new)
}

pub struct Api {
    host: Arc<Host>,
    router: Router,
}

impl Api {
    pub fn new(host: Host) -> Self {
        let routes = routes(&host);
        Self::with_routes(host, routes)
    }

    pub fn with_routes(host: Host, routes: Vec<Entry>) -> Self {
        let host = Arc::new(host);
        let mut router = Router::new().fallback(fallback);
        for (paths, methods, route) in routes {
            for path in paths {
                router = router.route(path, handler(methods, route));
            }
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
                answer(&host, request, responder, refused.is_some(), |_, _| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deleted_file_is_sent_to_its_end_unless_the_client_leaves() {
        let path = std::env::temp_dir().join(format!("gufo-send-file-{}", std::process::id()));
        let content: Vec<u8> = (0..=250u8).cycle().take(3 * FILE_CHUNK + 5).collect();
        std::fs::write(&path, &content).unwrap();
        let (whole, cut) = (File::open(&path).unwrap(), File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
        let mut sent = Vec::new();
        send_file(whole, &mut |data| {
            sent.extend_from_slice(data);
            true
        });
        assert!(sent == content);
        let mut pieces = 0;
        send_file(cut, &mut |_| {
            pieces += 1;
            pieces < 2
        });
        assert_eq!(pieces, 2);
    }
}
