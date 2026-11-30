//! A request and its redirects, one new HTTP/1.1 connection per hop, under the
//! call's deadlines. Each call runs on its own current-thread runtime, shut
//! down without waiting, so a stuck lookup in the blocking pool cannot outlive
//! the call. A watchdog checks about once a second, in every phase, for
//! cancellation and for a transfer below the low-speed limit.

use std::cell::Cell;
use std::future::Future;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{ACCEPT, AUTHORIZATION, CONTENT_LENGTH, HOST, PROXY_AUTHORIZATION, USER_AGENT};
use http::{HeaderName, HeaderValue, Uri};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::client::conn::http1;
use hyper::rt::{Read, Write};
use hyper_util::rt::TokioIo;
use tokio::time::{Instant as Deadline, timeout_at};

use crate::connect::{Conn, connect};
use crate::error::{Error, classify};
use crate::{Abort, Allow, Env, Head, Hooks, Method, Request, Sink, proxy, redirect};

/// How often the watchdog checks cancellation; curl's progress tick.
const TICK: Duration = Duration::from_secs(1);

pub(crate) fn run(request: &Request, hooks: Hooks, env: Env) -> Result<u16, Error> {
    let start = Instant::now();
    let total = request.total_timeout.map(|total| start.checked_add(total));
    let total = total.map(|total| total.ok_or(Error::InvalidRequest)).transpose()?;
    start.checked_add(request.connect_timeout).ok_or(Error::InvalidRequest)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(|_| Error::InternalError)?;
    let (cancelled, received) = (hooks.cancelled, Cell::new(0));
    let result = runtime.block_on(async {
        let total = total.map(Deadline::from_std);
        let work = follow(request, hooks, env, total, &received);
        watch(work, total, request.low_speed, cancelled, &received).await
    });
    runtime.shutdown_background();
    result
}

/// Runs `work` to its end, the total deadline, cancellation or too few bytes
/// `received` in a low-speed window.
async fn watch(
    work: impl Future<Output = Result<u16, Error>>,
    total: Option<Deadline>,
    low_speed: Option<(u64, Duration)>,
    cancelled: Option<&dyn Fn() -> bool>,
    received: &Cell<u64>,
) -> Result<u16, Error> {
    let mut work = std::pin::pin!(work);
    let mut window = (Deadline::now(), 0);
    loop {
        let tick = cancelled.map(|_| Deadline::now() + TICK);
        let window_end = low_speed.map(|(_, span)| window.0 + span);
        let Some(wake) = [total, tick, window_end].into_iter().flatten().min() else {
            return work.await;
        };
        if let Ok(result) = timeout_at(wake, work.as_mut()).await {
            return result;
        }
        let now = Deadline::now();
        if total.is_some_and(|total| now >= total) {
            return Err(Error::RequestTimeout);
        }
        if cancelled.is_some_and(|cancelled| cancelled()) {
            return Err(Error::Aborted);
        }
        if let Some(bytes) = low_speed.filter(|_| window_end.is_some_and(|end| now >= end)) {
            if received.get() - window.1 < bytes.0 {
                return Err(Error::TransferTooSlow);
            }
            window = (now, received.get());
        }
    }
}

/// (scheme, lower-case host, port): curl sends credentials only while a hop
/// keeps the first request's.
type Origin = (String, String, u16);

/// Sends each hop; checks the final response's length, then passes its head
/// and at most `max_body_bytes` of its body to `hooks`.
async fn follow(
    request: &Request<'_>,
    hooks: Hooks<'_>,
    env: Env<'_>,
    total: Option<Deadline>,
    received: &Cell<u64>,
) -> Result<u16, Error> {
    let allow = hooks.allow;
    if request.max_redirects > 0 && request.method != Method::Get
        || allow.is_some() && !request.direct
    {
        return Err(Error::InvalidRequest);
    }
    let mut url = redirect::normalize(request.url)?;
    if request.https_only && !url.starts_with("https:") {
        return Err(Error::InvalidRequest);
    }
    let mut first: Option<Origin> = None;
    let mut hops = 0;
    loop {
        // `run` checked that the connect timeout fits.
        let connect_by = Deadline::now() + request.connect_timeout;
        let connect_by = total.map_or(connect_by, |total| total.min(connect_by));
        let (response, origin) = hop(request, &url, first.as_ref(), allow, env, connect_by).await?;
        first.get_or_insert(origin);
        let status = response.status().as_u16();
        if (300..400).contains(&status) && request.max_redirects > 0 {
            if let Some(location) = redirect::location(response.headers())? {
                if hops == request.max_redirects {
                    return Err(Error::TooManyRedirects);
                }
                url = redirect::resolve(&url, location, request.https_only)?;
                hops += 1;
                // Each hop has its own connection; the body is read and dropped.
                stream(response.into_body(), &mut |_| Ok(()), u64::MAX, received).await?;
                continue;
            }
        }
        let (headers, max) = (response.headers(), request.max_body_bytes);
        let length =
            headers.get(CONTENT_LENGTH).and_then(|value| value.to_str().ok()?.parse().ok());
        if length.is_some_and(|length: u64| length > max) {
            return Err(Error::ResponseTooLarge);
        }
        if let Some(head) = hooks.head {
            head(&Head { status, url: &url, headers }).map_err(|Abort| Error::Aborted)?;
        }
        return stream(response.into_body(), hooks.body, max, received).await.map(|()| status);
    }
}

/// Sends `request` to `url` over a new connection and returns the response
/// head and the hop's origin. `Authorization` goes only to `first`.
async fn hop(
    request: &Request<'_>,
    url: &str,
    first: Option<&Origin>,
    allow: Option<Allow<'_>>,
    env: Env<'_>,
    connect_by: Deadline,
) -> Result<(hyper::Response<Incoming>, Origin), Error> {
    let url: Uri = url.parse().map_err(|_| Error::InvalidRequest)?;
    // `redirect` made the scheme `http` or `https`.
    let https = url.scheme_str() == Some("https");
    let (scheme, default_port) = if https { ("https", 443) } else { ("http", 80) };
    let host = url.host().filter(|host| !host.is_empty()).ok_or(Error::InvalidRequest)?;
    let port = url.port_u16().unwrap_or(default_port);
    let origin = (scheme.to_owned(), host.to_ascii_lowercase(), port);
    let credentials = first.is_none_or(|first| *first == origin);
    // curl's Host: the port only when it is not the scheme's default.
    let authority = if port == default_port { host.to_owned() } else { format!("{host}:{port}") };
    let target: Uri =
        format!("{scheme}://{host}:{port}/").parse().map_err(|_| Error::InvalidRequest)?;
    let path = url.path_and_query().map_or("/", |path| path.as_str());
    let proxy = if request.direct { None } else { proxy::select(scheme, host, env)? };
    let forward = proxy.as_ref().filter(|_| scheme == "http");

    let post = request.method == Method::Post;
    let mut builder = http::Request::builder()
        .method(if post { http::Method::POST } else { http::Method::GET })
        .uri(if forward.is_some() { format!("http://{authority}{path}") } else { path.into() })
        .header(HOST, &authority);
    for &(name, value) in request.headers {
        let name = HeaderName::from_bytes(name).map_err(|_| Error::InvalidRequest)?;
        let mut value = HeaderValue::from_bytes(value).map_err(|_| Error::InvalidRequest)?;
        value.set_sensitive(name == AUTHORIZATION);
        if credentials || name != AUTHORIZATION {
            builder = builder.header(name, value);
        }
    }
    // curl's default.
    if !request.headers.iter().any(|(name, _)| name.eq_ignore_ascii_case(b"accept")) {
        builder = builder.header(ACCEPT, "*/*");
    }
    if let Some(auth) = forward.and_then(|proxy| proxy.auth.clone()) {
        builder = builder.header(PROXY_AUTHORIZATION, auth);
    }
    let mut body = Vec::new();
    if post {
        builder = builder.header(CONTENT_LENGTH, request.body.len());
        body.try_reserve_exact(request.body.len()).map_err(|_| Error::InternalError)?;
        body.extend_from_slice(request.body);
    }
    let message = builder.body(Full::new(Bytes::from(body))).map_err(|_| Error::InvalidRequest)?;
    let user_agent = message.headers().get(USER_AGENT).cloned();

    let connecting = connect(&target, proxy.as_ref(), user_agent, allow, env);
    let conn = timeout_at(connect_by, connecting).await.map_err(|_| Error::RequestTimeout)??;
    let response = match conn {
        Conn::Plain(stream) => send(TokioIo::new(stream), message).await,
        Conn::Tls(stream) => send(TokioIo::new(stream), message).await,
    };
    Ok((response?, origin))
}

async fn send<T>(
    io: T,
    message: http::Request<Full<Bytes>>,
) -> Result<hyper::Response<Incoming>, Error>
where
    T: Read + Write + Unpin + Send + 'static,
{
    let failed = |error: hyper::Error| classify(&error, Error::TransferFailed);
    let (mut sender, conn) =
        http1::Builder::new().title_case_headers(true).handshake(io).await.map_err(failed)?;
    // Its failures also fail the response or its body.
    tokio::spawn(conn);
    sender.send_request(message).await.map_err(failed)
}

/// Passes `body` to `sink`, at most `max` bytes, counting them in `received`.
async fn stream(
    mut body: Incoming,
    sink: Sink<'_>,
    max: u64,
    received: &Cell<u64>,
) -> Result<(), Error> {
    let start = received.get();
    while let Some(frame) = body.frame().await {
        if let Ok(data) =
            frame.map_err(|error| classify(&error, Error::TransferFailed))?.into_data()
        {
            received.set(received.get() + data.len() as u64);
            if received.get() - start > max {
                return Err(Error::ResponseTooLarge);
            }
            sink(&data).map_err(|Abort| Error::Aborted)?;
        }
    }
    Ok(())
}
