//! A request and its redirects, one new HTTP/1.1 connection per hop, under the
//! call's deadlines. Each call runs on its own current-thread runtime, shut
//! down without waiting, so a stuck lookup in the blocking pool cannot outlive
//! the call.

use std::time::Instant;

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
use crate::{Abort, Allow, Env, Head, Hooks, Method, Request, proxy, redirect};

pub(crate) fn run(request: &Request, hooks: Hooks, env: Env) -> Result<u16, Error> {
    let start = Instant::now();
    let total = start.checked_add(request.total_timeout).ok_or(Error::InvalidRequest)?;
    start.checked_add(request.connect_timeout).ok_or(Error::InvalidRequest)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(|_| Error::InternalError)?;
    let result = runtime.block_on(async {
        let total = Deadline::from_std(total);
        let work = follow(request, hooks, env, total);
        timeout_at(total, work).await.unwrap_or(Err(Error::RequestTimeout))
    });
    runtime.shutdown_background();
    result
}

/// (scheme, lower-case host, port): curl sends credentials only while a hop
/// keeps the first request's.
type Origin = (String, String, u16);

/// Sends each hop; streams the final response to `hooks`.
async fn follow(
    request: &Request<'_>,
    hooks: Hooks<'_>,
    env: Env<'_>,
    total: Deadline,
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
        let connect_by = Deadline::now().checked_add(request.connect_timeout).unwrap_or(total);
        let (response, origin) =
            hop(request, &url, first.as_ref(), allow, env, connect_by.min(total)).await?;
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
                let mut body = response.into_body();
                while let Some(frame) = body.frame().await {
                    frame.map_err(|error| classify(&error, Error::TransferFailed))?;
                }
                continue;
            }
        }
        return receive(response, &url, hooks, request.max_body_bytes).await.map(|()| status);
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
    let (scheme, default_port) = match url.scheme_str() {
        Some("http") => ("http", 80),
        Some("https") => ("https", 443),
        _ => return Err(Error::InvalidRequest),
    };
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

    let mut builder = http::Request::builder().method(match request.method {
        Method::Get => http::Method::GET,
        Method::Post => http::Method::POST,
    });
    builder = match forward {
        Some(_) => builder.uri(format!("http://{authority}{path}")),
        None => builder.uri(path),
    };
    builder = builder.header(HOST, &authority);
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
    let body = match request.method {
        Method::Get => Bytes::new(),
        Method::Post => {
            builder = builder.header(CONTENT_LENGTH, request.body.len());
            let mut copy = Vec::new();
            copy.try_reserve_exact(request.body.len()).map_err(|_| Error::InternalError)?;
            copy.extend_from_slice(request.body);
            Bytes::from(copy)
        }
    };
    let message = builder.body(Full::new(body)).map_err(|_| Error::InvalidRequest)?;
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

/// Checks the length, then streams the head and at most `max` body bytes.
async fn receive(
    response: hyper::Response<Incoming>,
    url: &str,
    hooks: Hooks<'_>,
    max: u64,
) -> Result<(), Error> {
    let failed = |error: hyper::Error| classify(&error, Error::TransferFailed);
    let (status, headers) = (response.status().as_u16(), response.headers());
    let length =
        headers.get(CONTENT_LENGTH).and_then(|value| value.to_str().ok()?.parse::<u64>().ok());
    if length.is_some_and(|length| length > max) {
        return Err(Error::ResponseTooLarge);
    }
    if let Some(head) = hooks.head {
        head(&Head { status, url, headers }).map_err(|Abort| Error::Aborted)?;
    }
    let mut body = response.into_body();
    let mut received = 0u64;
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.map_err(failed)?.into_data() {
            received = received.saturating_add(data.len() as u64);
            if received > max {
                return Err(Error::ResponseTooLarge);
            }
            (hooks.body)(&data).map_err(|Abort| Error::Aborted)?;
        }
    }
    Ok(())
}
