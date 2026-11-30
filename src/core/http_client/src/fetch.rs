//! One request over a new HTTP/1.1 connection, under the call's deadlines.
//! Each call runs on its own current-thread runtime, shut down without
//! waiting, so a stuck lookup in the blocking pool cannot outlive the call.

use std::time::Instant;

use bytes::Bytes;
use http::header::{AUTHORIZATION, CONTENT_LENGTH, HOST, PROXY_AUTHORIZATION, USER_AGENT};
use http::{HeaderName, HeaderValue, Uri};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::rt::{Read, Write};
use hyper_util::rt::TokioIo;
use tokio::time::{Instant as Deadline, timeout_at};

use crate::connect::{Conn, connect};
use crate::error::{Error, classify};
use crate::{Abort, Env, Method, Request, Sink, proxy};

pub(crate) fn run(request: &Request, sink: Sink, env: Env) -> Result<u16, Error> {
    let start = Instant::now();
    let total = start
        .checked_add(request.total_timeout)
        .ok_or(Error::InvalidRequest)?;
    let connect_by = start
        .checked_add(request.connect_timeout)
        .ok_or(Error::InvalidRequest)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(|_| Error::InternalError)?;
    let result = runtime.block_on(async {
        let (total, connect_by) = (Deadline::from_std(total), Deadline::from_std(connect_by));
        let exchange = exchange(request, sink, env, connect_by.min(total));
        timeout_at(total, exchange)
            .await
            .unwrap_or(Err(Error::RequestTimeout))
    });
    runtime.shutdown_background();
    result
}

async fn exchange(
    request: &Request<'_>,
    sink: Sink<'_>,
    env: Env<'_>,
    connect_by: Deadline,
) -> Result<u16, Error> {
    let url: Uri = request.url.parse().map_err(|_| Error::InvalidRequest)?;
    let (scheme, default_port) = match url.scheme_str() {
        Some("http") => ("http", 80),
        Some("https") => ("https", 443),
        _ => return Err(Error::InvalidRequest),
    };
    let host = url
        .host()
        .filter(|host| !host.is_empty())
        .ok_or(Error::InvalidRequest)?;
    let port = url.port_u16().unwrap_or(default_port);
    // curl's Host: the port only when it is not the scheme's default.
    let authority = if port == default_port {
        host.to_owned()
    } else {
        format!("{host}:{port}")
    };
    let target: Uri = format!("{scheme}://{host}:{port}/")
        .parse()
        .map_err(|_| Error::InvalidRequest)?;
    let path = url.path_and_query().map_or("/", |path| path.as_str());
    let proxy = proxy::select(scheme, host, env)?;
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
        builder = builder.header(name, value);
    }
    if let Some(auth) = forward.and_then(|proxy| proxy.auth.clone()) {
        builder = builder.header(PROXY_AUTHORIZATION, auth);
    }
    let body = match request.method {
        Method::Get => Bytes::new(),
        Method::Post => {
            builder = builder.header(CONTENT_LENGTH, request.body.len());
            let mut copy = Vec::new();
            copy.try_reserve_exact(request.body.len())
                .map_err(|_| Error::InternalError)?;
            copy.extend_from_slice(request.body);
            Bytes::from(copy)
        }
    };
    let message = builder
        .body(Full::new(body))
        .map_err(|_| Error::InvalidRequest)?;
    let user_agent = message.headers().get(USER_AGENT).cloned();

    let connecting = connect(&target, proxy.as_ref(), user_agent, env);
    let conn = timeout_at(connect_by, connecting)
        .await
        .map_err(|_| Error::RequestTimeout)??;
    match conn {
        Conn::Plain(stream) => {
            send(TokioIo::new(stream), message, sink, request.max_body_bytes).await
        }
        Conn::Tls(stream) => {
            send(TokioIo::new(stream), message, sink, request.max_body_bytes).await
        }
    }
}

async fn send<T>(
    io: T,
    message: http::Request<Full<Bytes>>,
    sink: Sink<'_>,
    max: u64,
) -> Result<u16, Error>
where
    T: Read + Write + Unpin + Send + 'static,
{
    let failed = |error: hyper::Error| classify(&error, Error::TransferFailed);
    let (mut sender, conn) = http1::Builder::new()
        .title_case_headers(true)
        .handshake(io)
        .await
        .map_err(failed)?;
    // Its failures also fail the response or its body.
    tokio::spawn(conn);
    let response = sender.send_request(message).await.map_err(failed)?;
    let status = response.status().as_u16();
    let length = response
        .headers()
        .get(CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok()?.parse::<u64>().ok());
    if length.is_some_and(|length| length > max) {
        return Err(Error::ResponseTooLarge);
    }
    let mut body = response.into_body();
    let mut received = 0u64;
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.map_err(failed)?.into_data() {
            received = received.saturating_add(data.len() as u64);
            if received > max {
                return Err(Error::ResponseTooLarge);
            }
            sink(&data).map_err(|Abort| Error::Aborted)?;
        }
    }
    Ok(status)
}
