//! Opens the connection: TCP with nodelay and happy eyeballs to the target or
//! its proxy, a CONNECT tunnel through the proxy for https targets, then TLS.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use http::header::{HeaderMap, PROXY_AUTHORIZATION};
use http::{HeaderName, HeaderValue, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::connect::dns::{GaiAddrs, GaiResolver, Name};
use hyper_util::client::legacy::connect::proxy::Tunnel;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tower_service::Service;

use crate::Env;
use crate::error::{Error, classify};
use crate::proxy::Proxy;
use crate::tls;

type Boxed<T> = Pin<Box<dyn Future<Output = Result<T, Error>> + Send>>;

/// An open connection to the origin, through any tunnel.
pub(crate) enum Conn {
    Plain(Socket),
    Tls(Box<TlsStream<Socket>>),
}

/// A TCP stream without vectored writes. A single write is `send` with
/// `MSG_NOSIGNAL`, but `writev` raises `SIGPIPE` once the peer has reset the
/// connection, and the host process keeps the default action, which kills it.
pub(crate) struct Socket(TcpStream);

impl AsyncRead for Socket {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for Socket {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

/// The system resolver, with failures named `resolve_failed`.
#[derive(Clone)]
struct Resolver(GaiResolver);

impl Service<Name> for Resolver {
    type Response = GaiAddrs;
    type Error = Error;
    type Future = Boxed<GaiAddrs>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.0.poll_ready(cx).map_err(|_| Error::ResolveFailed)
    }

    fn call(&mut self, name: Name) -> Self::Future {
        let lookup = self.0.call(name);
        Box::pin(async move { lookup.await.map_err(|_| Error::ResolveFailed) })
    }
}

/// TCP connections whose failures carry their name, so that a failed tunnel
/// tells a failure to reach the proxy from a refusal by it.
#[derive(Clone)]
struct Tcp(HttpConnector<Resolver>);

impl Service<Uri> for Tcp {
    type Response = TokioIo<TcpStream>;
    type Error = Error;
    type Future = Boxed<TokioIo<TcpStream>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        self.0
            .poll_ready(cx)
            .map_err(|error| classify(&error, Error::ConnectFailed))
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let connecting = self.0.call(uri);
        Box::pin(async move {
            connecting
                .await
                .map_err(|error| classify(&error, Error::ConnectFailed))
        })
    }
}

/// Connects to `target` (scheme, host and port), directly or through `proxy`.
/// An http target through a proxy gets a plain connection to the proxy; the
/// caller sends it absolute-form requests. `user_agent` goes into CONNECT.
pub(crate) async fn connect(
    target: &Uri,
    proxy: Option<&Proxy>,
    user_agent: Option<HeaderValue>,
    env: Env<'_>,
) -> Result<Conn, Error> {
    let https = target.scheme_str() == Some("https");
    let config = if https { Some(tls::config(env)?) } else { None };
    let mut http = HttpConnector::new_with_resolver(Resolver(GaiResolver::new()));
    http.enforce_http(false);
    http.set_nodelay(true);
    let mut tcp = Tcp(http);
    let stream = match proxy {
        Some(proxy) if https => {
            let mut headers = HeaderMap::new();
            if let Some(auth) = proxy.auth.clone() {
                headers.insert(PROXY_AUTHORIZATION, auth);
            }
            if let Some(agent) = user_agent {
                headers.insert(HeaderName::from_static("user-agent"), agent);
            }
            let mut tunnel = Tunnel::new(proxy.uri.clone(), tcp).with_headers(headers);
            let tunneled = tunnel.call(target.clone()).await;
            tunneled.map_err(|error| classify(&error, Error::ProxyFailed))?
        }
        Some(proxy) => tcp.call(proxy.uri.clone()).await?,
        None => tcp.call(target.clone()).await?,
    };
    let stream = Socket(stream.into_inner());
    match config {
        Some(config) => {
            let host = target.host().ok_or(Error::InvalidRequest)?;
            Ok(Conn::Tls(Box::new(
                tls::handshake(config, host, stream).await?,
            )))
        }
        None => Ok(Conn::Plain(stream)),
    }
}
