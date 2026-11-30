//! Opens the connection: TCP with nodelay, keepalive and happy eyeballs to the
//! target or its proxy, a CONNECT tunnel through the proxy for https targets,
//! then TLS. With an address filter, the target is resolved and filtered here
//! and the connector gets only the allowed addresses, also for IP literals.

use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use http::header::{HeaderMap, PROXY_AUTHORIZATION};
use http::{HeaderName, HeaderValue, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::connect::dns::Name;
use hyper_util::client::legacy::connect::proxy::Tunnel;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tower_service::Service;

use crate::error::{Error, classify};
use crate::proxy::Proxy;
use crate::tls;
use crate::{Allow, Env};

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

/// The system resolver, or the addresses `resolve` already filtered, so
/// that the connector never resolves on its own.
#[derive(Clone)]
struct Resolver(Option<Vec<SocketAddr>>);

impl Service<Name> for Resolver {
    type Response = std::vec::IntoIter<SocketAddr>;
    type Error = Error;
    type Future = Boxed<Self::Response>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, name: Name) -> Self::Future {
        let (fixed, name) = (self.0.clone(), name.as_str().to_owned());
        Box::pin(async move {
            let addresses = match fixed {
                Some(fixed) => fixed,
                None => lookup(&name, 0).await?,
            };
            Ok(addresses.into_iter())
        })
    }
}

/// `getaddrinfo` on the blocking pool; failures are named `resolve_failed`.
async fn lookup(host: &str, port: u16) -> Result<Vec<SocketAddr>, Error> {
    let found = tokio::net::lookup_host((host, port)).await.map_err(|_| Error::ResolveFailed)?;
    Ok(found.collect())
}

/// The addresses of `host` (IPv6 in brackets) that `allow` accepts.
async fn resolve(host: &str, port: u16, allow: Allow<'_>) -> Result<Vec<SocketAddr>, Error> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let found = match bare.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => lookup(bare, port).await?,
    };
    let scope = |address: &SocketAddr| match address {
        SocketAddr::V6(v6) => v6.scope_id(),
        SocketAddr::V4(_) => 0,
    };
    let allowed: Vec<_> = found.into_iter().filter(|at| allow(at.ip(), scope(at))).collect();
    if allowed.is_empty() { Err(Error::AddressRefused) } else { Ok(allowed) }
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
        self.0.poll_ready(cx).map_err(|error| classify(&error, Error::ConnectFailed))
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let connecting = self.0.call(uri);
        Box::pin(
            async move { connecting.await.map_err(|error| classify(&error, Error::ConnectFailed)) },
        )
    }
}

/// Connects to `target` (scheme, host and port), directly or through `proxy`.
/// An http target through a proxy gets a plain connection to the proxy; the
/// caller sends it absolute-form requests. `user_agent` goes into CONNECT.
/// `allow` filters the target's addresses; the caller passes no proxy then.
pub(crate) async fn connect(
    target: &Uri,
    proxy: Option<&Proxy>,
    user_agent: Option<HeaderValue>,
    allow: Option<Allow<'_>>,
    env: Env<'_>,
) -> Result<Conn, Error> {
    let https = target.scheme_str() == Some("https");
    let config = if https { Some(tls::config(env)?) } else { None };
    let (host, port) = (target.host().unwrap_or_default(), target.port_u16().unwrap_or(443));
    let fixed = match allow {
        Some(allow) => Some(resolve(host, port, allow).await?),
        None => None,
    };
    let mut http = HttpConnector::new_with_resolver(Resolver(fixed));
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_keepalive(Some(Duration::from_secs(60)));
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
        Some(config) => Ok(Conn::Tls(Box::new(tls::handshake(config, host, stream).await?))),
        None => Ok(Conn::Plain(stream)),
    }
}
