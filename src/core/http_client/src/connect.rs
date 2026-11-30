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
use hyper_util::client::legacy::connect::dns::{GaiResolver, Name};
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

/// The system resolver, or the addresses already resolved and filtered;
/// failures are named `resolve_failed`.
#[derive(Clone)]
enum Resolver {
    System(GaiResolver),
    Fixed(Vec<SocketAddr>),
}

impl Service<Name> for Resolver {
    type Response = std::vec::IntoIter<SocketAddr>;
    type Error = Error;
    type Future = Boxed<Self::Response>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Error>> {
        match self {
            Self::System(gai) => gai.poll_ready(cx).map_err(|_| Error::ResolveFailed),
            Self::Fixed(_) => Poll::Ready(Ok(())),
        }
    }

    fn call(&mut self, name: Name) -> Self::Future {
        match self {
            Self::System(gai) => {
                let lookup = gai.call(name);
                Box::pin(async move {
                    let found = lookup.await.map_err(|_| Error::ResolveFailed)?;
                    Ok(found.collect::<Vec<_>>().into_iter())
                })
            }
            Self::Fixed(addresses) => {
                let addresses = addresses.clone().into_iter();
                Box::pin(async move { Ok(addresses) })
            }
        }
    }
}

/// The addresses of `host` (IPv6 in brackets) that `allow` accepts.
async fn resolve(host: &str, port: u16, allow: Allow<'_>) -> Result<Vec<SocketAddr>, Error> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let found: Vec<SocketAddr> = match bare.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => {
            tokio::net::lookup_host((bare, port)).await.map_err(|_| Error::ResolveFailed)?.collect()
        }
    };
    let scope = |address: &SocketAddr| match address {
        SocketAddr::V6(v6) => v6.scope_id(),
        SocketAddr::V4(_) => 0,
    };
    let allowed: Vec<SocketAddr> =
        found.into_iter().filter(|address| allow(address.ip(), scope(address))).collect();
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
    let resolver = match allow {
        Some(allow) => {
            let host = target.host().ok_or(Error::InvalidRequest)?;
            Resolver::Fixed(resolve(host, target.port_u16().unwrap_or(443), allow).await?)
        }
        None => Resolver::System(GaiResolver::new()),
    };
    let mut http = HttpConnector::new_with_resolver(resolver);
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
        Some(config) => {
            let host = target.host().ok_or(Error::InvalidRequest)?;
            Ok(Conn::Tls(Box::new(tls::handshake(config, host, stream).await?)))
        }
        None => Ok(Conn::Plain(stream)),
    }
}
