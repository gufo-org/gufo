//! Opens the connection: TCP with nodelay, keepalive and happy eyeballs to the
//! target or its proxy, a tunnel through the proxy (CONNECT for https targets
//! through HTTP, SOCKS5 for any), then TLS. An address filter applies to the
//! target's resolved addresses, also for IP literals.

use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use http::header::{HeaderMap, PROXY_AUTHORIZATION, USER_AGENT};
use http::{HeaderValue, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::connect::dns::Name;
use hyper_util::client::legacy::connect::proxy::{SocksV5, Tunnel};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tower_service::Service;

use crate::error::{Error, classify};
use crate::proxy::{Proxy, Socks};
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

/// The addresses `resolve` returned, so that the connector never resolves
/// on its own.
#[derive(Clone)]
struct Resolver(Vec<SocketAddr>);

impl Service<Name> for Resolver {
    type Response = std::vec::IntoIter<SocketAddr>;
    type Error = Error;
    type Future = Boxed<Self::Response>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: Name) -> Self::Future {
        let addresses = self.0.clone().into_iter();
        Box::pin(async move { Ok(addresses) })
    }
}

/// The addresses of `host` (IPv6 in brackets) that `allow` accepts, with
/// `getaddrinfo` on the blocking pool for a name.
async fn resolve(
    host: &str,
    port: u16,
    allow: Option<Allow<'_>>,
) -> Result<Vec<SocketAddr>, Error> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let found: Vec<_> = match bare.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => {
            tokio::net::lookup_host((bare, port)).await.map_err(|_| Error::ResolveFailed)?.collect()
        }
    };
    let Some(allow) = allow else { return Ok(found) };
    let scope = |address: &SocketAddr| match address {
        SocketAddr::V6(v6) => v6.scope_id(),
        SocketAddr::V4(_) => 0,
    };
    let allowed: Vec<_> = found.into_iter().filter(|at| allow(at.ip(), scope(at))).collect();
    if allowed.is_empty() { Err(Error::AddressRefused) } else { Ok(allowed) }
}

/// TCP connections whose failures carry their name, so that a failed tunnel
/// tells a failure to reach the proxy from a refusal by it. SOCKS errors hide
/// their cause, so SOCKS gets a connection `Opened` beforehand.
enum Tcp {
    Connect(HttpConnector<Resolver>),
    Opened(Option<TokioIo<TcpStream>>),
}

impl Service<Uri> for Tcp {
    type Response = TokioIo<TcpStream>;
    type Error = Error;
    type Future = Boxed<TokioIo<TcpStream>>;

    // `HttpConnector` is ready when its resolver is, and `Resolver` always is.
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let opened = match self {
            Self::Connect(http) => Err(http.call(uri)),
            Self::Opened(stream) => Ok(stream.take().ok_or(Error::InternalError)),
        };
        Box::pin(async move {
            match opened {
                Ok(opened) => opened,
                Err(connecting) => connecting.await.map_err(|e| classify(&e, Error::ConnectFailed)),
            }
        })
    }
}

/// Connects to `target` (scheme, host and port), directly or through `proxy`.
/// An http target through a proxy gets a plain connection to the proxy; the
/// caller sends it absolute-form requests. `user_agent` goes into CONNECT.
/// `allow` filters the peer's addresses; the caller passes no proxy then.
pub(crate) async fn connect(
    target: &Uri,
    proxy: Option<&Proxy>,
    user_agent: Option<HeaderValue>,
    allow: Option<Allow<'_>>,
    env: Env<'_>,
) -> Result<Conn, Error> {
    let https = target.scheme_str() == Some("https");
    let config = if https { Some(tls::config(env)?) } else { None };
    // The peer: the proxy or the target.
    let peer = proxy.map_or(target, |proxy| &proxy.uri);
    let (host, port) = (peer.host().unwrap_or_default(), peer.port_u16().unwrap_or(443));
    let mut http = HttpConnector::new_with_resolver(Resolver(resolve(host, port, allow).await?));
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_keepalive(Some(Duration::from_secs(60)));
    let mut tcp = Tcp::Connect(http);
    let stream = match proxy {
        Some(Proxy { uri, socks: Some(Socks { remote_dns, login }), .. }) => {
            let opened = Tcp::Opened(Some(tcp.call(uri.clone()).await?));
            let mut socks = SocksV5::new(uri.clone(), opened).local_dns(!remote_dns);
            if let Some((user, pass)) = login.clone() {
                socks = socks.with_auth(user, pass);
            }
            socks.call(target.clone()).await.map_err(|_| Error::ProxyFailed)?
        }
        Some(proxy) if https => {
            let headers = [(PROXY_AUTHORIZATION, proxy.auth.clone()), (USER_AGENT, user_agent)];
            let headers: HeaderMap =
                headers.into_iter().filter_map(|(k, v)| Some((k, v?))).collect();
            let mut tunnel = Tunnel::new(proxy.uri.clone(), tcp).with_headers(headers);
            tunnel
                .call(target.clone())
                .await
                .map_err(|error| classify(&error, Error::ProxyFailed))?
        }
        Some(proxy) => tcp.call(proxy.uri.clone()).await?,
        None => tcp.call(target.clone()).await?,
    };
    let stream = Socket(stream.into_inner());
    match config {
        Some(config) => {
            let host = target.host().unwrap_or_default();
            Ok(Conn::Tls(Box::new(tls::handshake(config, host, stream).await?)))
        }
        None => Ok(Conn::Plain(stream)),
    }
}
