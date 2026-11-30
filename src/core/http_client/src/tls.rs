//! TLS for https targets: rustls with ring, the safe default versions, no
//! client certificate and HTTP/1.1 ALPN.

use std::path::Path;
use std::sync::Arc;

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, RootCertStore, crypto::ring};
use tokio::net::TcpStream;
use tokio_rustls::{TlsConnector, client::TlsStream};

use crate::Env;
use crate::error::{Error, classify};

/// The trust roots nixpkgs curl uses: a non-empty `NIX_SSL_CERT_FILE` alone;
/// otherwise `SSL_CERT_FILE` or `SSL_CERT_DIR`, then the system's. A set but
/// unreadable file, or no usable root, fails.
fn roots(env: Env) -> Result<RootCertStore, Error> {
    let nix = env("NIX_SSL_CERT_FILE").filter(|path| !path.is_empty());
    let file_set = nix.is_some() || env("SSL_CERT_FILE").is_some_and(|path| !path.is_empty());
    let found = match nix {
        Some(file) => rustls_native_certs::load_certs_from_paths(Some(Path::new(&file)), None),
        None => rustls_native_certs::load_native_certs(),
    };
    let mut store = RootCertStore::empty();
    let (added, _) = store.add_parsable_certificates(found.certs);
    if added == 0 || (file_set && !found.errors.is_empty()) {
        return Err(Error::TlsRootsUnavailable);
    }
    Ok(store)
}

/// The client configuration, with roots loaded for this call.
pub(crate) fn config(env: Env) -> Result<Arc<ClientConfig>, Error> {
    let mut config = ClientConfig::builder_with_provider(Arc::new(ring::default_provider()))
        .with_safe_default_protocol_versions()
        .map_err(|_| Error::InternalError)?
        .with_root_certificates(roots(env)?)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// Runs the handshake for `host`, the URL's host (IPv6 in brackets).
pub(crate) async fn handshake(
    config: Arc<ClientConfig>,
    host: &str,
    tcp: TcpStream,
) -> Result<TlsStream<TcpStream>, Error> {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let name = ServerName::try_from(host.to_owned()).map_err(|_| Error::InvalidRequest)?;
    TlsConnector::from(config)
        .connect(name, tcp)
        .await
        .map_err(|error| classify(&error, Error::TlsFailed))
}
