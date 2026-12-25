use crate::message::Request;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use std::io::{self, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

/// The authority that signed the certificate of `Server::tls`.
pub const CA: &str = include_str!("../../../fixtures/tls/ca.pem");
/// For localhost and 127.0.0.1.
const CERTIFICATE: &str = include_str!("../../../fixtures/tls/server.pem");
const KEY: &str = include_str!("../../../fixtures/tls/server.key");

/// A server on 127.0.0.1 and, where the host has it, [::1], with a thread for
/// each connection. It runs until the test process ends.
pub struct Server {
    pub port: u16,
    requests: Arc<Mutex<Vec<Request>>>,
}

type Requests = Arc<Mutex<Vec<Request>>>;

impl Server {
    /// An origin that answers one request per connection with the bytes
    /// `respond` returns, which `reply` makes, and closes it.
    pub fn new(respond: impl Fn(&Request) -> Vec<u8> + Send + Sync + 'static) -> Self {
        Self::start(move |stream, requests| answer(stream, requests, &respond))
    }

    /// As `new`, over TLS with a certificate for localhost and 127.0.0.1 that
    /// `CA` signed.
    pub fn tls(respond: impl Fn(&Request) -> Vec<u8> + Send + Sync + 'static) -> Self {
        let certificate = CertificateDer::from_pem_slice(CERTIFICATE.as_bytes()).unwrap();
        let key = PrivateKeyDer::from_pem_slice(KEY.as_bytes()).unwrap();
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![certificate], key)
            .unwrap();
        let config = Arc::new(config);
        Self::start(move |stream, requests| {
            let connection = ServerConnection::new(Arc::clone(&config)).unwrap();
            let mut stream = StreamOwned::new(connection, stream);
            answer(&mut stream, requests, &respond)?;
            stream.conn.send_close_notify();
            stream.flush()
        })
    }

    /// Runs `serve` on each connection as it is, for replies in pieces, late or
    /// not HTTP.
    pub fn raw(serve: impl Fn(TcpStream) -> io::Result<()> + Send + Sync + 'static) -> Self {
        Self::start(move |stream, _| serve(stream))
    }

    /// An HTTP proxy that forwards CONNECT and absolute targets to 127.0.0.1,
    /// whatever host they name.
    pub fn proxy() -> Self {
        Self::start(forward)
    }

    fn start(
        serve: impl Fn(TcpStream, &Requests) -> io::Result<()> + Send + Sync + 'static,
    ) -> Self {
        let (port, listeners) = listen();
        let (requests, serve) = (Requests::default(), Arc::new(serve));
        for listener in listeners {
            let (requests, serve) = (Arc::clone(&requests), Arc::clone(&serve));
            thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (requests, serve) = (Arc::clone(&requests), Arc::clone(&serve));
                    // A client that leaves early is no failure of the server.
                    thread::spawn(move || drop(serve(stream, &requests)));
                }
            });
        }
        Self { port, requests }
    }

    /// `http://127.0.0.1:<port>`.
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The requests since the last call, in the order their heads arrived.
    pub fn take_requests(&self) -> Vec<Request> {
        std::mem::take(&mut self.requests.lock().unwrap())
    }
}

/// `localhost` names both loopback addresses, and clients try [::1] first: a
/// port held on 127.0.0.1 alone could lead them to another process.
fn listen() -> (u16, Vec<TcpListener>) {
    for _ in 0..100 {
        let v4 = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = v4.local_addr().unwrap().port();
        match TcpListener::bind((Ipv6Addr::LOCALHOST, port)) {
            Ok(v6) => return (port, vec![v4, v6]),
            Err(error) if error.kind() == ErrorKind::AddrInUse => {}
            Err(_) => return (port, vec![v4]),
        }
    }
    panic!("no port is free on both 127.0.0.1 and [::1]");
}

fn answer(
    stream: impl Read + Write,
    requests: &Requests,
    respond: &impl Fn(&Request) -> Vec<u8>,
) -> io::Result<()> {
    let mut stream = BufReader::new(stream);
    let Some(request) = Request::read(&mut stream)? else { return Ok(()) };
    requests.lock().unwrap().push(request.clone());
    let reply = respond(&request);
    stream.get_mut().write_all(&reply)?;
    stream.get_mut().flush()
}

fn forward(client: TcpStream, requests: &Requests) -> io::Result<()> {
    let mut reader = BufReader::new(client.try_clone()?);
    let Some(request) = Request::read(&mut reader)? else { return Ok(()) };
    requests.lock().unwrap().push(request.clone());
    let port = |authority: &str| {
        let port = authority.rsplit_once(':').map_or("80", |(_, port)| port);
        port.parse::<u16>().unwrap()
    };
    let mut client = client;
    let upstream;
    if request.method == "CONNECT" {
        upstream = TcpStream::connect((Ipv4Addr::LOCALHOST, port(&request.target)))?;
        client.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")?;
    } else {
        let target = request.target.split_once("://").unwrap().1;
        let (authority, path) = target.split_once('/').unwrap_or((target, ""));
        upstream = TcpStream::connect((Ipv4Addr::LOCALHOST, port(authority)))?;
        let mut head = format!("{} /{path} {}\r\n", request.method, request.version);
        for (name, value) in &request.headers {
            head += &format!("{name}: {value}\r\n");
        }
        (&upstream).write_all(&[head.as_bytes(), b"\r\n", &request.body].concat())?;
    }
    let (mut back, mut to_client) = (upstream.try_clone()?, client.try_clone()?);
    let back = thread::spawn(move || {
        let _ = io::copy(&mut back, &mut to_client);
        let _ = to_client.shutdown(Shutdown::Write);
    });
    let _ = io::copy(&mut reader, &mut &upstream);
    let _ = upstream.shutdown(Shutdown::Write);
    let _ = back.join();
    Ok(())
}
