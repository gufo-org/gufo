#![allow(unsafe_code)]

mod fetch;
mod ffi;
mod proxy;
mod redirect;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::Error;
use crate::{Abort, Allow, Head, Hooks, Method, Request};

// tests/fixtures/tls/ca.pem
const CA: &str = "-----BEGIN CERTIFICATE-----
MIIBlTCCATugAwIBAgIUHfxe20QeaN8/TuGpIfK5n6ufhgswCgYIKoZIzj0EAwIw
FzEVMBMGA1UEAwwMR3VmbyB0ZXN0IENBMCAXDTI2MTEzMDEzMzQ1OFoYDzIxMjUx
MjMxMjM1OTU5WjAXMRUwEwYDVQQDDAxHdWZvIHRlc3QgQ0EwWTATBgcqhkjOPQIB
BggqhkjOPQMBBwNCAAS0WMynFx2Q/kDh9kylVyBWYwp2RWfT/q+w8/xAfZuzILN1
OO5vGBy5df1vML77XsOKSnLArE4yQ9qliM8mDDS4o2MwYTAdBgNVHQ4EFgQUqCtR
wg151GO0k3sxXw8AEPJXtmAwHwYDVR0jBBgwFoAUqCtRwg151GO0k3sxXw8AEPJX
tmAwDwYDVR0TAQH/BAUwAwEB/zAOBgNVHQ8BAf8EBAMCAgQwCgYIKoZIzj0EAwID
SAAwRQIhALFhMfQ8S/U6SUb5y1ui/OicgsM2GpJWvrQ0rYQO9/SzAiBPNKVKec3G
9zfzxFWRDwZXoprdUQv6Q+DrdCRDnGmRoA==
-----END CERTIFICATE-----
";

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
    let map: HashMap<String, String> =
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    move |name| map.get(name).cloned()
}

fn read_head(conn: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut byte = [0];
    while !head.ends_with(b"\r\n\r\n") && conn.read(&mut byte).unwrap_or(0) == 1 {
        head.push(byte[0]);
    }
    String::from_utf8_lossy(&head).into_owned()
}

/// Answers one connection with `response` after reading its head; `None`
/// accepts and never answers. Returns the port.
fn serve(response: Option<Vec<u8>>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        read_head(&mut conn);
        match response {
            Some(response) => drop(conn.write_all(&response)),
            None => std::thread::sleep(Duration::from_secs(3)),
        }
    });
    port
}

/// A loopback origin that records every request head and answers each
/// connection with `respond(head)`.
struct Fixture {
    port: u16,
    heads: Arc<Mutex<Vec<String>>>,
}

impl Fixture {
    fn new(respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let heads = Arc::new(Mutex::new(Vec::new()));
        let (record, respond) = (heads.clone(), Arc::new(respond));
        std::thread::spawn(move || {
            for mut conn in listener.incoming().flatten() {
                let (record, respond) = (record.clone(), respond.clone());
                std::thread::spawn(move || {
                    let head = read_head(&mut conn);
                    record.lock().unwrap().push(head.clone());
                    drop(conn.write_all(&respond(&head)));
                });
            }
        });
        Self { port, heads }
    }

    fn heads(&self) -> Vec<String> {
        self.heads.lock().unwrap().clone()
    }
}

/// A GET with generous limits.
fn get(url: &str) -> Request<'_> {
    Request {
        method: Method::Get,
        url,
        headers: &[],
        body: b"",
        connect_timeout: Duration::from_secs(5),
        total_timeout: Some(Duration::from_secs(5)),
        max_body_bytes: 1 << 20,
        https_only: false,
        direct: false,
        max_redirects: 0,
        low_speed: None,
    }
}

static FILES: AtomicUsize = AtomicUsize::new(0);

/// Runs `request` with the test CA as the only root and `extra` variables.
/// Returns the result, the body and the URL the head callback saw.
fn run(request: &Request, extra: &[(&str, &str)]) -> (Result<u16, Error>, Vec<u8>, String) {
    run_with(request, extra, None)
}

fn run_with(
    request: &Request,
    extra: &[(&str, &str)],
    allow: Option<Allow>,
) -> (Result<u16, Error>, Vec<u8>, String) {
    let (mut body, mut url) = (Vec::new(), String::new());
    let mut sink = |bytes: &[u8]| -> Result<(), Abort> {
        body.extend_from_slice(bytes);
        Ok(())
    };
    let mut head = |head: &Head| -> Result<(), Abort> {
        assert!(url.is_empty(), "one head per call");
        url = head.url.to_owned();
        if head.headers.contains_key("x-abort") { Err(Abort) } else { Ok(()) }
    };
    let id = FILES.fetch_add(1, Ordering::Relaxed);
    let ca = std::env::temp_dir().join(format!("gufo-http-client-{}-{id}.pem", std::process::id()));
    std::fs::write(&ca, CA).unwrap();
    let mut pairs = vec![("NIX_SSL_CERT_FILE", ca.to_str().unwrap())];
    pairs.extend_from_slice(extra);
    let hooks = Hooks { head: Some(&mut head), body: &mut sink, allow, cancelled: None };
    let result = crate::fetch::run(request, hooks, &env(&pairs));
    std::fs::remove_file(ca).unwrap();
    (result, body, url)
}
