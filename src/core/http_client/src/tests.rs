#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gufo_ffi::Text;

use crate::error::Error;
use crate::ffi::{FetchRequest, gufo_http_fetch};
use crate::proxy::{no_proxy, select};
use crate::{Abort, Method, Request, fetch, tls};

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

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |name| map.get(name).cloned()
}

/// The proxy URI and auth `select` picks, or the error name.
fn proxy_for(scheme: &str, host: &str, pairs: &[(&str, &str)]) -> String {
    match select(scheme, host, &env(pairs)) {
        Ok(Some(proxy)) => {
            let auth = proxy
                .auth
                .map(|auth| format!(" {}", auth.to_str().unwrap()));
            format!("{}{}", proxy.uri, auth.unwrap_or_default())
        }
        Ok(None) => "direct".into(),
        Err(error) => error.to_string(),
    }
}

#[test]
fn proxy_lookup_follows_curl() {
    let p = "http://p:1/";
    assert_eq!(proxy_for("http", "h", &[("http_proxy", "p:1")]), p);
    assert_eq!(proxy_for("http", "h", &[("HTTP_PROXY", "p:1")]), "direct");
    assert_eq!(proxy_for("https", "h", &[("HTTPS_PROXY", "p:1")]), p);
    assert_eq!(
        proxy_for(
            "https",
            "h",
            &[("https_proxy", "p:1"), ("HTTPS_PROXY", "q:2")]
        ),
        p
    );
    assert_eq!(
        proxy_for("http", "h", &[("all_proxy", "p:1"), ("ALL_PROXY", "q:2")]),
        p
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", ""), ("ALL_PROXY", "p:1")]),
        p
    );
    assert_eq!(
        proxy_for(
            "http",
            "h",
            &[("http_proxy", "p:1"), ("no_proxy", "h"), ("NO_PROXY", "x")]
        ),
        "direct"
    );
    assert_eq!(
        proxy_for(
            "http",
            "h",
            &[("http_proxy", "p:1"), ("no_proxy", ""), ("NO_PROXY", "h")]
        ),
        "direct"
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "HTTP://p")]),
        "http://p:1080/"
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "u:p@p:1")]),
        "http://p:1/ Basic dTpw"
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "u@p:1")]),
        "http://p:1/ Basic dTo="
    );
    assert_eq!(
        proxy_for("http", "h", &[("http_proxy", "u%40x:a%3Ab@p:1")]),
        "http://p:1/ Basic dUB4OmE6Yg=="
    );
    for refused in [
        "socks4://p:1",
        "socks4a://p",
        "socks5://p",
        "socks5h://p",
        "https://p",
        "ftp://p",
        "http://",
    ] {
        assert_eq!(
            proxy_for("http", "h", &[("http_proxy", refused)]),
            "proxy_unsupported",
            "{refused}"
        );
    }
}

#[test]
fn no_proxy_matches_curl() {
    let cases = [
        ("h.example.com", "*", true),
        ("h.example.com", "*, x", false),
        ("h.example.com", "example.com", true),
        ("h.example.com", ".example.com", true),
        ("h.example.com", "EXAMPLE.COM.", true),
        ("example.com", ".example.com", true),
        ("h.example.com", "ample.com", false),
        ("example.com.", "example.com", true),
        ("h.example.com", "x, ,,  example.com", true),
        ("h.example.com", "x example.com", false),
        ("h.example.com", "", false),
        ("", "*", false),
        ("127.0.0.1", "127.0.0.1", true),
        ("127.0.0.1", "127.0.0.0/8", true),
        ("127.0.0.1", "127.0.0.0/0", false),
        ("127.0.0.1", "127.0.0.0/33", false),
        ("127.0.0.1", "127.0.0.1/", false),
        ("127.0.0.1", "127.0.0.1/x", false),
        ("127.0.0.1", "127.0.0.0/8x", false),
        ("127.0.0.1", "127.0.0.0/+8", false),
        ("127.0.0.1", "10.0.0.0/8, 127.0.0.1/32", true),
        ("127.0.0.1", "0.0.1", false),
        ("[::1]", "::1", true),
        ("[::1]", "::/64", true),
        ("[::1]", "[::1]", false),
        ("[fe80::1]", "fe80::/10", true),
        ("[2001:db8::1]", "2001:db9::/32", false),
        ("[::1", "::1", false),
    ];
    for (host, list, expected) in cases {
        assert_eq!(no_proxy(host, list), expected, "{host} in {list:?}");
    }
}

#[test]
fn roots_come_from_nix_ssl_cert_file_alone() {
    let dir = std::env::temp_dir().join(format!("gufo-http-client-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ca = dir.join("ca.pem");
    std::fs::write(&ca, CA).unwrap();
    let ca = ca.to_str().unwrap();
    assert!(
        tls::config(&env(&[
            ("NIX_SSL_CERT_FILE", ca),
            ("SSL_CERT_FILE", "/nonexistent")
        ]))
        .is_ok()
    );
    for file in ["/nonexistent", "/dev/null"] {
        let result = tls::config(&env(&[("NIX_SSL_CERT_FILE", file), ("SSL_CERT_FILE", ca)]));
        assert_eq!(result.err(), Some(Error::TlsRootsUnavailable), "{file}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Answers one connection with `response` after reading its head; `None`
/// accepts and never answers. Returns the port.
fn serve(response: Option<Vec<u8>>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut head = Vec::new();
        let mut byte = [0];
        while !head.ends_with(b"\r\n\r\n") && conn.read(&mut byte).unwrap_or(0) == 1 {
            head.push(byte[0]);
        }
        match response {
            Some(response) => drop(conn.write_all(&response)),
            None => std::thread::sleep(Duration::from_secs(3)),
        }
    });
    port
}

static FILES: AtomicUsize = AtomicUsize::new(0);

fn request(url: &str, connect: u64, total: u64, max: u64) -> (Result<u16, Error>, Vec<u8>) {
    let request = Request {
        method: Method::Get,
        url,
        headers: &[],
        body: b"",
        connect_timeout: Duration::from_millis(connect),
        total_timeout: Duration::from_millis(total),
        max_body_bytes: max,
    };
    let mut body = Vec::new();
    let mut sink = |bytes: &[u8]| -> Result<(), Abort> {
        body.extend_from_slice(bytes);
        Ok(())
    };
    let id = FILES.fetch_add(1, Ordering::Relaxed);
    let ca = std::env::temp_dir().join(format!("gufo-http-client-{}-{id}.pem", std::process::id()));
    std::fs::write(&ca, CA).unwrap();
    let result = fetch::run(
        &request,
        &mut sink,
        &env(&[("NIX_SSL_CERT_FILE", ca.to_str().unwrap())]),
    );
    std::fs::remove_file(ca).unwrap();
    (result, body)
}

#[test]
fn body_cap_is_inclusive() {
    let length = |n: usize| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {n}\r\n\r\n{}",
            "x".repeat(n)
        )
    };
    let chunked = |n: usize| {
        format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{n:x}\r\n{}\r\n0\r\n\r\n",
            "x".repeat(n)
        )
    };
    for (response, n, expected) in [
        (length(8), 8, Ok(200)),
        (length(9), 9, Err(Error::ResponseTooLarge)),
        (chunked(8), 8, Ok(200)),
        (chunked(9), 9, Err(Error::ResponseTooLarge)),
    ] {
        let port = serve(Some(response.into_bytes()));
        let (result, body) = request(&format!("http://127.0.0.1:{port}/"), 5000, 5000, 8);
        assert_eq!(result, expected, "{n} bytes");
        assert!(body.len() == n || result.is_err());
    }
}

#[test]
fn connect_deadline_bounds_a_stalled_handshake() {
    let port = serve(None);
    let started = Instant::now();
    let (result, _) = request(&format!("https://127.0.0.1:{port}/"), 200, 10_000, 8);
    assert_eq!(result, Err(Error::RequestTimeout));
    assert!(started.elapsed() < Duration::from_secs(2));
}

unsafe extern "C" fn abort_sink(context: *mut c_void, _: *const u8, _: usize) -> c_int {
    // SAFETY: the test passes the error-code slot as the context.
    let code = unsafe { CStr::from_ptr(*context.cast::<*const c_char>()) };
    // The failure name is preset before the guarded body runs.
    assert_eq!(code, Error::InternalError.code());
    1
}

fn call(request: Option<&FetchRequest>) -> (i32, u16, String) {
    let (mut status, mut code) = (0u16, std::ptr::null::<c_char>());
    let slot = &raw mut code;
    let request = request.map_or(std::ptr::null(), |request| request as *const _);
    // SAFETY: every pointer is valid or null, as the header allows.
    let result =
        unsafe { gufo_http_fetch(request, Some(abort_sink), slot.cast(), &mut status, slot) };
    // SAFETY: the name is a static C string once set.
    let name = unsafe {
        code.as_ref()
            .map(|code| CStr::from_ptr(code).to_str().unwrap().to_owned())
    };
    (result, status, name.unwrap_or_default())
}

#[test]
fn ffi_rejects_bad_input_and_reports_aborts() {
    let port = serve(Some(
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}".to_vec(),
    ));
    let url = format!("http://127.0.0.1:{port}/");
    let good = FetchRequest::for_test(Text::new(url.as_bytes()), 0, 1000);
    assert_eq!(call(Some(&good)), (2, 0, "internal_error".into()));
    assert_eq!(call(None), (1, 0, "invalid_request".into()));
    for bad in [
        FetchRequest::for_test(Text::new(b""), 0, 1000),
        FetchRequest::for_test(
            Text {
                data: std::ptr::null(),
                len: 3,
            },
            0,
            1000,
        ),
        FetchRequest::for_test(Text::new(url.as_bytes()), 2, 1000),
        FetchRequest::for_test(Text::new(url.as_bytes()), 0, 0),
    ] {
        assert_eq!(call(Some(&bad)), (1, 0, "invalid_request".into()));
    }
    let (mut status, null) = (0, std::ptr::null_mut());
    // SAFETY: a null error slot is rejected before any write.
    let result = unsafe { gufo_http_fetch(&good, None, null, &mut status, null.cast()) };
    assert_eq!(result, 1);
}
