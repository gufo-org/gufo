use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

/// Serves one connection: reads the request head (and `body_bytes` of
/// body), sends `response` and then, when `stalls`, holds the connection
/// until the client is done. Returns the request text.
fn serve_once(
    response: &'static [u8],
    stalls: bool,
    body_bytes: usize,
) -> (String, thread::JoinHandle<String>, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (release, released) = mpsc::channel::<()>();
    let server = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let read = peer.read(&mut buffer).unwrap();
            request.extend_from_slice(&buffer[..read]);
            let text = String::from_utf8_lossy(&request);
            if let Some(end) = text.find("\r\n\r\n") {
                if request.len() >= end + 4 + body_bytes || read == 0 {
                    break;
                }
            }
            if read == 0 {
                break;
            }
        }
        if !response.is_empty() {
            peer.write_all(response).unwrap();
        }
        if stalls {
            // Also bounds the test if the deadline regresses.
            let _ = released.recv_timeout(Duration::from_secs(2));
        }
        String::from_utf8_lossy(&request).into_owned()
    });
    (base, server, release)
}

fn check_transfer(post: bool, response: &'static [u8], stalls: bool) {
    let (base, server, release) = serve_once(response, stalls, if post { 2 } else { 0 });
    let client = HttpClient::new(&base, "", Duration::from_millis(100));
    let result = if post { client.post_json("/completion", b"{}") } else { client.get("/models") };
    let _ = release.send(());
    server.join().unwrap();
    if stalls {
        assert!(!result.transport_ok);
        assert_eq!(result.transport_code, "request_timeout");
        assert!(result.body.is_empty());
        assert!(
            (50.0..1500.0).contains(&result.elapsed_ms),
            "deadline applies after connecting, also to a partial response: {}",
            result.elapsed_ms
        );
    } else {
        assert!(result.transport_ok);
        assert_eq!(result.status_code, 200);
        assert_eq!(result.body, b"{}");
    }
}

#[test]
fn request_deadlines() {
    for post in [false, true] {
        check_transfer(post, b"", true);
        check_transfer(post, b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{", true);
        check_transfer(post, b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}", false);
    }
}

#[test]
fn sends_the_eval_headers() {
    let response = b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}";
    let (base, server, _release) = serve_once(response, false, 2);
    let client = HttpClient::new(&format!("{base}/v1//"), "token", REQUEST_TIMEOUT);
    assert_eq!(client.base_url(), format!("{base}/v1"));
    let result = client.post_json("chat", b"{}");
    let request = server.join().unwrap().to_ascii_lowercase();
    assert!(result.transport_ok);
    assert_eq!(result.status_code, 404);
    assert!(request.starts_with("post /v1/chat http/1.1\r\n"), "{request}");
    for header in [
        "user-agent: gufo-eval/1\r\n",
        "accept: application/json\r\n",
        "content-type: application/json\r\n",
        "authorization: bearer token\r\n",
    ] {
        assert!(request.contains(header), "{header} in {request}");
    }
}

#[test]
fn settings() {
    let client = HttpClient::new("http://h", "", REQUEST_TIMEOUT);
    let (headers, timeout) = client.settings(Method::Get);
    assert_eq!(timeout, Duration::from_secs(30));
    assert_eq!(headers.len(), 2);
    let (headers, timeout) = client.settings(Method::Post);
    assert_eq!(timeout, Duration::from_secs(1800));
    assert_eq!(headers.last().unwrap().0, "Content-Type");
}

#[test]
fn transport_failures_clear_the_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let result = HttpClient::new(&base, "", REQUEST_TIMEOUT).get("/models");
    assert!(!result.transport_ok);
    assert_eq!(result.status_code, 0);
    assert!(!result.transport_code.is_empty());
}

#[test]
fn base_url_validation() {
    let cases = [
        ("http://h/v1", Ok(())),
        ("https://h", Ok(())),
        ("http://h/u@x", Ok(())),
        ("ftp://h", Err("--base-url must use http:// or https://")),
        ("HTTP://h", Err("--base-url must use http:// or https://")),
        ("http://h?x", Err("--base-url must not contain a query or fragment")),
        ("http://h/#x", Err("--base-url must not contain a query or fragment")),
        ("http://", Err("--base-url is missing a host")),
        ("https:///v1", Err("--base-url is missing a host")),
        ("http://u:p@h/v1", Err("--base-url must not embed credentials")),
    ];
    for (url, expected) in cases {
        assert_eq!(validate_base_url(url), expected, "{url}");
    }
    assert_eq!(normalize_base_url("http://h///"), "http://h");
}
