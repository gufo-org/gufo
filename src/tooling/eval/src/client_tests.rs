use super::*;
use gufo_testing::{LONG, Server, reply};
use std::io::{Read, Write};
use std::net::TcpListener;

fn check_transfer(post: bool, response: &'static [u8], stalls: bool) {
    let server = if stalls {
        Server::raw(move |mut peer| {
            let _ = peer.read(&mut [0; 4096])?;
            peer.write_all(response)?;
            std::thread::sleep(LONG);
            Ok(())
        })
    } else {
        Server::new(|_| response.to_vec())
    };
    let client = HttpClient::new(&server.url(), "", Duration::from_millis(100));
    let result = if post { client.post_json("/completion", b"{}") } else { client.get("/models") };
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
    let server = Server::new(|_| reply(404, &[], "{}"));
    let client = HttpClient::new(&format!("{}/v1//", server.url()), "token", REQUEST_TIMEOUT);
    assert_eq!(client.base_url(), format!("{}/v1", server.url()));
    let result = client.post_json("chat", b"{}");
    assert!(result.transport_ok);
    assert_eq!(result.status_code, 404);
    let request = &server.take_requests()[0];
    assert_eq!((&*request.method, &*request.target), ("POST", "/v1/chat"));
    assert_eq!(request.body, b"{}");
    for (name, value) in [
        ("User-Agent", "gufo-eval/1"),
        ("Accept", "application/json"),
        ("Content-Type", "application/json"),
        ("Authorization", "Bearer token"),
    ] {
        assert_eq!(request.header(name), Some(value), "{name}");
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
