use std::time::{Duration, Instant};

use super::{get, run, serve};
use crate::error::Error;

#[test]
fn body_cap_is_inclusive() {
    let length =
        |n: usize| format!("HTTP/1.1 200 OK\r\nContent-Length: {n}\r\n\r\n{}", "x".repeat(n));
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
        let url = format!("http://127.0.0.1:{port}/");
        let (result, body, _) = run(&crate::Request { max_body_bytes: 8, ..get(&url) }, &[]);
        assert_eq!(result, expected, "{n} bytes");
        assert!(body.len() == n || result.is_err());
    }
}

#[test]
fn connect_deadline_bounds_a_stalled_handshake() {
    let port = serve(None);
    let started = Instant::now();
    let url = format!("https://127.0.0.1:{port}/");
    let request = crate::Request {
        connect_timeout: Duration::from_millis(200),
        total_timeout: Duration::from_secs(10),
        ..get(&url)
    };
    assert_eq!(run(&request, &[]).0, Err(Error::RequestTimeout));
    assert!(started.elapsed() < Duration::from_secs(2));
}
