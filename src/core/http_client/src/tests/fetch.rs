use std::io::Write;
use std::net::IpAddr;
use std::time::{Duration, Instant};

use super::{get, run, run_with, serve};
use crate::error::Error;
use crate::{Abort, Allow, Hooks, Request};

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
        total_timeout: Some(Duration::from_secs(10)),
        ..get(&url)
    };
    assert_eq!(run(&request, &[]).0, Err(Error::RequestTimeout));
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn address_filter_checks_every_hop_and_ignores_proxies() {
    let fixture = super::Fixture::new(|head| {
        let location = head.split(' ').nth(1).unwrap_or_default().trim_start_matches("/to/");
        let redirect =
            format!("HTTP/1.1 302 X\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n");
        let done = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_owned();
        if head.starts_with("GET /to/") { redirect } else { done }.into_bytes()
    });
    let port = fixture.port;
    let seen = std::sync::Mutex::new(Vec::new());
    let loopback = |ip: IpAddr, scope: u32| {
        seen.lock().unwrap().push((ip, scope));
        ip == IpAddr::from([127, 0, 0, 1])
    };
    let refuse = |_: IpAddr, _: u32| false;
    let proxy = [("http_proxy", "http://127.0.0.1:9")];
    for (url, allow, expected) in [
        (format!("http://127.0.0.1:{port}/"), &refuse as Allow, Err(Error::AddressRefused)),
        (format!("http://2130706433:{port}/"), &refuse, Err(Error::AddressRefused)),
        (format!("http://localhost:{port}/"), &refuse, Err(Error::AddressRefused)),
        (format!("http://2130706433:{port}/"), &loopback, Ok(200)),
        (
            format!("http://127.0.0.1:{port}/to/http://127.0.0.2:{port}/"),
            &loopback,
            Err(Error::AddressRefused),
        ),
    ] {
        let heads = fixture.heads().len();
        let request = Request { direct: true, max_redirects: 1, ..get(&url) };
        assert_eq!(run_with(&request, &proxy, Some(allow)).0, expected, "{url}");
        let connects = fixture.heads().len() - heads;
        assert_eq!(connects, usize::from(expected.is_ok() || url.contains("/to/")), "{url}");
    }
    assert!(seen.lock().unwrap().iter().all(|&(_, scope)| scope == 0));
    let url = format!("http://127.0.0.1:{port}/");
    let proxied = Request { max_redirects: 1, ..get(&url) };
    assert_eq!(run_with(&proxied, &[], Some(&loopback)).0, Err(Error::InvalidRequest));
    assert_eq!(run(&proxied, &proxy).0, Err(Error::ConnectFailed));
}

/// Sends a head, then `body` one byte per `pause`.
fn trickle(body: &'static [u8], pause: Duration) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        super::read_head(&mut conn);
        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
        conn.write_all(head.as_bytes()).unwrap();
        for byte in body.chunks(1) {
            std::thread::sleep(pause);
            drop(conn.write_all(byte));
        }
    });
    port
}

#[test]
fn watchdog_stops_slow_stalled_and_cancelled_transfers() {
    let watched = |url: &str, low_speed, cancel: bool| {
        let request = Request { total_timeout: None, low_speed, ..get(url) };
        let mut sink = |_: &[u8]| Ok::<(), Abort>(());
        let cancelled = || cancel;
        let hooks = Hooks {
            head: None,
            body: &mut sink,
            allow: None,
            cancelled: cancel.then_some(&cancelled as &dyn Fn() -> bool),
        };
        let started = Instant::now();
        (crate::fetch::run(&request, hooks, &super::env(&[])), started.elapsed())
    };
    let window = Some((2, Duration::from_millis(300)));
    let stalled = format!("http://127.0.0.1:{}/", serve(None));
    let (result, took) = watched(&stalled, window, false);
    assert_eq!(result, Err(Error::TransferTooSlow));
    assert!(took < Duration::from_millis(1500), "{took:?}");
    let (result, took) = watched(&format!("http://127.0.0.1:{}/", serve(None)), None, true);
    assert_eq!(result, Err(Error::Aborted));
    assert!(took < Duration::from_millis(2500), "{took:?}");
    let slow = format!("http://127.0.0.1:{}/", trickle(b"0123456789", Duration::from_millis(200)));
    assert_eq!(
        watched(&slow, Some((3, Duration::from_millis(300))), false).0,
        Err(Error::TransferTooSlow)
    );
    let fast = format!("http://127.0.0.1:{}/", trickle(b"0123456789", Duration::from_millis(20)));
    assert_eq!(watched(&fast, window, false).0, Ok(200));
}
