use std::io::{Read, Write};
use std::net::{IpAddr, TcpStream};
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};

use gufo_testing::{Server, reply};

use super::{get, run, run_with, serve, silent};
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
        // The head sink refuses the status before the length is checked.
        (
            "HTTP/1.1 404 No\r\nX-Abort: 1\r\nContent-Length: 9\r\n\r\n123456789".into(),
            9,
            Err(Error::Aborted),
        ),
    ] {
        let url = serve(response).url();
        let (result, body, _) = run(&crate::Request { max_body_bytes: 8, ..get(&url) }, &[]);
        assert_eq!(result, expected, "{n} bytes");
        assert!(body.len() == n || result.is_err());
    }
}

#[test]
fn connect_deadline_bounds_a_stalled_handshake() {
    let port = silent().port;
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
    let fixture = Server::new(|request| match request.target.strip_prefix("/to/") {
        Some(location) => reply(302, &[("Location", location)], ""),
        None => reply(200, &[], "ok"),
    });
    let port = fixture.port;
    let seen = std::sync::Mutex::new(Vec::new());
    let loopback = |ip: IpAddr, scope: u32| {
        seen.lock().unwrap().push((ip, scope));
        ip == IpAddr::from([127, 0, 0, 1])
    };
    let refuse = |_: IpAddr, _: u32| false;
    let proxy = [("http_proxy", "http://127.0.0.1:9")];
    // glibc resolves the legacy decimal form of 127.0.0.1, so the filter
    // must see the address it names; Windows' resolver rejects the name,
    // which cannot reach the address either.
    let decimal = |reached: Result<u16, Error>| {
        if cfg!(windows) { Err(Error::ResolveFailed) } else { reached }
    };
    for (url, allow, expected) in [
        (format!("http://127.0.0.1:{port}/"), &refuse as Allow, Err(Error::AddressRefused)),
        (format!("http://2130706433:{port}/"), &refuse, decimal(Err(Error::AddressRefused))),
        (format!("http://localhost:{port}/"), &refuse, Err(Error::AddressRefused)),
        (format!("http://2130706433:{port}/"), &loopback, decimal(Ok(200))),
        (
            format!("http://127.0.0.1:{port}/to/http://127.0.0.2:{port}/"),
            &loopback,
            Err(Error::AddressRefused),
        ),
    ] {
        let request = Request { direct: true, max_redirects: 1, ..get(&url) };
        assert_eq!(run_with(&request, &proxy, Some(allow)).0, expected, "{url}");
        let connects = fixture.take_requests().len();
        assert_eq!(connects, usize::from(expected.is_ok() || url.contains("/to/")), "{url}");
    }
    assert!(seen.lock().unwrap().iter().all(|&(_, scope)| scope == 0));
    let url = format!("http://127.0.0.1:{port}/");
    let proxied = Request { max_redirects: 1, ..get(&url) };
    assert_eq!(run_with(&proxied, &[], Some(&loopback)).0, Err(Error::InvalidRequest));
    assert_eq!(run(&proxied, &proxy).0, Err(Error::ConnectFailed));
}

/// Sends a head, then `body` one byte per `pause`.
fn trickle(body: &'static [u8], pause: Duration) -> Server {
    Server::raw(move |mut conn| {
        // The request, which arrives whole.
        let _ = conn.read(&mut [0; 4096])?;
        write!(conn, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len())?;
        for byte in body.chunks(1) {
            std::thread::sleep(pause);
            conn.write_all(byte)?;
        }
        Ok(())
    })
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
    let stalled = silent().url();
    let (result, took) = watched(&stalled, window, false);
    assert_eq!(result, Err(Error::TransferTooSlow));
    assert!(took < Duration::from_millis(1500), "{took:?}");
    let (result, took) = watched(&silent().url(), None, true);
    assert_eq!(result, Err(Error::Aborted));
    assert!(took < Duration::from_millis(2500), "{took:?}");
    let slow = trickle(b"0123456789", Duration::from_millis(200)).url();
    assert_eq!(
        watched(&slow, Some((3, Duration::from_millis(300))), false).0,
        Err(Error::TransferTooSlow)
    );
    let fast = trickle(b"0123456789", Duration::from_millis(20)).url();
    assert_eq!(watched(&fast, window, false).0, Ok(200));
}

/// A SOCKS5 proxy for one connection that records the login, the address
/// type and the address, then forwards to `to`.
fn socks5(to: u16, seen: Sender<(Vec<u8>, u8, Vec<u8>)>) -> Server {
    Server::raw(move |mut conn| {
        let mut reader = conn.try_clone()?;
        let mut read = |n: u8| {
            let mut buf = vec![0; usize::from(n)];
            reader.read_exact(&mut buf).map(|()| buf)
        };
        let methods = read(2)?[1];
        let mut login = Vec::new();
        if read(methods)?.contains(&2) {
            conn.write_all(&[5, 2])?;
            let user = read(2)?[1];
            login = read(user)?;
            let pass = read(1)?[0];
            login.extend(read(pass)?);
            conn.write_all(&[1, 0])?;
        } else {
            conn.write_all(&[5, 0])?;
        }
        let kind = read(4)?[3];
        let length = if kind == 3 { read(1)?[0] } else { [4, 16][usize::from(kind / 4)] };
        let address = read(length)?;
        read(2)?;
        seen.send((login, kind, address)).unwrap();
        conn.write_all(&[5, 0, 0, 1, 127, 0, 0, 1, 0, 0])?;
        let mut upstream = TcpStream::connect(("127.0.0.1", to))?;
        let (mut back, mut forth) = (upstream.try_clone()?, conn.try_clone()?);
        std::thread::spawn(move || std::io::copy(&mut back, &mut forth));
        std::io::copy(&mut conn, &mut upstream).map(drop)
    })
}

#[test]
fn socks5_tunnels_resolving_locally_or_remotely() {
    let origin = Server::new(|_| reply(200, &[], "ok"));
    for (scheme, login) in [("socks5", ""), ("socks5h", "u:p@")] {
        let (sender, seen) = channel();
        let proxy = format!("{scheme}://{login}127.0.0.1:{}", socks5(origin.port, sender).port);
        let login = login.replace([':', '@'], "").into_bytes();
        let url = format!("http://localhost:{}/", origin.port);
        let (result, body, _) = run(&get(&url), &[("all_proxy", &proxy)]);
        assert_eq!((result, body), (Ok(200), b"ok".to_vec()), "{scheme}");
        // socks5 sends the address it resolved, IPv4 or IPv6; socks5h the name.
        let (seen_login, kind, address) = seen.recv().unwrap();
        let remote = (kind == 3).then_some(address);
        assert_eq!(
            (seen_login, remote),
            (login, scheme.ends_with('h').then(|| b"localhost".to_vec()))
        );
        assert_eq!(origin.take_requests().pop().unwrap().target, "/");
    }
    let closed = format!("socks5://127.0.0.1:{}", Server::raw(|_| Ok(())).port);
    let url = format!("http://127.0.0.1:{}/", origin.port);
    assert_eq!(run(&get(&url), &[("all_proxy", &closed)]).0, Err(Error::ProxyFailed));
    let unreachable = [("all_proxy", "socks5://127.0.0.1:9")];
    assert_eq!(run(&get(&url), &unreachable).0, Err(Error::ConnectFailed));
}
