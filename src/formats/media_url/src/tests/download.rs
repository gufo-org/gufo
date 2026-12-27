//! Downloads from a TLS server on 127.0.0.1, which the tests' own filter
//! allows. The expected results are those of the curl client that the HTTP
//! client replaced.

use std::time::{Duration, Instant};

use gufo_testing::env::Vars;
use gufo_testing::{CA, Request, Server, TempDir, reply};

use super::{budget, outcome};
use crate::Kind;

const FAILED: &str = "cannot download image within size/time limits";
const BUDGET: usize = 1 << 20;

fn respond(request: &Request) -> Vec<u8> {
    let path = request.path();
    let redirect = |status, to: &str| reply(status, &[("Location", to)], "moved");
    if let Some(rest) = path.strip_prefix("/to/") {
        let (status, location) = rest.split_once('/').unwrap();
        let byte = |at| u8::from_str_radix(&location[at..at + 2], 16).unwrap();
        let location = (0..location.len()).step_by(2).map(byte).collect();
        return redirect(status.parse().unwrap(), &String::from_utf8(location).unwrap());
    }
    if let Some(hops) = path.strip_prefix("/hop/").and_then(|hops| hops.parse::<u32>().ok())
        && hops > 0
    {
        return redirect(302, &format!("/hop/{}", hops - 1));
    }
    match path {
        "/empty" => reply(200, &[], ""),
        "/no-location" => reply(302, &[], "{}"),
        "/early-close" => b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n0123456789".to_vec(),
        "/chunked" => {
            let chunk = [b"4000\r\n", &[b'x'; 0x4000][..], b"\r\n"].concat();
            let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
            [head, chunk.repeat(BUDGET / 0x4000 + 1), b"0\r\n\r\n".to_vec()].concat()
        }
        "/stall" => {
            std::thread::sleep(Duration::from_secs(2));
            Vec::new()
        }
        _ => match path.strip_prefix("/status/") {
            Some(status) => reply(status.parse().unwrap(), &[], "image"),
            None => reply(200, &[], "image"),
        },
    }
}

/// The path that answers with `status` and `location`, which goes in
/// hexadecimal so that nothing changes it on its way to the server.
fn to(status: u16, location: &str) -> String {
    let location: String = location.bytes().map(|b| format!("{b:02x}")).collect();
    format!("/to/{status}/{location}")
}

/// The server, with its CA as the only root while this lives.
struct Origin {
    server: Server,
    _vars: Vars,
    _dir: TempDir,
}

impl Origin {
    /// `proxy` goes into the proxy variables.
    fn new(proxy: Option<&str>) -> Self {
        let dir = TempDir::new("media-url");
        let ca = dir.write("ca.pem", CA);
        let vars = Vars::set(&[
            ("NIX_SSL_CERT_FILE", None),
            ("SSL_CERT_DIR", None),
            ("SSL_CERT_FILE", ca.to_str()),
            ("https_proxy", proxy),
            ("all_proxy", proxy),
        ]);
        Self { server: Server::tls(respond), _vars: vars, _dir: dir }
    }

    fn url(&self, path: &str) -> String {
        format!("https://127.0.0.1:{}{path}", self.server.port)
    }

    /// Downloads `url` from 127.0.0.1 only.
    fn get(&self, url: &str, bytes: usize) -> (Result<Vec<u8>, String>, usize) {
        let (mut budget, loopback) = (budget(bytes), |ip: &[u8]| ip == [127, 0, 0, 1]);
        let result = crate::read_from(Kind::Image, url.as_bytes(), &mut budget, &loopback);
        outcome(result, &budget)
    }

    /// The last target the server was asked for.
    fn last(&self) -> Option<String> {
        self.server.take_requests().pop().map(|request| request.target)
    }

    #[track_caller]
    fn downloads(&self, path: &str) {
        assert_eq!(
            self.get(&self.url(path), BUDGET),
            (Ok(b"image".to_vec()), BUDGET - 5),
            "{path}"
        );
    }

    #[track_caller]
    fn fails(&self, url: &str) {
        assert_eq!(self.get(url, BUDGET), (Err(FAILED.into()), BUDGET), "{url}");
    }
}

#[test]
fn a_status_from_400_or_an_empty_body_fails() {
    let origin = Origin::new(None);
    origin.downloads("/status/200");
    for path in ["/status/400", "/status/404", "/status/500", "/empty"] {
        origin.fails(&origin.url(path));
    }
    assert_eq!(origin.get(&origin.url("/no-location"), 8), (Ok(b"{}".to_vec()), 6));
}

#[test]
fn redirects_are_followed_three_times() {
    let origin = Origin::new(None);
    for status in [300, 301, 302, 303, 304, 307, 308] {
        origin.downloads(&to(status, "/status/200"));
    }
    origin.downloads("/hop/3");
    origin.fails(&origin.url("/hop/4"));
    let port = origin.server.port;
    for (location, seen) in [
        (format!("https://127.0.0.1:{port}/status/200"), "/status/200"),
        (format!("//127.0.0.1:{port}/status/200"), "/status/200"),
        (format!("https://localhost:{port}/status/200"), "/status/200"),
        ("../../status/200".into(), "/status/200"),
        ("/x/../status/./200".into(), "/status/200"),
        ("/status/200?q=a b".into(), "/status/200?q=a+b"),
        ("/sp ace".into(), "/sp%20ace"),
        ("/a%2fb?c=%2f+|{}".into(), "/a%2Fb?c=%2F+|{}"),
    ] {
        origin.downloads(&to(302, &location));
        assert_eq!(origin.last().as_deref(), Some(seen), "{location}");
    }
}

#[test]
fn every_hop_needs_https_and_an_allowed_address() {
    let origin = Origin::new(None);
    let port = origin.server.port;
    for refused in [
        format!("https://127.0.0.2:{port}/"),
        // 127.0.0.2, as some resolvers read it.
        format!("https://2130706434:{port}/"),
        format!("https://[::1]:{port}/"),
        format!("https://user@127.0.0.1:{port}/"),
    ] {
        origin.fails(&refused);
        assert_eq!(origin.last(), None, "{refused}");
        origin.fails(&origin.url(&to(302, &refused)));
        assert_eq!(origin.server.take_requests().len(), 1, "{refused}");
    }
    let plain = Server::new(|_| reply(200, &[], "image"));
    origin.fails(&origin.url(&to(302, &plain.url())));
    assert!(plain.take_requests().is_empty());
    let http = "image URL must use HTTPS or a base64 data URL";
    assert_eq!(origin.get(&plain.url(), 8), (Err(http.into()), 8));
}

/// `read`, which has no filter to choose, refuses every loopback form before
/// it connects.
#[test]
fn the_real_filter_refuses_loopback() {
    let origin = Origin::new(None);
    for host in ["127.0.0.1", "localhost", "[::1]", "2130706433"] {
        let url = format!("https://{host}:{}/status/200", origin.server.port);
        super::refused(url, FAILED);
        assert_eq!(origin.last(), None, "{host}");
    }
}

#[test]
fn a_url_is_encoded_and_must_be_text() {
    let origin = Origin::new(None);
    origin.downloads("/caf\u{e9} x");
    assert_eq!(origin.last().as_deref(), Some("/caf%C3%A9%20x"));
    let url = [origin.url("/").as_bytes(), b"\xff"].concat();
    super::refused(url, FAILED);
}

#[test]
fn proxies_are_ignored() {
    let proxy = Server::proxy();
    let origin = Origin::new(Some(&proxy.url()));
    origin.downloads("/status/200");
    assert!(proxy.take_requests().is_empty());
}

#[test]
fn arriving_bytes_leave_the_budget() {
    let origin = Origin::new(None);
    let url = origin.url("/status/200");
    assert_eq!(origin.get(&url, 5), (Ok(b"image".to_vec()), 0));
    // Refused by its length, before any byte.
    assert_eq!(origin.get(&url, 4), (Err(FAILED.into()), 4));
    // Cut short: what arrived stays spent.
    assert_eq!(origin.get(&origin.url("/early-close"), 100), (Err(FAILED.into()), 90));
    let (result, left) = origin.get(&origin.url("/chunked"), BUDGET);
    assert_eq!(result, Err(FAILED.into()));
    assert!(left < BUDGET, "{left} bytes left");
}

#[test]
fn the_deadline_ends_a_download() {
    let origin = Origin::new(None);
    let mut budget = crate::Budget { remaining_ms: 300, ..budget(8) };
    let (url, started) = (origin.url("/stall"), Instant::now());
    let result = crate::read_from(Kind::Video, url.as_bytes(), &mut budget, &|_| true);
    assert_eq!(outcome(result, &budget), (Err(FAILED.into()), 8));
    assert!(started.elapsed() < Duration::from_millis(1500), "{:?}", started.elapsed());
}
