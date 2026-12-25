//! Which connections stay open, close and count toward the limit.

use crate::app::{Call, Entry, Methods};
use crate::host::{Host, Raised};
use crate::reply::{Answer, Answered, Ended, Stream};
use crate::tests::Server;
use gufo_http_server::GufoHttpServerConfig;
use gufo_testing::{Client, LONG, Reply, events};
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Names the client and sends the body back.
fn echo<'a>(_: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    Ok(Answer::ok([call.client.as_bytes(), b" sent ", call.body].concat()))
}

/// Two events; the second reports a failure when the request has a body. As
/// `/ready` does, it waits at the server's gate, after its first event.
fn stream<'a>(host: &'a Host, call: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    let run = |write: &mut crate::reply::Write<'_>| {
        write(b"data: first\n\n");
        host.ready()?;
        if !call.body.is_empty() {
            write(b"data: failed\n\n");
            return Ok(Ended {
                error_code: Some("injected".into()),
                error_sent: true,
                ..Ended::default()
            });
        }
        write(b"data: [DONE]\n\n");
        Ok(Ended::default())
    };
    Ok(Stream { events: true, defer: false, run: Box::new(run) }.answer())
}

const ROUTES: &[Entry] =
    &[(&["/echo"], Methods::Post, echo), (&["/stream"], Methods::Post, stream)];

/// Keeps connections alive, and idle ones for so long that no test sees it.
fn server(configure: impl FnOnce(&mut GufoHttpServerConfig)) -> Server {
    Server::open(ROUTES, |config| {
        config.max_connections = 16;
        config.keep_alive_idle_timeout_ms = 30_000;
        config.max_requests_per_connection = 1000;
        configure(config);
    })
}

const HEALTH: &str = "GET /health HTTP/1.1\r\n\r\n";

fn connect(server: &Server) -> Client {
    Client::connect(server.port)
}

/// The reply of a new connection to `request`.
fn answer(server: &Server, request: &str) -> Reply {
    let mut client = connect(server);
    client.send(request);
    client.reply()
}

/// The status a request gets that needs a free place.
fn echo_status(server: &Server) -> u16 {
    connect(server).post("/echo", "ping").status
}

/// Holds every place with a request whose body does not arrive.
fn hold_every_place(server: &Server) -> Vec<Client> {
    let clients = (0..16).map(|_| {
        let mut client = connect(server);
        client.send("POST /echo HTTP/1.1\r\nContent-Length: 512\r\n\r\npin");
        client
    });
    clients.collect()
}

/// A supervisor restarts a server whose health poll fails, so a full server
/// still answers one, and nothing else. The transport's `LIVENESS_PATHS`
/// repeats the aliases of `app.rs`; one missing there fails here.
#[test]
fn a_full_server_answers_health_polls_only() {
    let server = server(|_| {});
    let _held = hold_every_place(&server);
    assert_eq!(echo_status(&server), 503);
    for path in ["/", "/health", "/v1/health", "/healthz"] {
        let reply = connect(&server).get(path);
        assert_eq!((reply.status, reply.text()), (200, r#"{"status":"ok"}"#), "{path}");
    }
    // Readiness needs a handler.
    assert_eq!(connect(&server).get("/ready").status, 503);
    server.gate.lost.store(true, Ordering::SeqCst);
    let mut client = connect(&server);
    client.send(HEALTH);
    let reply = client.rest(LONG);
    assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
    assert!(reply.contains(r#""status":"device_lost""#), "{reply}");
    // It is written without a stall timeout, so a socket must hold it whole.
    assert!(reply.len() < 1024, "{reply}");
}

/// `Date` and `X-Request-Id` are missing by design, see
/// docs/internal/server.md; the connection closes, as nothing would reuse it.
#[test]
fn a_full_server_answers_health_with_the_same_headers() {
    let server = server(|_| {});
    let idle = answer(&server, HEALTH);
    let _held = hold_every_place(&server);
    let busy = answer(&server, HEALTH);
    assert_eq!((idle.status, busy.status), (200, 200));
    for name in [
        "Content-Type",
        "Access-Control-Allow-Origin",
        "Access-Control-Allow-Methods",
        "Access-Control-Allow-Headers",
    ] {
        assert!(idle.header(name).is_some_and(|value| !value.is_empty()), "{name}");
        assert_eq!(idle.header(name), busy.header(name), "{name}");
    }
    assert_eq!(busy.header("Connection"), Some("close"));
}

#[test]
fn a_connection_serves_one_request_after_another() {
    let server = server(|_| {});
    let mut client = connect(&server);
    for _ in 0..2 {
        client.send(HEALTH);
        let reply = client.reply();
        assert_eq!((reply.status, reply.header("Connection")), (200, Some("keep-alive")));
    }
    // Bytes after a request, or after its body, belong to the next one.
    client.send(HEALTH.repeat(2));
    assert_eq!((client.reply().status, client.reply().status), (200, 200));
    client.send(format!("POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping{HEALTH}"));
    assert_eq!(client.reply().text(), "127.0.0.1 sent ping");
    assert_eq!(client.reply().status, 200);
    // A stream ends at its last chunk, also when it reports a failure.
    for (body, last) in [("", "[DONE]"), ("fail", "failed")] {
        let reply = client.post("/stream", body);
        assert_eq!((reply.status, reply.header("Transfer-Encoding")), (200, Some("chunked")));
        assert_eq!(events(reply.text()), ["first", last]);
    }
    // HTTP/1.0 asks for it.
    client.send("GET /health HTTP/1.0\r\nConnection: keep-alive\r\n\r\n");
    assert_eq!(client.reply().status, 200);
    // `close` wins over `keep-alive`.
    client.send("GET /health HTTP/1.1\r\nConnection: keep-alive, close\r\n\r\n");
    assert_eq!(client.reply().header("Connection"), Some("close"));
    assert_eq!(client.rest(LONG), "");
}

#[test]
fn a_head_reply_has_no_body_and_keeps_the_connection() {
    let server = server(|_| {});
    let mut client = connect(&server);
    client.send("HEAD /missing HTTP/1.1\r\n\r\n");
    let reply = client.reply_to_head();
    assert_eq!(reply.status / 100, 4);
    assert!(reply.header("Content-Length").is_some());
    assert_eq!(client.get("/health").status, 200);
}

/// What follows such a request cannot be told from its rest.
#[test]
fn declined_upgrades_and_malformed_requests_close() {
    let server = server(|_| {});
    let upgrade = "GET /health HTTP/1.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n";
    for (request, status) in [(upgrade, 200), ("POST /echo HTTP/1.1 extra\r\n\r\n", 400)] {
        let mut client = connect(&server);
        client.send(request);
        let reply = client.reply();
        assert_eq!((reply.status, reply.header("Connection")), (status, Some("close")));
        assert_eq!(client.rest(LONG), "");
    }
}

#[test]
fn a_connection_closes_after_its_last_request() {
    let server = server(|config| config.max_requests_per_connection = 2);
    let mut client = connect(&server);
    for connection in ["keep-alive", "close"] {
        client.send(HEALTH);
        let reply = client.reply();
        assert_eq!((reply.status, reply.header("Connection")), (200, Some(connection)));
    }
    assert_eq!(client.rest(LONG), "");
}

/// The limit starts with the first reply: a client may connect early.
#[test]
fn an_idle_connection_closes_after_its_first_reply() {
    let server = server(|config| config.keep_alive_idle_timeout_ms = 100);
    let mut client = connect(&server);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(client.get("/health").status, 200);
    assert_eq!(client.rest(LONG), "");
}

/// An idle connection does not refuse a new client: it closes for it.
#[test]
fn an_idle_connection_gives_up_its_place() {
    let server = server(|config| config.max_connections = 1);
    let mut idle = connect(&server);
    idle.send(HEALTH);
    assert_eq!(idle.reply().header("Connection"), Some("keep-alive"));
    // It becomes idle just after its reply, so the first tries may be refused.
    assert_eq!(server.status_when_free("/ready"), 200);
    assert_eq!(idle.rest(LONG), "");
}

/// They count from the moment they are accepted, not from their first byte.
/// There are many, so that one which gives up its place has done so by the
/// time the last one arrives.
#[test]
fn silent_connections_keep_their_places() {
    let server = server(|_| {});
    let mut silent: Vec<Client> = (0..16).map(|_| connect(&server)).collect();
    assert_eq!(echo_status(&server), 503);
    assert_eq!(silent[0].get("/health").status, 200);
}

#[test]
fn a_connection_with_a_part_of_a_request_keeps_its_place() {
    let server = server(|config| config.max_connections = 1);
    let mut client = connect(&server);
    client.send(format!("{HEALTH}GET /hea"));
    assert_eq!(client.reply().status, 200);
    assert_eq!(echo_status(&server), 503);
    client.send("lth HTTP/1.1\r\nConnection: close\r\n\r\n");
    assert_eq!(client.reply().status, 200);
}

#[test]
fn a_connection_that_streams_keeps_its_place() {
    let server = server(|config| config.max_connections = 1);
    server.gate.hold(true);
    let mut client = connect(&server);
    client.request("POST", "/stream", "", "");
    assert!(client.read_until("data: first\n\n").starts_with("HTTP/1.1 200 "));
    assert_eq!(echo_status(&server), 503);
    server.gate.hold(false);
    assert!(client.read_until("0\r\n\r\n").contains("data: [DONE]\n\n"));
}

/// A request's record is written after its reply. The connection gives up its
/// place before that, so a client may connect again as soon as it has the
/// reply.
#[test]
fn a_connection_that_closes_gives_up_its_place_at_once() {
    let server = server(|config| {
        config.max_connections = 1;
        config.keep_alive = 0;
    });
    server.gate.hold(true);
    server.gate.hold_record.store(true, Ordering::SeqCst);
    assert_eq!(echo_status(&server), 200);
    server.gate.wait_for(1);
    assert_eq!(echo_status(&server), 200);
}

/// A slow client's bytes end neither its request nor the next one.
#[test]
fn a_request_may_arrive_byte_by_byte() {
    let server = server(|_| {});
    let mut client = connect(&server);
    for _ in 0..2 {
        for byte in "POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nping".chars() {
            client.send(byte.to_string());
        }
        assert_eq!(client.reply().text(), "127.0.0.1 sent ping");
    }
}
