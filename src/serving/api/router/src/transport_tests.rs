//! How the server sends bodies made while they are sent, with routes that only
//! these tests have.

use crate::app::{Call, Entry, Methods};
use crate::host::{Host, Raised};
use crate::reply::{Answered, Ended, Stream, Write};
use crate::socket::upgrade;
use crate::tests::{Server, read};
use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

type Reply<'a> = Result<Answered<'a>, Raised>;

fn plain<'a>(
    run: impl FnOnce(&mut Write<'_>) -> Result<Ended, crate::reply::Broken> + 'a,
) -> Reply<'a> {
    let stream = Stream { events: false, defer: false, run: Box::new(run) };
    Ok(Answered { headers: Vec::new(), ..stream.answer() })
}

fn events<'a>(
    defer: bool,
    run: impl FnOnce(&mut Write<'_>) -> Result<Ended, crate::reply::Broken> + 'a,
) -> Reply<'a> {
    Ok(Stream { events: true, defer, run: Box::new(run) }.answer())
}

/// Two pieces around an empty one; a body makes it fail, "reported" after
/// telling the client.
fn stream<'a>(_: &'a Host, call: &'a Call<'a>) -> Reply<'a> {
    plain(|write| {
        write(b"a\0b");
        write(b"");
        write(b"end");
        Ok(Ended {
            error_code: (!call.body.is_empty()).then(|| "injected".into()),
            error_sent: call.body == b"reported",
            ..Ended::default()
        })
    })
}

fn stream_error<'a>(_: &'a Host, _: &'a Call<'a>) -> Reply<'a> {
    plain(|write| {
        write(b"first chunk");
        Err(Raised(b"injected stream failure".to_vec()).into())
    })
}

fn idle<'a>(_: &'a Host, _: &'a Call<'a>) -> Reply<'a> {
    events(false, |write| {
        write(b"data: first\n\n");
        std::thread::sleep(Duration::from_millis(90));
        write(b"data: last\n\n");
        write(b"data: [DONE]\n\n");
        Ok(Ended::default())
    })
}

fn finish<'a>(_: &'a Host, call: &'a Call<'a>) -> Reply<'a> {
    events(false, |write| {
        write(b"data: first\n\n");
        if !call.body.is_empty() {
            return Err(Raised(b"injected SSE failure".to_vec()).into());
        }
        write(b"data: [DONE]\n\n");
        Ok(Ended::default())
    })
}

fn early_failure<'a>(_: &'a Host, _: &'a Call<'a>) -> Reply<'a> {
    events(true, |_| {
        std::thread::sleep(Duration::from_millis(30));
        Err(Raised(b"early generation failure".to_vec()).into())
    })
}

/// Sends ten frames to a client that only listens, for longer than an idle
/// connection may stay.
fn socket_stream<'a>(_: &'a Host, call: &'a Call<'a>) -> Reply<'a> {
    upgrade(call, |socket| {
        for _ in 0..10 {
            assert!(socket.send_binary(b"audio") && !socket.is_closed());
            std::thread::sleep(Duration::from_millis(30));
        }
        socket.close(1000);
        Ok(())
    })
}

fn socket_echo<'a>(_: &'a Host, call: &'a Call<'a>) -> Reply<'a> {
    upgrade(call, |socket| {
        while let Some(text) = socket.receive().filter(|text| text != b"bye") {
            assert!(socket.send_text(&text));
        }
        Ok(())
    })
}

static WRITTEN: AtomicBool = AtomicBool::new(false);

/// More than the sockets hold, so a client that reads nothing blocks it.
fn blocked<'a>(_: &'a Host, _: &'a Call<'a>) -> Reply<'a> {
    events(false, |write| {
        write(&vec![b'x'; 32 << 20]);
        WRITTEN.store(true, Ordering::SeqCst);
        Ok(Ended::default())
    })
}

const ROUTES: &[Entry] = &[
    (&["/blocked"], Methods::Post, blocked),
    (&["/ws-stream"], Methods::Get, socket_stream),
    (&["/ws-echo"], Methods::Get, socket_echo),
    (&["/stream"], Methods::Post, stream),
    (&["/stream-error"], Methods::Post, stream_error),
    (&["/sse-idle"], Methods::Post, idle),
    (&["/sse-finish"], Methods::Post, finish),
    (&["/early-failure"], Methods::Post, early_failure),
];

/// A server that sends a ping after `heartbeat_ms` of silence, if not 0.
fn server(heartbeat_ms: u32) -> Server {
    Server::open(None, ROUTES, |config| {
        config.max_connections = 16;
        config.sse_heartbeat_interval_ms = heartbeat_ms.into();
    })
}

fn post(server: &Server, path: &str, version: &str, body: &str) -> (String, String) {
    let length = body.len();
    let reply = read(server.send(&format!(
        "POST {path} HTTP/{version}\r\nHost: t\r\nConnection: close\r\n\
         Content-Length: {length}\r\n\r\n{body}"
    )));
    let (head, body) = reply.split_once("\r\n\r\n").unwrap();
    (head.to_owned(), body.to_owned())
}

#[test]
fn a_stream_is_sent_in_chunks_and_cut_when_it_fails() {
    let server = server(1000);
    for (request, end) in [("", "0\r\n\r\n"), ("fail", ""), ("reported", "0\r\n\r\n")] {
        let (head, body) = post(&server, "/stream", "1.1", request);
        assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
        assert!(head.contains("Transfer-Encoding: chunked"), "{head}");
        assert_eq!(body, format!("3\r\na\0b\r\n3\r\nend\r\n{end}"));
    }
    let (_, body) = post(&server, "/stream-error", "1.1", "");
    assert_eq!(body.to_lowercase(), "b\r\nfirst chunk\r\n");
    // A client of HTTP/1.0 reads until the connection closes.
    let (head, body) = post(&server, "/stream", "1.0", "");
    assert!(!head.contains("Transfer-Encoding:"), "{head}");
    assert_eq!(body, "a\0bend");
}

#[test]
fn silent_events_are_kept_alive_with_pings() {
    let server = server(20);
    let (head, body) = post(&server, "/sse-idle", "1.1", "");
    assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
    let (first, rest) = body.split_once("data: first\n\n").unwrap();
    let (pings, end) = rest.split_once("data: last\n\n").unwrap();
    assert!(!first.contains(": ping"), "{body}");
    assert!(pings.matches(": ping\n\n").count() >= 2, "{body}");
    assert!(end.contains("data: [DONE]\n\n") && end.ends_with("0\r\n\r\n"), "{body}");

    let (head, body) = post(&server, "/sse-idle", "1.0", "");
    assert!(!head.contains("Transfer-Encoding:"), "{head}");
    assert!(body.contains(": ping\n\n") && body.ends_with("data: [DONE]\n\n"), "{body}");

    let (_, body) = post(&self::server(0), "/sse-idle", "1.1", "");
    assert!(!body.contains(": ping"), "{body}");
}

#[test]
fn a_deferred_stream_that_fails_first_answers_500() {
    let (head, body) = post(&server(5), "/early-failure", "1.1", "");
    assert!(head.starts_with("HTTP/1.1 500 "), "{head}");
    assert!(!body.contains(": ping"), "{body}");
}

/// The end of a stream must not wait for the next ping, 30 seconds away.
#[test]
fn streams_end_without_waiting_for_a_ping() {
    let server = server(30_000);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for request in 0..16 {
                    let fail = request % 2 != 0;
                    let started = Instant::now();
                    let (head, body) =
                        post(&server, "/sse-finish", "1.1", if fail { "fail" } else { "" });
                    assert!(started.elapsed() < Duration::from_secs(3));
                    assert!(head.starts_with("HTTP/1.1 200 "), "{head}");
                    assert!(body.contains("data: first\n\n") && !body.contains(": ping"));
                    assert_eq!(body.ends_with("0\r\n\r\n"), !fail, "{body}");
                    assert_eq!(body.contains("data: [DONE]\n\n"), !fail, "{body}");
                }
            });
        }
    });
}

/// Upgrades a connection; the reply's head is read off it.
fn open_socket(server: &Server, path: &str) -> TcpStream {
    let mut stream = server.send(&format!(
        "GET {path} HTTP/1.1\r\nHost: t\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\
         Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    ));
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).unwrap();
    assert!(head.starts_with("HTTP/1.1 101 "), "{head}");
    assert!(head.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="), "{head}");
    stream
}

/// The opcode and payload of a short frame.
fn frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut head = [0; 2];
    stream.read_exact(&mut head).unwrap();
    assert!(head[0] & 0x80 != 0 && head[1] < 126, "{head:?}");
    let mut payload = vec![0; head[1].into()];
    stream.read_exact(&mut payload).unwrap();
    (head[0] & 0x0f, payload)
}

/// Sends a text frame, with a mask that changes nothing.
fn send_text(stream: &mut TcpStream, text: &str) {
    let mut frame = vec![0x81, 0x80 | u8::try_from(text.len()).unwrap(), 0, 0, 0, 0];
    frame.extend_from_slice(text.as_bytes());
    stream.write_all(&frame).unwrap();
}

const CLOSE: u8 = 8;

#[test]
fn a_client_that_only_listens_is_not_idle() {
    let server = server(1000);
    let mut client = open_socket(&server, "/ws-stream");
    for _ in 0..10 {
        assert_eq!(frame(&mut client), (2, b"audio".to_vec()));
    }
    assert_eq!(frame(&mut client).0, CLOSE);
}

/// Open sockets count toward the connection limit like any request.
#[test]
fn a_socket_holds_its_connection_until_it_ends() {
    let server = Server::open(None, ROUTES, |config| config.max_connections = 1);
    let mut client = open_socket(&server, "/ws-echo");
    send_text(&mut client, "ping");
    assert_eq!(frame(&mut client), (1, b"ping".to_vec()));
    assert!(read(server.get("/nowhere")).starts_with("HTTP/1.1 503 "));
    send_text(&mut client, "bye");
    assert_eq!(frame(&mut client).0, CLOSE);
    drop(client);
    assert_eq!(server.status_when_free("/nowhere"), 404);
}

/// No request ends that could report the loss: the listener has to see it.
#[test]
fn a_lost_device_is_noticed_while_a_client_reads_nothing() {
    let server = server(0);
    let _client = server.send("POST /blocked HTTP/1.1\r\nHost: t\r\nContent-Length: 0\r\n\r\n");
    std::thread::sleep(Duration::from_millis(100));
    server.gate.lost.store(true, Ordering::SeqCst);
    let started = Instant::now();
    while server.gate.told.load(Ordering::SeqCst) == 0 {
        assert!(started.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(!WRITTEN.load(Ordering::SeqCst));
}

/// Kept alive, the client would wait for the rest of the cut body.
#[test]
fn a_cut_stream_closes_a_connection_that_is_kept_alive() {
    let server = Server::open(None, ROUTES, |config| config.keep_alive_idle_timeout_ms = 30_000);
    let started = Instant::now();
    let reply = read(server.send("POST /stream HTTP/1.1\r\nHost: t\r\nContent-Length: 1\r\n\r\nx"));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(reply.starts_with("HTTP/1.1 200 ") && reply.ends_with("3\r\nend\r\n"), "{reply}");
}
