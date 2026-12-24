//! How the server sends bodies made while they are sent, with routes that only
//! these tests have.

use crate::app::{Call, Entry, Methods};
use crate::host::{Host, Raised};
use crate::reply::{Answered, Ended, Stream, Write};
use crate::tests::{Server, read};
use std::time::Duration;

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

const ROUTES: &[Entry] = &[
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
                    let started = std::time::Instant::now();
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
