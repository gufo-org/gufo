use crate::env::{self, Vars};
use crate::{Client, Server, TempDir, events, reply};
use std::io::Write;
use std::net::Shutdown;
use std::time::Duration;

#[test]
fn a_directory_is_new_and_goes_away() {
    let (one, two) = (TempDir::new("same"), TempDir::new("same"));
    let file = one.write("a/b", "text");
    assert!(file.starts_with(&*one) && !file.starts_with(&*two));
    let path = one.to_path_buf();
    drop(one);
    assert!(!path.exists() && two.exists());
}

/// The doubled name does on every system what two spellings do on Windows.
#[test]
fn a_value_wins_over_removals_of_its_variable() {
    const NAME: &str = "GUFO_TESTING_VARS";
    let read = || std::env::var(NAME).ok();
    let first = Some("first".to_owned());
    {
        let _lock = env::lock();
        env::set(NAME, Some("first".as_ref()));
    }
    for other in [NAME, "gufo_testing_vars"] {
        for vars in [[(NAME, Some("a")), (other, None)], [(other, None), (NAME, Some("a"))]] {
            let set = Vars::set(&vars);
            assert_eq!(read().as_deref(), Some("a"), "{vars:?}");
            drop(set);
            assert_eq!(read(), first, "{vars:?}");
        }
    }
    let set = Vars::set(&[(NAME, Some("a")), (NAME, Some("b"))]);
    assert_eq!(read().as_deref(), Some("b"));
    drop(set);
    assert_eq!(read(), first);
    let _lock = env::lock();
    env::set(NAME, None);
}

#[test]
fn a_server_keeps_its_requests() {
    let server = Server::new(|request| reply(201, &[("X-Path", request.path())], &request.body));
    let mut client = Client::connect(server.port);
    client.request("POST", "/a?b=c", "X-One: 1\r\n", "body");
    let answer = client.reply();
    assert_eq!((answer.status, answer.header("x-path"), answer.text()), (201, Some("/a"), "body"));
    assert_eq!(client.rest(crate::LONG), "");
    let [request] = &server.take_requests()[..] else { panic!("one request") };
    assert_eq!((&*request.method, &*request.target), ("POST", "/a?b=c"));
    assert_eq!((request.header("x-one"), &*request.body), (Some("1"), &b"body"[..]));
    assert!(server.take_requests().is_empty());
}

#[test]
fn a_proxy_forwards_and_keeps_what_it_was_asked() {
    let (origin, proxy) = (Server::new(|_| reply(200, &[], "origin")), Server::proxy());
    let mut client = Client::connect(proxy.port);
    client.send(format!("GET http://any.invalid:{}/x HTTP/1.1\r\nA: b\r\n\r\n", origin.port));
    assert_eq!(client.reply().text(), "origin");
    let mut client = Client::connect(proxy.port);
    client.send(format!("CONNECT any.invalid:{} HTTP/1.1\r\n\r\n", origin.port));
    assert!(client.read_until("\r\n\r\n").starts_with("HTTP/1.1 200 "));
    assert_eq!(client.get("/y").text(), "origin");
    let targets: Vec<_> = origin.take_requests().into_iter().map(|got| got.target).collect();
    assert_eq!(targets, ["/x", "/y"]);
    assert_eq!(proxy.take_requests().len(), 2);
}

#[test]
fn replies_are_read_one_by_one() {
    let server = Server::raw(|mut stream| {
        stream.write_all(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n\
              HTTP/1.1 404 No\r\nContent-Length: 9\r\n\r\n\
              HTTP/1.0 200 OK\r\n\r\nto the end",
        )?;
        stream.shutdown(Shutdown::Write)
    });
    let mut client = Client::connect(server.port);
    assert_eq!(client.reply().text(), "abcde");
    assert_eq!(client.reply_to_head().status, 404);
    assert_eq!(client.reply().text(), "to the end");
}

#[test]
#[should_panic(expected = "still open")]
fn a_connection_that_stays_open_fails_the_test() {
    let server = Server::raw(|stream| {
        std::thread::sleep(Duration::from_secs(1));
        drop(stream);
        Ok(())
    });
    Client::connect(server.port).rest(Duration::from_millis(50));
}

#[test]
fn events_are_split_and_pings_left_out() {
    let body = ": ping\n\nevent: a\ndata: {\"x\":1}\n\ndata:two\ndata: lines\n\ndata: [DONE]\n\n";
    assert_eq!(events(body), ["{\"x\":1}", "two\nlines", "[DONE]"]);
}
