use crate::LONG;
use crate::message::Reply;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::Duration;

/// A connection to a server on 127.0.0.1. Bytes after a reply stay for the
/// next one, so requests may be sent ahead.
pub struct Client(BufReader<TcpStream>);

impl Client {
    pub fn connect(port: u16) -> Self {
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.set_read_timeout(Some(LONG)).unwrap();
        Self(BufReader::new(stream))
    }

    pub fn send(&mut self, bytes: impl AsRef<[u8]>) {
        self.0.get_mut().write_all(bytes.as_ref()).unwrap();
    }

    /// Sends a request with `Content-Length` when it has a body. `headers` are
    /// whole lines.
    pub fn request(&mut self, method: &str, path: &str, headers: &str, body: &str) {
        let length = match body.len() {
            0 => String::new(),
            length => format!("Content-Length: {length}\r\n"),
        };
        self.send(format!("{method} {path} HTTP/1.1\r\nHost: t\r\n{headers}{length}\r\n{body}"));
    }

    /// The next reply.
    pub fn reply(&mut self) -> Reply {
        Reply::read(&mut self.0, false).unwrap().expect("a reply before the connection closed")
    }

    /// The next reply, of a HEAD request.
    pub fn reply_to_head(&mut self) -> Reply {
        Reply::read(&mut self.0, true).unwrap().expect("a reply before the connection closed")
    }

    /// Sends GET `path` and returns its reply.
    pub fn get(&mut self, path: &str) -> Reply {
        self.request("GET", path, "", "");
        self.reply()
    }

    /// Sends POST `path` and returns its reply.
    pub fn post(&mut self, path: &str, body: &str) -> Reply {
        self.request("POST", path, "", body);
        self.reply()
    }

    /// Everything up to and including `marker`, with the framing.
    pub fn read_until(&mut self, marker: &str) -> String {
        let (mut read, last) = (Vec::new(), *marker.as_bytes().last().unwrap());
        while !read.ends_with(marker.as_bytes()) {
            let count = self.0.read_until(last, &mut read).unwrap();
            assert!(count > 0, "closed before {marker:?}: {}", String::from_utf8_lossy(&read));
        }
        String::from_utf8(read).unwrap()
    }

    /// Everything until the server closes the connection, which must happen
    /// within `limit`.
    pub fn rest(&mut self, limit: Duration) -> String {
        self.0.get_ref().set_read_timeout(Some(limit)).unwrap();
        let mut rest = Vec::new();
        if let Err(error) = self.0.read_to_end(&mut rest) {
            assert_eq!(error.kind(), ErrorKind::ConnectionReset, "still open after {limit:?}");
        }
        self.0.get_ref().set_read_timeout(Some(LONG)).unwrap();
        String::from_utf8(rest).unwrap()
    }

    /// Ends what the client sends; replies still arrive.
    pub fn finish(&self) {
        self.0.get_ref().shutdown(Shutdown::Write).unwrap();
    }
}

/// The data of each server-sent event in `body`, `[DONE]` included; comments
/// such as pings are left out.
pub fn events(body: &str) -> Vec<String> {
    let data = |event: &str| {
        let lines: Vec<_> = event
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|line| line.strip_prefix(' ').unwrap_or(line))
            .collect();
        (!lines.is_empty()).then(|| lines.join("\n"))
    };
    body.split("\n\n").filter_map(data).collect()
}
