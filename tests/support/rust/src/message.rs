//! HTTP/1.1 messages as the other side sent them.

use std::io::{self, BufRead, Read};

/// Names and values, in the order they came.
pub type Headers = Vec<(String, String)>;

/// A header's value by its name in any case.
fn find<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(key, _)| key.eq_ignore_ascii_case(name)).map(|(_, value)| &**value)
}

/// The first line and the headers; `None` when the peer closed before them.
fn head(from: &mut impl BufRead) -> io::Result<Option<(String, Headers)>> {
    let mut lines = Vec::new();
    loop {
        let mut line = Vec::new();
        from.read_until(b'\n', &mut line)?;
        let Some(line) = line.strip_suffix(b"\r\n") else {
            return if line.is_empty() && lines.is_empty() {
                Ok(None)
            } else {
                Err(io::ErrorKind::UnexpectedEof.into())
            };
        };
        if line.is_empty() {
            break;
        }
        lines.push(String::from_utf8_lossy(line).into_owned());
    }
    let mut lines = lines.into_iter();
    let first = lines.next().unwrap_or_default();
    let split = |line: String| {
        let (name, value) = line.split_once(':').unwrap_or((&line, ""));
        (name.trim().to_owned(), value.trim().to_owned())
    };
    Ok(Some((first, lines.map(split).collect())))
}

fn exactly(from: &mut impl Read, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    from.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// A request a `Server` got.
#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    /// As in the request line: with the query, and absolute at a proxy.
    pub target: String,
    pub version: String,
    pub headers: Headers,
    /// As long as `Content-Length` says.
    pub body: Vec<u8>,
}

impl Request {
    pub(crate) fn read(from: &mut impl BufRead) -> io::Result<Option<Self>> {
        let Some((line, headers)) = head(from)? else { return Ok(None) };
        let mut words = line.splitn(3, ' ').map(str::to_owned);
        let mut word = || words.next().unwrap_or_default();
        let (method, target, version) = (word(), word(), word());
        let length = find(&headers, "content-length").map_or(0, |value| value.parse().unwrap());
        let body = exactly(from, length)?;
        Ok(Some(Self { method, target, version, headers, body }))
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        find(&self.headers, name)
    }

    /// The target without its query.
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or_default()
    }
}

/// A reply a `Client` got.
#[derive(Debug, Clone)]
pub struct Reply {
    pub status: u16,
    pub headers: Headers,
    /// Without the framing of its chunks.
    pub body: Vec<u8>,
}

impl Reply {
    /// `bodiless` for the reply to a HEAD request.
    pub(crate) fn read(from: &mut impl BufRead, bodiless: bool) -> io::Result<Option<Self>> {
        let Some((line, headers)) = head(from)? else { return Ok(None) };
        let status = line.split(' ').nth(1).and_then(|status| status.parse().ok());
        let status = status.unwrap_or_else(|| panic!("no status in {line:?}"));
        let mut body = Vec::new();
        if bodiless {
        } else if find(&headers, "transfer-encoding").is_some() {
            while let Some(chunk) = chunk(from)? {
                body.extend(chunk);
            }
        } else if let Some(length) = find(&headers, "content-length") {
            body = exactly(from, length.parse().unwrap())?;
        } else if status != 101 {
            from.read_to_end(&mut body)?;
        }
        Ok(Some(Self { status, headers, body }))
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        find(&self.headers, name)
    }

    pub fn text(&self) -> &str {
        std::str::from_utf8(&self.body).unwrap()
    }
}

/// The next chunk of a body; `None` after the last.
fn chunk(from: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut size = String::new();
    from.read_line(&mut size)?;
    let size = usize::from_str_radix(size.trim_end(), 16)
        .map_err(|_| io::Error::from(io::ErrorKind::UnexpectedEof))?;
    let bytes = exactly(from, size)?;
    let end = exactly(from, 2)?;
    assert_eq!(end, b"\r\n", "the end of a chunk");
    Ok((size > 0).then_some(bytes))
}

/// The bytes of a reply with `Content-Length`, which closes its connection.
pub fn reply(status: u16, headers: &[(&str, &str)], body: impl AsRef<[u8]>) -> Vec<u8> {
    let body = body.as_ref();
    let mut head = format!("HTTP/1.1 {status} X\r\n");
    for (name, value) in headers {
        head += &format!("{name}: {value}\r\n");
    }
    head += &format!("Connection: close\r\nContent-Length: {}\r\n\r\n", body.len());
    [head.as_bytes(), body].concat()
}
