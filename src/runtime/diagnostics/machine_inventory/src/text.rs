//! The JSON the report embeds: objects of two spaces per level, as readers of
//! `gufo diagnose --json` have always got them.

pub(crate) struct Json {
    out: Vec<u8>,
    level: usize,
    /// An object is open and has no member yet.
    empty: bool,
}

/// `text` with the escapes JSON needs for quotes, backslashes, line ends and
/// tabs. Other control characters do not occur in what is reported.
fn escape(out: &mut Vec<u8>, text: &[u8]) {
    for &byte in text {
        match byte {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => out.push(byte),
        }
    }
}

impl Json {
    pub(crate) fn new() -> Self {
        Self::nested(0)
    }

    /// An object that stands `level` levels deep.
    pub(crate) fn nested(level: usize) -> Self {
        Self { out: b"{".to_vec(), level: level + 1, empty: true }
    }

    fn key(&mut self, name: &[u8]) {
        if !self.empty {
            self.out.push(b',');
        }
        self.empty = false;
        self.out.push(b'\n');
        self.out.resize(self.out.len() + 2 * self.level, b' ');
        self.out.push(b'"');
        self.out.extend_from_slice(name);
        self.out.extend_from_slice(b"\": ");
    }

    pub(crate) fn text(&mut self, name: &str, value: impl AsRef<[u8]>) {
        self.key(name.as_bytes());
        self.out.push(b'"');
        escape(&mut self.out, value.as_ref());
        self.out.push(b'"');
    }

    /// A number or a boolean.
    pub(crate) fn value(&mut self, name: &str, value: impl std::fmt::Display) {
        self.key(name.as_bytes());
        self.out.extend_from_slice(value.to_string().as_bytes());
    }

    /// JSON that is written already.
    pub(crate) fn raw(&mut self, name: &str, value: &[u8]) {
        self.key(name.as_bytes());
        self.out.extend_from_slice(value);
    }

    pub(crate) fn open(&mut self, name: &[u8]) {
        self.key(name);
        self.out.push(b'{');
        self.level += 1;
        self.empty = true;
    }

    pub(crate) fn close(&mut self) {
        self.level -= 1;
        if !self.empty {
            self.out.push(b'\n');
            self.out.resize(self.out.len() + 2 * self.level, b' ');
        }
        self.out.push(b'}');
        self.empty = false;
    }

    /// The object without a line end after it.
    pub(crate) fn finish_bare(mut self) -> Vec<u8> {
        self.close();
        self.out
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        let mut out = self.finish_bare();
        out.push(b'\n');
        out
    }
}
