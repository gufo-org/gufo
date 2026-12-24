//! Writes JSON as C++ `json::Value::dump` does, straight into bytes: C++
//! passes text that is not UTF-8 through unchanged, which `gufo_json::Value`
//! cannot hold.

use crate::host::Raised;
use crate::memory::no_memory;
use gufo_json::{Number, Numbers, Value};

/// The text grows only as memory allows. After a refused allocation it is
/// incomplete, and `into_bytes` raises.
#[derive(Default)]
pub struct Json {
    out: Vec<u8>,
    refused: bool,
}

impl Json {
    /// Continues the unfinished JSON `start`, with room for `bytes` more.
    pub fn after(start: &[u8], bytes: usize) -> Self {
        let mut json = Self::default();
        json.reserve(start.len() + bytes).put(start);
        json
    }

    /// Makes room for `bytes` more, which spares growing in steps.
    pub fn reserve(&mut self, bytes: usize) -> &mut Self {
        self.refused |= self.out.try_reserve(bytes).is_err();
        self
    }

    fn put(&mut self, bytes: &[u8]) {
        if self.out.try_reserve(bytes.len()).is_ok() {
            self.out.extend_from_slice(bytes);
        } else {
            self.refused = true;
        }
    }

    fn separate(&mut self) {
        if !matches!(self.out.last(), None | Some(b'{' | b'[' | b':')) {
            self.put(b",");
        }
    }

    pub fn object(&mut self, members: impl FnOnce(&mut Self)) -> &mut Self {
        self.open();
        members(self);
        self.close();
        self
    }

    pub fn array(&mut self, items: impl FnOnce(&mut Self)) -> &mut Self {
        self.separate();
        self.put(b"[");
        items(self);
        self.put(b"]");
        self
    }

    /// Starts a member; its value follows. `key` needs no escapes.
    pub fn key(&mut self, key: &str) -> &mut Self {
        debug_assert!(key.bytes().all(|byte| byte >= 0x20 && !matches!(byte, b'"' | b'\\')));
        self.reserve(key.len() + 4);
        self.separate();
        self.put(b"\"");
        self.put(key.as_bytes());
        self.put(b"\":");
        self
    }

    /// `key` for a name that needs escapes.
    pub fn text_key(&mut self, key: &[u8]) -> &mut Self {
        self.string(key);
        self.put(b":");
        self
    }

    pub fn string(&mut self, text: &[u8]) -> &mut Self {
        self.strings(std::iter::once(text))
    }

    /// One string of the `parts`, joined.
    pub fn strings<'a>(&mut self, parts: impl Iterator<Item = &'a [u8]>) -> &mut Self {
        self.separate();
        self.put(b"\"");
        for part in parts {
            self.escape(part);
        }
        self.put(b"\"");
        self
    }

    fn escape(&mut self, text: &[u8]) {
        let mut rest = text;
        while let Some(at) =
            rest.iter().position(|&byte| byte < 0x20 || matches!(byte, b'"' | b'\\'))
        {
            self.put(&rest[..at]);
            match rest[at] {
                b'"' => self.put(b"\\\""),
                b'\\' => self.put(b"\\\\"),
                0x08 => self.put(b"\\b"),
                0x0c => self.put(b"\\f"),
                b'\n' => self.put(b"\\n"),
                b'\r' => self.put(b"\\r"),
                b'\t' => self.put(b"\\t"),
                byte => self.put(format!("\\u{byte:04x}").as_bytes()),
            }
            rest = &rest[at + 1..];
        }
        self.put(rest);
    }

    pub fn bool(&mut self, value: bool) -> &mut Self {
        self.raw(if value { b"true" } else { b"false" })
    }

    /// `value` is a double in C++ too. One that is not finite has no JSON
    /// form: C++ refuses it, and `null` stands in here.
    pub fn number(&mut self, value: f64) -> &mut Self {
        let text = Number::new(value)
            .and_then(|number| gufo_json::dump(&Value::Number(number), Numbers::Canonical).ok());
        self.raw(text.as_deref().unwrap_or("null").as_bytes())
    }

    pub fn count(&mut self, value: usize) -> &mut Self {
        let mut digits = [0; 20];
        let (mut start, mut rest) = (digits.len(), value);
        loop {
            start -= 1;
            #[allow(clippy::cast_possible_truncation)]
            {
                digits[start] = b'0' + (rest % 10) as u8;
            }
            rest /= 10;
            if rest == 0 {
                break;
            }
        }
        self.raw(&digits[start..])
    }

    /// A C++ `float`, which takes fewer digits than a double.
    pub fn float(&mut self, value: f32) -> &mut Self {
        self.separate();
        if value.is_finite() {
            self.refused |= gufo_json::single(value, &mut self.out).is_err();
        } else {
            self.put(b"null");
        }
        self
    }

    pub fn floats(&mut self, values: impl ExactSizeIterator<Item = f32>) -> &mut Self {
        // Most take 11 or 12 characters and a comma.
        self.reserve(values.len().saturating_mul(13));
        self.array(|list| {
            for value in values {
                list.float(value);
            }
        })
    }

    /// Opens a string and adds zeros for `len` bytes in base64; returns where
    /// they start, or nothing when memory is refused.
    fn base64_space(&mut self, len: usize) -> Option<usize> {
        self.separate();
        self.put(b"\"");
        let encoded = gufo_base64::encoded_len(len)?;
        self.reserve(encoded);
        if self.refused {
            return None;
        }
        let at = self.out.len();
        // Within the space reserved above.
        self.out.resize(at + encoded, 0);
        Some(at)
    }

    /// Little-endian IEEE-754 binary32 as a base64 string, `OpenAI`'s format.
    pub fn base64(&mut self, mut values: impl ExactSizeIterator<Item = f32>) -> &mut Self {
        let Some(mut at) = values.len().checked_mul(4).and_then(|len| self.base64_space(len))
        else {
            self.refused = true;
            return self;
        };
        // A multiple of 3 bytes, so only the last piece is padded.
        let mut bytes = [0; 3072];
        // `zip` asks for a slot first, so no value is taken without one.
        loop {
            let mut used = 0;
            for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(&mut values) {
                *slot = value.to_le_bytes();
                used += 4;
            }
            if used == 0 {
                break;
            }
            let end = at + gufo_base64::encoded_len(used).unwrap_or(0);
            gufo_base64::encode(&bytes[..used], &mut self.out[at..end]);
            at = end;
        }
        self.put(b"\"");
        self
    }

    /// Bytes as a base64 string.
    pub fn base64_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        let Some(at) = self.base64_space(bytes.len()) else {
            self.refused = true;
            return self;
        };
        gufo_base64::encode(bytes, &mut self.out[at..]);
        self.put(b"\"");
        self
    }

    /// Starts an object that `close` ends.
    pub fn open(&mut self) -> &mut Self {
        self.separate();
        self.put(b"{");
        self
    }

    /// Opens an object that nothing separates from the text before it.
    pub fn open_first(&mut self) {
        self.put(b"{");
    }

    pub fn close(&mut self) {
        self.put(b"}");
    }

    /// Appends a value that is JSON already.
    pub fn raw(&mut self, json: &[u8]) -> &mut Self {
        self.separate();
        self.put(json);
        self
    }

    pub fn into_bytes(self) -> Result<Vec<u8>, Raised> {
        if self.refused { Err(no_memory()) } else { Ok(self.out) }
    }
}

/// An object's bytes.
pub fn object(members: impl FnOnce(&mut Json)) -> Result<Vec<u8>, Raised> {
    let mut json = Json::default();
    json.object(members);
    json.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_match_the_shared_writer() {
        let text: String = (0u8..=127).map(char::from).chain("é€😀".chars()).collect();
        let mut json = Json::default();
        json.string(text.as_bytes());
        let shared = gufo_json::dump(&Value::String(text), Numbers::Canonical).unwrap();
        assert_eq!(json.into_bytes().unwrap(), shared.into_bytes());
    }

    #[test]
    fn nesting_and_bytes_that_are_not_utf8() {
        let json = object(|o| {
            o.key("a").array(|a| {
                a.number(1.0).number(-0.5).bool(true).array(|_| {}).object(|_| {});
            });
            o.key("b").string(b"\xff,");
            o.key("c").string(b"").key("d").count(3);
        })
        .unwrap();
        assert_eq!(json, b"{\"a\":[1,-0.5,true,[],{}],\"b\":\"\xff,\",\"c\":\"\",\"d\":3}");
    }

    #[test]
    fn counts_and_joined_strings() {
        let mut json = Json::default();
        json.array(|list| {
            for value in [0, 9, 10, 4_294_967_296, usize::MAX] {
                list.count(value);
            }
            list.strings([b"a\"".as_slice(), b"", b"\n"].into_iter());
        });
        let max = usize::MAX;
        let want = format!("[0,9,10,4294967296,{max},\"a\\\"\\n\"]");
        assert_eq!(json.into_bytes().unwrap(), want.as_bytes());
    }

    /// Lengths around the pieces that are encoded at a time.
    #[test]
    fn base64_in_pieces() {
        for len in [0usize, 1, 2, 3, 767, 768, 769, 1536, 2000] {
            #[allow(clippy::cast_precision_loss)]
            let values: Vec<f32> = (0..len).map(|i| i as f32 * 0.37 - 5.0).collect();
            let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            let mut want = vec![0; gufo_base64::encoded_len(bytes.len()).unwrap()];
            gufo_base64::encode(&bytes, &mut want);
            let mut json = Json::default();
            json.base64(values.into_iter());
            let text = json.into_bytes().unwrap();
            assert_eq!(text[1..text.len() - 1], want, "{len} values");
        }
    }
}
