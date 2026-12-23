//! Writes JSON as C++ `json::Value::dump` does, straight into bytes: C++
//! passes text that is not UTF-8 through unchanged, which `gufo_json::Value`
//! cannot hold.

use gufo_json::{Number, Numbers, Value};

#[derive(Default)]
pub struct Json {
    out: Vec<u8>,
}

impl Json {
    fn separate(&mut self) {
        if !matches!(self.out.last(), None | Some(b'{' | b'[' | b':')) {
            self.out.push(b',');
        }
    }

    pub fn object(&mut self, members: impl FnOnce(&mut Self)) -> &mut Self {
        self.separate();
        self.out.push(b'{');
        members(self);
        self.out.push(b'}');
        self
    }

    pub fn array(&mut self, items: impl FnOnce(&mut Self)) -> &mut Self {
        self.separate();
        self.out.push(b'[');
        items(self);
        self.out.push(b']');
        self
    }

    /// Starts a member; its value follows.
    pub fn key(&mut self, key: &str) -> &mut Self {
        self.string(key.as_bytes());
        self.out.push(b':');
        self
    }

    pub fn string(&mut self, text: &[u8]) -> &mut Self {
        self.separate();
        self.out.push(b'"');
        let mut rest = text;
        while let Some(at) =
            rest.iter().position(|&byte| byte < 0x20 || matches!(byte, b'"' | b'\\'))
        {
            self.out.extend_from_slice(&rest[..at]);
            match rest[at] {
                b'"' => self.out.extend_from_slice(b"\\\""),
                b'\\' => self.out.extend_from_slice(b"\\\\"),
                0x08 => self.out.extend_from_slice(b"\\b"),
                0x0c => self.out.extend_from_slice(b"\\f"),
                b'\n' => self.out.extend_from_slice(b"\\n"),
                b'\r' => self.out.extend_from_slice(b"\\r"),
                b'\t' => self.out.extend_from_slice(b"\\t"),
                byte => self.out.extend_from_slice(format!("\\u{byte:04x}").as_bytes()),
            }
            rest = &rest[at + 1..];
        }
        self.out.extend_from_slice(rest);
        self.out.push(b'"');
        self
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
        self.raw(value.to_string().as_bytes())
    }

    /// A C++ `float`, which takes fewer digits than a double.
    pub fn float(&mut self, value: f32) -> &mut Self {
        self.separate();
        if !value.is_finite() || gufo_json::single(value, &mut self.out).is_err() {
            self.out.extend_from_slice(b"null");
        }
        self
    }

    pub fn floats(&mut self, values: &[f32]) -> &mut Self {
        // Most take 11 or 12 characters and a comma.
        self.out.reserve(values.len() * 13);
        self.array(|list| {
            for &value in values {
                list.float(value);
            }
        })
    }

    /// Little-endian IEEE-754 binary32 as a base64 string, `OpenAI`'s format.
    pub fn base64(&mut self, values: &[f32]) -> &mut Self {
        let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.separate();
        self.out.push(b'"');
        let start = self.out.len();
        self.out.resize(start + gufo_base64::encoded_len(bytes.len()).unwrap_or(0), 0);
        gufo_base64::encode(&bytes, &mut self.out[start..]);
        self.out.push(b'"');
        self
    }

    /// Starts an object that `close` ends.
    pub fn open(&mut self) -> &mut Self {
        self.separate();
        self.out.push(b'{');
        self
    }

    pub fn close(&mut self) {
        self.out.push(b'}');
    }

    /// Appends a value that is JSON already.
    pub fn raw(&mut self, json: &[u8]) -> &mut Self {
        self.separate();
        self.out.extend_from_slice(json);
        self
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.out
    }
}

/// An object's bytes.
pub fn object(members: impl FnOnce(&mut Json)) -> Vec<u8> {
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
        assert_eq!(json.into_bytes(), shared.into_bytes());
    }

    #[test]
    fn nesting_and_bytes_that_are_not_utf8() {
        let json = object(|o| {
            o.key("a").array(|a| {
                a.number(1.0).number(-0.5).bool(true).array(|_| {}).object(|_| {});
            });
            o.key("b").string(b"\xff,");
            o.key("c").string(b"").key("d").count(3);
        });
        assert_eq!(json, b"{\"a\":[1,-0.5,true,[],{}],\"b\":\"\xff,\",\"c\":\"\",\"d\":3}");
    }
}
