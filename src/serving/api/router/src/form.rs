//! The body of a media request, JSON or `multipart/form-data`, read into one
//! shape, and the checks its fields share.

use crate::host::Raised;
use crate::memory;
use crate::stod::stod;
use gufo_http::multipart::{self, Failure, Field};
use gufo_json::{Limits, Value, ValueError, parse_value};
use std::borrow::Cow;

/// Integers up to 2^53 are exact as a double.
const INTEGER_LIMIT: f64 = 9_007_199_254_740_992.0;

/// Why a request has no result.
#[derive(Debug)]
pub enum Refusal {
    /// An answer before inference, naming the offending field if there is one.
    Request {
        status: u16,
        param: Vec<u8>,
        message: Vec<u8>,
        code: Cow<'static, str>,
    },
    Raised(Raised),
}

impl From<Raised> for Refusal {
    fn from(raised: Raised) -> Self {
        Self::Raised(raised)
    }
}

pub type Checked<T> = Result<T, Refusal>;

/// The text of `parts`, which may repeat a part of the request.
pub fn concat(parts: &[&[u8]]) -> Result<Vec<u8>, Raised> {
    let mut out = Vec::new();
    let len = parts.iter().map(|part| part.len()).sum();
    out.try_reserve_exact(len).map_err(|_| memory::no_memory())?;
    for part in parts {
        out.extend_from_slice(part);
    }
    Ok(out)
}

fn refusal(param: &[u8], message: &[&[u8]], code: &'static str) -> Refusal {
    let request = || -> Result<Refusal, Raised> {
        let (param, message) = (memory::copy(param)?, concat(message)?);
        Ok(Refusal::Request { status: 400, param, message, code: code.into() })
    };
    request().unwrap_or_else(Refusal::Raised)
}

/// Refuses the request with status 400.
pub fn reject<T>(param: &[u8], message: &[&[u8]], code: &'static str) -> Checked<T> {
    Err(refusal(param, message, code))
}

/// Refuses `name` with a message that starts with its name.
pub fn reject_field<T>(name: &str, problem: &str, code: &'static str) -> Checked<T> {
    reject(name.as_bytes(), &[name.as_bytes(), problem.as_bytes()], code)
}

#[derive(Debug)]
enum Entry<'b> {
    Json(Value),
    /// A multipart field without a file name.
    Text(&'b [u8]),
}

/// A field that is present and not null.
enum Present<'f> {
    Json(&'f Value),
    Text(&'f [u8]),
}

#[derive(Debug, Default)]
pub struct Form<'b> {
    fields: Vec<(Vec<u8>, Entry<'b>)>,
    /// Multipart fields with a file name.
    uploads: Vec<(Vec<u8>, &'b [u8])>,
}

/// The type of an option a model declares; `ext::OptionType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionType {
    Boolean,
    Integer,
    Number,
    /// Also `kPath`, which reads the same.
    String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptionValue<'f> {
    Boolean(bool),
    Integer(i64),
    Number(f64),
    String(&'f str),
}

fn json(text: &[u8]) -> Result<Result<Value, &'static str>, Raised> {
    match parse_value(text, Limits::NONE) {
        Ok(value) => Ok(Ok(value)),
        Err(ValueError::Rejected(reason)) => Ok(Err(reason)),
        Err(ValueError::NoMemory) => Err(memory::no_memory()),
        Err(ValueError::TooLarge | ValueError::Internal) => {
            Err(Raised(b"JSON parser failed".to_vec()))
        }
    }
}

fn whole(number: f64) -> Option<i64> {
    // Exact: a whole number of at most 53 bits.
    #[allow(clippy::cast_possible_truncation)]
    (number.trunc() == number && number.abs() <= INTEGER_LIMIT).then_some(number as i64)
}

impl<'b> Form<'b> {
    pub fn read(content_type: &[u8], body: &'b [u8]) -> Checked<Self> {
        if content_type.starts_with(b"application/json") {
            return Self::read_json(body);
        }
        if !content_type.starts_with(b"multipart/form-data") {
            let message = b"Content-Type must be application/json or multipart/form-data";
            return reject(b"", &[message], "invalid_content_type");
        }
        Self::read_multipart(content_type, body)
    }

    fn read_json(body: &[u8]) -> Checked<Self> {
        let value = match json(body)? {
            Ok(value) => value,
            Err(reason) => {
                let message = [&b"invalid JSON: JSON parse error: "[..], reason.as_bytes()];
                return reject(b"", &message, "invalid_json");
            }
        };
        let Some(object) = value.into_object() else {
            return reject(b"", &[b"the request body must be a JSON object"], "invalid_json");
        };
        let mut form = Self::default();
        form.fields.try_reserve_exact(object.len()).map_err(|_| memory::no_memory())?;
        for (name, value) in object {
            form.fields.push((name.into_bytes(), Entry::Json(value)));
        }
        Ok(form)
    }

    fn read_multipart(content_type: &[u8], body: &'b [u8]) -> Checked<Self> {
        let mut form = Self::default();
        let mut refused = None;
        let limits = multipart::Limits { max_fields: 64, unique_names: true };
        let read = multipart::parse(content_type, body, limits, &mut |field| {
            form.take(&field).map_err(|refusal| refused = Some(refusal)).is_ok()
        });
        if let Some(refusal) = refused {
            return Err(refusal);
        }
        let problem: &[u8] = match read {
            Ok(()) => return Ok(form),
            Err(Failure::NoMemory) => return Err(memory::no_memory().into()),
            Err(Failure::Duplicate(name)) => {
                let message = [b"multipart field is repeated: ", &name[..]];
                return reject(&name, &message, "invalid_multipart");
            }
            Err(Failure::Malformed(message)) => message.as_bytes(),
            Err(
                Failure::NotFormData
                | Failure::Boundary
                | Failure::TooManyFields
                | Failure::Stopped,
            ) => b"invalid multipart/form-data body",
        };
        reject(b"", &[problem], "invalid_multipart")
    }

    fn take(&mut self, field: &Field<'_, 'b>) -> Checked<()> {
        let name = memory::copy(field.name)?;
        // `gufo` is JSON whether sent as text or as a file part
        // (`curl -F gufo=@options.json`); an upload would never be read.
        let entry = if field.name == b"gufo" {
            let Ok(value) = json(field.content)? else {
                return reject(b"gufo", &[b"gufo must be a JSON object"], "invalid_type");
            };
            Entry::Json(value)
        } else if field.has_filename {
            self.uploads.try_reserve(1).map_err(|_| memory::no_memory())?;
            self.uploads.push((name, field.content));
            return Ok(());
        } else {
            Entry::Text(field.content)
        };
        self.fields.try_reserve(1).map_err(|_| memory::no_memory())?;
        self.fields.push((name, entry));
        Ok(())
    }

    /// The first field of that name, null included.
    fn field(&self, name: &str) -> Option<&Entry<'b>> {
        self.fields.iter().find(|(key, _)| key == name.as_bytes()).map(|(_, entry)| entry)
    }

    fn upload(&self, name: &str) -> Option<&'b [u8]> {
        self.uploads.iter().find(|(key, _)| key == name.as_bytes()).map(|(_, data)| *data)
    }

    pub fn has(&self, name: &str) -> bool {
        self.field(name).is_some() || self.upload(name).is_some()
    }

    /// Refuses every field outside `allowed`: unknown fields are never
    /// dropped. Fields come before uploads, which are read by name.
    pub fn check_known(&self, allowed: &[&str]) -> Checked<()> {
        let unknown = |name: &&[u8]| !allowed.iter().any(|known| known.as_bytes() == *name);
        let field = self.fields.iter().map(|(name, _)| &name[..]).find(unknown);
        let upload = || self.uploads.iter().map(|(name, _)| &name[..]).filter(unknown).min();
        let Some(name) = field.or_else(upload) else { return Ok(()) };
        let message = [b"unknown parameter '", name, b"' for this route"];
        reject(name, &message, "unknown_parameter")
    }

    /// A field that is neither missing nor null, and no upload.
    fn present(&self, name: &str, problem: &str) -> Checked<Option<Present<'_>>> {
        if self.upload(name).is_some() {
            return reject_field(name, problem, "invalid_type");
        }
        Ok(match self.field(name) {
            None | Some(Entry::Json(Value::Null)) => None,
            Some(Entry::Json(value)) => Some(Present::Json(value)),
            Some(Entry::Text(text)) => Some(Present::Text(text)),
        })
    }

    pub fn string(&self, name: &str) -> Checked<Option<&[u8]>> {
        const PROBLEM: &str = " must be a string";
        match self.present(name, PROBLEM)? {
            None => Ok(None),
            Some(Present::Text(text)) => Ok(Some(text)),
            Some(Present::Json(Value::String(text))) => Ok(Some(text.as_bytes())),
            Some(Present::Json(_)) => reject_field(name, PROBLEM, "invalid_type"),
        }
    }

    pub fn number(&self, name: &str) -> Checked<Option<f64>> {
        const PROBLEM: &str = " must be a number";
        // Multipart text fields carry numbers as text.
        let number = match self.present(name, PROBLEM)? {
            None => return Ok(None),
            Some(Present::Json(Value::Number(number))) => Ok(number.value()),
            Some(Present::Json(Value::String(text))) => stod(text.as_bytes()),
            Some(Present::Text(text)) => stod(text),
            Some(Present::Json(_)) => return reject_field(name, PROBLEM, "invalid_type"),
        };
        match number {
            Err(_) => reject_field(name, PROBLEM, "invalid_type"),
            Ok(number) if !number.is_finite() => {
                reject_field(name, " must be finite", "invalid_value")
            }
            Ok(number) => Ok(Some(number)),
        }
    }

    pub fn integer(&self, name: &str) -> Checked<Option<i64>> {
        let Some(number) = self.number(name)? else { return Ok(None) };
        match whole(number) {
            Some(integer) => Ok(Some(integer)),
            None => reject_field(name, " must be an integer", "invalid_type"),
        }
    }

    pub fn boolean(&self, name: &str) -> Checked<Option<bool>> {
        const PROBLEM: &str = " must be a boolean";
        let text = match self.present(name, PROBLEM)? {
            None => return Ok(None),
            Some(Present::Json(Value::Bool(value))) => return Ok(Some(*value)),
            Some(Present::Json(Value::String(text))) => text.as_bytes(),
            Some(Present::Text(text)) => text,
            Some(Present::Json(_)) => b"",
        };
        match text {
            b"true" => Ok(Some(true)),
            b"false" => Ok(Some(false)),
            _ => reject_field(name, PROBLEM, "invalid_type"),
        }
    }

    /// An upload, or a string holding a base64 data URL.
    pub fn media(&self, name: &str) -> Checked<Option<Cow<'b, [u8]>>> {
        if let Some(upload) = self.upload(name) {
            if upload.is_empty() {
                return reject_field(name, " is empty", "invalid_value");
            }
            return Ok(Some(Cow::Borrowed(upload)));
        }
        let Some(url) = self.string(name)? else { return Ok(None) };
        let comma = url
            .iter()
            .position(|byte| *byte == b',')
            .filter(|comma| url.starts_with(b"data:") && url[..*comma].ends_with(b";base64"));
        let Some(comma) = comma else {
            let problem = " must be a file upload or a base64 data URL";
            return reject_field(name, problem, "invalid_value");
        };
        let text = &url[comma + 1..];
        let capacity = gufo_base64::decoded_capacity(text.len());
        let mut out = Vec::new();
        out.try_reserve_exact(capacity).map_err(|_| memory::no_memory())?;
        out.resize(capacity, 0);
        match gufo_base64::decode(text, false, usize::MAX, &mut out) {
            Ok(len) if len > 0 => {
                out.truncate(len);
                Ok(Some(Cow::Owned(out)))
            }
            _ => reject_field(name, " is not valid base64", "invalid_value"),
        }
    }

    pub fn seed(&self) -> Checked<Option<u64>> {
        let Some(seed) = self.integer("seed")? else { return Ok(None) };
        match u64::try_from(seed) {
            Ok(seed) => Ok(Some(seed)),
            Err(_) => reject_field("seed", " must not be negative", "invalid_value"),
        }
    }

    pub fn steps(&self) -> Checked<Option<i32>> {
        let Some(steps) = self.integer("steps")? else { return Ok(None) };
        match i32::try_from(steps) {
            Ok(steps @ 1..=10_000) => Ok(Some(steps)),
            _ => reject_field("steps", " must be in [1, 10000]", "invalid_value"),
        }
    }

    /// The request options in the `gufo` object, each of a type that the
    /// model declares with `kind`. The parser refuses repeated names.
    pub fn options(
        &self,
        kind: impl Fn(&str) -> Option<OptionType>,
    ) -> Checked<Vec<(&str, OptionValue<'_>)>> {
        let mut options: Vec<(&str, OptionValue<'_>)> = Vec::new();
        // An upload named `gufo` was read as JSON, so this is never text.
        let Some(Entry::Json(value)) = self.field("gufo") else { return Ok(options) };
        let object = match value {
            Value::Null => return Ok(options),
            Value::Object(object) => object,
            _ => return reject(b"gufo", &[b"gufo must be a JSON object"], "invalid_type"),
        };
        options.try_reserve_exact(object.len()).map_err(|_| memory::no_memory())?;
        for (name, value) in object {
            let param = concat(&[b"gufo.", name.as_bytes()])?;
            let Some(kind) = kind(name) else {
                let message = [b"this model does not accept '", &param[..], b"'"];
                return reject(&param, &message, "unsupported_parameter");
            };
            let read = match (kind, value) {
                (OptionType::Boolean, Value::Bool(value)) => Ok(OptionValue::Boolean(*value)),
                (OptionType::Boolean, _) => Err(" must be a boolean"),
                (OptionType::Integer, Value::Number(number)) => {
                    whole(number.value()).map(OptionValue::Integer).ok_or(" must be an integer")
                }
                (OptionType::Integer, _) => Err(" must be an integer"),
                (OptionType::Number, Value::Number(number)) => {
                    Ok(OptionValue::Number(number.value()))
                }
                (OptionType::Number, _) => Err(" must be a number"),
                (OptionType::String, Value::String(text)) => Ok(OptionValue::String(text)),
                (OptionType::String, _) => Err(" must be a string"),
            };
            match read {
                Ok(value) => options.push((name, value)),
                Err(problem) => {
                    return reject(&param, &[&param, problem.as_bytes()], "invalid_type");
                }
            }
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON: &[u8] = b"application/json; charset=utf-8";
    const FORM: &[u8] = b"multipart/form-data; boundary=x";

    fn part(name: &str, file: bool, content: &str) -> String {
        let file = if file { "; filename=\"f\"" } else { "" };
        format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n{content}\r\n")
    }

    fn body(parts: &[(&str, bool, &str)]) -> String {
        let parts: String =
            parts.iter().map(|(name, file, content)| part(name, *file, content)).collect();
        parts + "--x--\r\n"
    }

    /// Param, message and code.
    fn refused<T: std::fmt::Debug>(result: Checked<T>) -> (String, String, Cow<'static, str>) {
        match result.unwrap_err() {
            Refusal::Request { status: 400, param, message, code } => {
                (String::from_utf8(param).unwrap(), String::from_utf8(message).unwrap(), code)
            }
            other => panic!("{other:?}"),
        }
    }

    fn expect<T: std::fmt::Debug>(
        result: Checked<T>,
        param: &str,
        message: &str,
        code: &'static str,
    ) {
        assert_eq!(
            refused(result),
            (param.to_owned(), message.to_owned(), code.into()),
            "{message}"
        );
    }

    #[test]
    fn a_body_is_a_json_object_or_a_form() {
        let content_type = "Content-Type must be application/json or multipart/form-data";
        expect(Form::read(b"text/plain", b"{}"), "", content_type, "invalid_content_type");
        let object = "the request body must be a JSON object";
        expect(Form::read(JSON, b"[]"), "", object, "invalid_json");
        assert!(refused(Form::read(JSON, b"{")).1.starts_with("invalid JSON: JSON parse error: "));
        let malformed = "invalid multipart/form-data body";
        expect(Form::read(b"multipart/form-data", b""), "", malformed, "invalid_multipart");
        let twice = body(&[("a", false, "1"), ("a", true, "2")]);
        let repeated = "multipart field is repeated: a";
        expect(Form::read(FORM, twice.as_bytes()), "a", repeated, "invalid_multipart");
        let options = body(&[("gufo", true, "{")]);
        let message = "gufo must be a JSON object";
        expect(Form::read(FORM, options.as_bytes()), "gufo", message, "invalid_type");
    }

    #[test]
    fn json_and_form_fields_read_alike() {
        let sent = body(&[
            ("n", false, "12"),
            ("x", false, "0x1p-1"),
            ("inf", false, "inf"),
            ("half", false, "1.5"),
            ("empty", false, ""),
            ("yes", false, "true"),
            ("file", true, "bytes"),
            ("none", true, ""),
        ]);
        let json = br#"{"n":12,"x":"0.5","inf":"inf","half":1.5,"empty":"","yes":true,"nil":null,"file":"data:a;base64,Ynl0ZXM="}"#;
        for (content_type, sent) in [(FORM, sent.as_bytes()), (JSON, &json[..])] {
            let form = Form::read(content_type, sent).unwrap();
            assert_eq!(form.integer("n").unwrap(), Some(12));
            assert_eq!(form.number("x").unwrap(), Some(0.5));
            expect(form.number("inf"), "inf", "inf must be finite", "invalid_value");
            expect(form.integer("half"), "half", "half must be an integer", "invalid_type");
            expect(form.number("empty"), "empty", "empty must be a number", "invalid_type");
            assert_eq!(form.boolean("yes").unwrap(), Some(true));
            expect(form.boolean("n"), "n", "n must be a boolean", "invalid_type");
            assert_eq!(form.string("nil").unwrap(), None);
            assert_eq!(&form.media("file").unwrap().unwrap()[..], b"bytes");
            assert!(form.has("file") && !form.has("other"));
        }
        let form = Form::read(FORM, sent.as_bytes()).unwrap();
        expect(form.media("none"), "none", "none is empty", "invalid_value");
        expect(form.string("file"), "file", "file must be a string", "invalid_type");
        let form = Form::read(JSON, json).unwrap();
        expect(form.string("n"), "n", "n must be a string", "invalid_type");
        let url = "x must be a file upload or a base64 data URL";
        expect(form.media("x"), "x", url, "invalid_value");
        for bad in ["", "Yg", "Y===", "****"] {
            let sent = format!(r#"{{"a":"data:;base64,{bad}"}}"#);
            let form = Form::read(JSON, sent.as_bytes()).unwrap();
            expect(form.media("a"), "a", "a is not valid base64", "invalid_value");
        }
    }

    #[test]
    fn seed_steps_and_unknown_fields() {
        let read = |text: &'static str| Form::read(JSON, text.as_bytes()).unwrap();
        assert_eq!(read(r#"{"seed":9007199254740992}"#).seed().unwrap(), Some(1 << 53));
        let negative = "seed must not be negative";
        expect(read(r#"{"seed":-1}"#).seed(), "seed", negative, "invalid_value");
        assert_eq!(read(r#"{"steps":10000}"#).steps().unwrap(), Some(10_000));
        for steps in [r#"{"steps":0}"#, r#"{"steps":10001}"#, r#"{"steps":4294967297}"#] {
            let range = "steps must be in [1, 10000]";
            expect(read(steps).steps(), "steps", range, "invalid_value");
        }
        // Fields in their order come first, then uploads by name.
        let sent = body(&[("z", true, "1"), ("y", true, "1"), ("ok", false, "")]);
        let form = Form::read(FORM, sent.as_bytes()).unwrap();
        let unknown = "unknown parameter 'y' for this route";
        expect(form.check_known(&["ok"]), "y", unknown, "unknown_parameter");
        let unknown = "unknown parameter 'ok' for this route";
        expect(form.check_known(&[]), "ok", unknown, "unknown_parameter");
        form.check_known(&["ok", "y", "z"]).unwrap();
    }

    #[test]
    fn options_have_the_declared_types() {
        let kind = |name: &str| {
            Some(match name {
                "b" => OptionType::Boolean,
                "i" => OptionType::Integer,
                "n" => OptionType::Number,
                "s" => OptionType::String,
                _ => return None,
            })
        };
        let form = Form::read(JSON, br#"{"gufo":{"b":true,"i":2,"n":1.5,"s":"t"}}"#).unwrap();
        let options = form.options(kind).unwrap();
        let expected = [
            ("b", OptionValue::Boolean(true)),
            ("i", OptionValue::Integer(2)),
            ("n", OptionValue::Number(1.5)),
            ("s", OptionValue::String("t")),
        ];
        assert_eq!(options, expected);
        for (sent, param, message, code) in [
            (
                r#"{"q":1}"#,
                "gufo.q",
                "this model does not accept 'gufo.q'",
                "unsupported_parameter",
            ),
            (r#"{"b":1}"#, "gufo.b", "gufo.b must be a boolean", "invalid_type"),
            (r#"{"i":1.5}"#, "gufo.i", "gufo.i must be an integer", "invalid_type"),
            (r#"{"n":"1"}"#, "gufo.n", "gufo.n must be a number", "invalid_type"),
            (r#"{"s":1}"#, "gufo.s", "gufo.s must be a string", "invalid_type"),
            ("[]", "gufo", "gufo must be a JSON object", "invalid_type"),
        ] {
            let sent = format!(r#"{{"gufo":{sent}}}"#);
            let form = Form::read(JSON, sent.as_bytes()).unwrap();
            expect(form.options(kind), param, message, code);
        }
        assert!(Form::read(JSON, br#"{"gufo":null}"#).unwrap().options(kind).unwrap().is_empty());
    }
}
