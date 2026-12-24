//! Shared JSON formatting, SSE framing, and one-shot error/utility response encoders.

use std::collections::TryReserveError;
use std::fmt::Write;

use gufo_json::{
    Limits, Number, Numbers, Object, Spacing, Style, Value, ValueError, dump, parse_value,
    write as json_write,
};

pub const SSE_DONE: &str = "data: [DONE]\n\n";
const COMPACT_STYLE: Style = Style { numbers: Numbers::Canonical, spacing: Spacing::Compact };

/// A result that fails when memory is refused: its size depends on the request
/// and on what the model writes.
pub type Made<T> = Result<T, NoMemory>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoMemory;

impl From<TryReserveError> for NoMemory {
    fn from(_: TryReserveError) -> Self {
        Self
    }
}

struct Checked<'a>(&'a mut String);

impl Write for Checked<'_> {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        push(self.0, text).map_err(|_| std::fmt::Error)
    }
}

pub fn append(out: &mut String, text: std::fmt::Arguments<'_>) -> Made<()> {
    Checked(out).write_fmt(text).map_err(|_| NoMemory)
}

pub fn dump_json(value: &Value) -> Made<String> {
    Ok(dump(value, Numbers::Canonical)?)
}

const JSON_LIMITS: Limits = Limits { bytes: 64 << 20, values: 1_000_000 };

/// `None` when `raw` is no JSON.
pub fn parse_json(raw: &str) -> Made<Option<Value>> {
    if raw.is_empty() {
        return Ok(None);
    }
    match parse_value(raw.as_bytes(), JSON_LIMITS) {
        Ok(value) => Ok(Some(value)),
        Err(ValueError::NoMemory) => Err(NoMemory),
        Err(_) => Ok(None),
    }
}

pub fn push(out: &mut String, text: &str) -> Made<()> {
    out.try_reserve(text.len())?;
    out.push_str(text);
    Ok(())
}

pub fn copy_text(text: &str) -> Made<String> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())?;
    out.push_str(text);
    Ok(out)
}

pub fn string(text: &str) -> Made<Value> {
    copy_text(text).map(Value::String)
}

/// A deep copy. The parser bounds the depth.
pub fn copy_value(value: &Value) -> Made<Value> {
    Ok(match value {
        Value::String(text) => string(text)?,
        Value::Array(items) => Value::Array(copy_values(items)?),
        Value::Object(object) => Value::Object(copy_object(object)?),
        other => other.clone(),
    })
}

pub fn copy_values(values: &[Value]) -> Made<Vec<Value>> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len())?;
    for value in values {
        out.push(copy_value(value)?);
    }
    Ok(out)
}

pub fn copy_object(object: &Object) -> Made<Object> {
    let mut out = Object::new();
    for (key, value) in object.members() {
        push_member(&mut out, key, copy_value(value)?)?;
    }
    Ok(out)
}

pub fn push_member(obj: &mut Object, key: &str, value: Value) -> Made<()> {
    Ok(obj.push(copy_text(key)?, value)?)
}

pub fn set_member(obj: &mut Object, key: &str, value: Value) -> Made<()> {
    match obj.get_mut(key) {
        Some(slot) => *slot = value,
        None => push_member(obj, key, value)?,
    }
    Ok(())
}

pub fn num_usize(v: usize) -> Value {
    Value::Number(Number::new(v as f64).expect("usize is finite"))
}

pub fn num_i64(v: i64) -> Value {
    Value::Number(Number::new(v as f64).expect("i64 is finite"))
}

pub fn num_f64(v: f64) -> Value {
    Value::Number(Number::new(if v.is_finite() { v } else { 0.0 }).expect("finite"))
}

pub fn write_json(value: &Value, out: &mut String) -> Made<()> {
    Ok(json_write(value, COMPACT_STYLE, out)?)
}

pub fn sse_frame(value: &Value) -> Made<String> {
    let mut out = String::with_capacity(256);
    out.push_str("data: ");
    json_write(value, COMPACT_STYLE, &mut out)?;
    push(&mut out, "\n\n")?;
    Ok(out)
}

pub fn named_sse_frame(event_type: &str, value: &Value) -> Made<String> {
    let mut out = String::with_capacity(256);
    out.push_str("event: ");
    out.push_str(event_type);
    out.push_str("\ndata: ");
    json_write(value, COMPACT_STYLE, &mut out)?;
    push(&mut out, "\n\n")?;
    Ok(out)
}

pub fn push_json_escaped(out: &mut String, text: &str) -> Made<()> {
    // Room for the text and its quotes; escapes grow it further.
    out.try_reserve(text.len() + 2)?;
    for ch in text.chars() {
        // The longest escape has six bytes.
        out.try_reserve(6)?;
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\x08' => out.push_str(r#"\b"#),
            '\x0c' => out.push_str(r#"\f"#),
            '\n' => out.push_str(r#"\n"#),
            '\r' => out.push_str(r#"\r"#),
            '\t' => out.push_str(r#"\t"#),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    Ok(())
}
