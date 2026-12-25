//! `json::Value` helpers that `gufo_json::access` lacks, and fallible copies
//! of input-sized text.

use crate::error::Outcome;
use gufo_json::{Numbers, Spacing, Style, Value, write};

pub use gufo_json::access::member_str_or;

pub fn copy(text: &str) -> Outcome<String> {
    let mut out = String::new();
    out.try_reserve_exact(text.len())?;
    out.push_str(text);
    Ok(out)
}

pub fn append(out: &mut String, text: &str) -> Outcome<()> {
    out.try_reserve(text.len())?;
    out.push_str(text);
    Ok(())
}

pub fn push<T>(items: &mut Vec<T>, item: T) -> Outcome<()> {
    items.try_reserve(1)?;
    items.push(item);
    Ok(())
}

/// Moves a string out of `value`, leaving null; "" for other values.
pub fn take_text(value: &mut Value) -> String {
    match value.take() {
        Value::String(text) => text,
        _ => String::new(),
    }
}

pub fn string(text: &str) -> Outcome<Value> {
    Ok(Value::String(copy(text)?))
}

/// `value.dump()`.
pub fn dump(value: &Value) -> Outcome<String> {
    Ok(gufo_json::dump(value, Numbers::Canonical)?)
}

/// `value.dump(kAsParsed)`, which `json::parse` reads back to the same value.
pub fn dump_as_parsed(value: &Value) -> Outcome<String> {
    Ok(gufo_json::dump(value, Numbers::AsParsed)?)
}

/// `value` written compactly, as `dump` writes it.
pub fn write_value(value: &Value, numbers: Numbers, out: &mut String) -> Outcome<()> {
    let style = Style { numbers, spacing: Spacing::Compact };
    Ok(write(value, style, out)?)
}

/// An object key and its colon.
pub fn write_key(key: &str, out: &mut String) -> Outcome<()> {
    write_value(&Value::String(copy(key)?), Numbers::Canonical, out)?;
    append(out, ":")
}

/// Text joined from parts, some of them the client's.
pub fn concat(parts: &[&str]) -> Outcome<String> {
    let mut out = String::new();
    out.try_reserve_exact(parts.iter().map(|part| part.len()).sum())?;
    for part in parts {
        out.push_str(part);
    }
    Ok(out)
}
