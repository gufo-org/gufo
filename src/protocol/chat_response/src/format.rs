//! Shared JSON formatting, SSE framing, and one-shot error/utility response encoders.

use std::fmt::Write;

use gufo_json::{
    Limits, Number, Numbers, Object, Spacing, Style, Value, dump, parse_value, write as json_write,
};

pub const SSE_DONE: &str = "data: [DONE]\n\n";
const COMPACT_STYLE: Style = Style { numbers: Numbers::Canonical, spacing: Spacing::Compact };

pub fn dump_json(value: &Value) -> String {
    dump(value, Numbers::Canonical).expect("JSON serialization out of memory")
}

const JSON_LIMITS: Limits = Limits { bytes: 64 << 20, values: 1_000_000 };

pub fn parse_json(raw: &str) -> Option<Value> {
    if raw.is_empty() {
        return None;
    }
    parse_value(raw.as_bytes(), JSON_LIMITS).ok()
}

pub fn push_member(obj: &mut Object, key: &str, value: Value) {
    let _ = obj.push(key.to_string(), value);
}

pub fn set_member(obj: &mut Object, key: &str, value: Value) {
    if let Some(slot) = obj.get_mut(key) {
        *slot = value;
    } else {
        let _ = obj.push(key.to_string(), value);
    }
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

pub fn sse_frame(value: &Value) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("data: ");
    json_write(value, COMPACT_STYLE, &mut out).expect("JSON serialization out of memory");
    out.push_str("\n\n");
    out
}

pub fn named_sse_frame(event_type: &str, value: &Value) -> String {
    let mut out = String::with_capacity(event_type.len() + 256);
    out.push_str("event: ");
    out.push_str(event_type);
    out.push_str("\ndata: ");
    json_write(value, COMPACT_STYLE, &mut out).expect("JSON serialization out of memory");
    out.push_str("\n\n");
    out
}

pub fn push_json_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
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
}
