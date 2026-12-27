//! How the reports write text and numbers. Readers compare artifacts of
//! several versions, so the form of a number is part of them.

use std::fmt::{Display, Write as _};

/// The members of an open JSON object.
pub(crate) struct Members<'a> {
    out: &'a mut Vec<u8>,
    indent: usize,
    first: bool,
}

pub(crate) fn push(out: &mut Vec<u8>, value: impl Display) {
    out.extend_from_slice(value.to_string().as_bytes());
}

pub(crate) fn spaces(out: &mut Vec<u8>, count: usize) {
    out.resize(out.len() + count, b' ');
}

/// `text` in quotes. Other control characters do not occur in what is
/// measured.
pub(crate) fn quoted(out: &mut Vec<u8>, text: &[u8]) {
    out.push(b'"');
    for &byte in text {
        match byte {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => out.push(byte),
        }
    }
    out.push(b'"');
}

/// Writes `{`, the members that `fill` adds on lines indented by `indent`, and
/// `}` two columns before them.
pub(crate) fn object(out: &mut Vec<u8>, indent: usize, fill: impl FnOnce(&mut Members)) {
    out.push(b'{');
    fill(&mut Members { out, indent, first: true });
    out.push(b'\n');
    spaces(out, indent - 2);
    out.push(b'}');
}

/// Writes `[`, each item on a line indented by `indent`, and `]` at `end`.
pub(crate) fn lines<T>(
    out: &mut Vec<u8>,
    indent: usize,
    end: usize,
    items: &[T],
    mut item: impl FnMut(&mut Vec<u8>, usize, &T),
) {
    out.extend_from_slice(b"[\n");
    for (index, value) in items.iter().enumerate() {
        spaces(out, indent);
        item(out, index, value);
        out.extend_from_slice(if index + 1 < items.len() { b",\n" } else { b"\n" });
    }
    spaces(out, end);
    out.push(b']');
}

/// Writes the items on one line.
pub(crate) fn list<T>(out: &mut Vec<u8>, items: &[T], mut item: impl FnMut(&mut Vec<u8>, &T)) {
    out.push(b'[');
    for (index, value) in items.iter().enumerate() {
        if index != 0 {
            out.extend_from_slice(b", ");
        }
        item(out, value);
    }
    out.push(b']');
}

impl Members<'_> {
    /// The place for the value of `name`.
    pub(crate) fn member(&mut self, name: &str) -> &mut Vec<u8> {
        self.out.extend_from_slice(if self.first { b"\n" } else { b",\n" });
        self.first = false;
        spaces(self.out, self.indent);
        self.out.push(b'"');
        self.out.extend_from_slice(name.as_bytes());
        self.out.extend_from_slice(b"\": ");
        self.out
    }

    pub(crate) fn text(&mut self, name: &str, value: impl AsRef<[u8]>) {
        quoted(self.member(name), value.as_ref());
    }

    /// A number or a boolean.
    pub(crate) fn value(&mut self, name: &str, value: impl Display) {
        push(self.member(name), value);
    }
}

/// `value` with at most `digits` significant digits, as C's `%g`.
pub(crate) fn significant(value: f64, digits: usize) -> String {
    let scientific = format!("{value:.*e}", digits - 1);
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific; // not finite
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    match usize::try_from(exponent) {
        Ok(whole) if whole < digits => trim(&format!("{value:.*}", digits - 1 - whole)),
        Err(_) if exponent >= -4 => {
            let decimals = digits - 1 + exponent.unsigned_abs() as usize;
            trim(&format!("{value:.decimals$}"))
        }
        _ => {
            let mut out = trim(mantissa);
            let sign = if exponent < 0 { '-' } else { '+' };
            let _ = write!(out, "e{sign}{:02}", exponent.unsigned_abs());
            out
        }
    }
}

/// `text` at the left of a column.
pub(crate) fn left(out: &mut Vec<u8>, text: &[u8], width: usize) {
    out.extend_from_slice(text);
    spaces(out, width.saturating_sub(text.len()));
}
