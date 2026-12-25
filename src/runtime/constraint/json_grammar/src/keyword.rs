//! A schema keyword's value as the string and number lexemes read it.

use gufo_json::Value;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Keyword<'a> {
    Absent,
    /// `text` is the canonical spelling (`gufo_json::dump`), which only the
    /// number lexeme needs.
    Number {
        value: f64,
        text: &'a [u8],
    },
    String(&'a [u8]),
    Other,
}

impl<'a> Keyword<'a> {
    /// `text` is the canonical spelling of a number, where it is needed.
    pub fn read(value: Option<&'a Value>, text: &'a str) -> Self {
        match value {
            None => Self::Absent,
            Some(Value::Number(number)) => {
                Self::Number { value: number.value(), text: text.as_bytes() }
            }
            Some(Value::String(string)) => Self::String(string.as_bytes()),
            Some(_) => Self::Other,
        }
    }

    pub fn finite_number(&self) -> Option<&'a [u8]> {
        match *self {
            Keyword::Number { value, text } if value.is_finite() => Some(text),
            _ => None,
        }
    }

    pub fn positive_number(&self) -> Option<&'a [u8]> {
        match *self {
            Keyword::Number { value, text } if value.is_finite() && value > 0.0 => Some(text),
            _ => None,
        }
    }
}
