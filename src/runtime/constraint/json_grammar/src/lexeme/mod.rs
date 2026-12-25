//! Incremental predicates on one primitive: whitespace, a number, a quoted or
//! raw string, or a reasoning phase. A request keeps a lexeme's progress as a
//! few bytes, which compare equal for equal progress.

mod reasoning;
mod string;

use gufo_json::Value;

use crate::error::{Failure, Result, invalid};
use crate::json;
use crate::keyword::Keyword;
pub use crate::number::Match;
use crate::number::{self, Number};
pub use reasoning::{Reasoning, ReasoningEnd};
pub use string::{PatternCache, QuotedString, RawString, StringKeywords, find};

/// llama.cpp's integral-part and decimal-part: at most 16 digits each, so a
/// number cannot grow until the token limit.
pub const MAX_NUMBER_DIGITS: usize = 16;

/// Formatting whitespace is bounded, never whitespace within a JSON string.
/// Every value still has an admitted, compact spelling.
const MAX_WHITESPACE: u8 = 32;

#[derive(Debug)]
pub enum Lexeme {
    Whitespace,
    Number(Number),
    String(QuotedString),
    RawString(RawString),
    Reasoning(Reasoning),
}

const NUMBER_BYTES: &[u8] = b"0123456789-.";
const WHITESPACE_BYTES: &[u8] = b" \t\r\n";

impl Lexeme {
    /// The numbers that satisfy `schema`'s bounds and `multipleOf`.
    pub fn number(schema: &Value, integer: bool) -> Result<Self> {
        let mut texts = [const { String::new() }; 5];
        for (text, key) in texts.iter_mut().zip(number::KEYWORDS) {
            if let Some(value) = schema.get(key).filter(|value| json::is_number(value)) {
                *text = json::dump(value)?;
            }
        }
        let keywords =
            std::array::from_fn(|i| Keyword::read(schema.get(number::KEYWORDS[i]), &texts[i]));
        Ok(Self::Number(Number::new(&keywords, integer, MAX_NUMBER_DIGITS as i64)?))
    }

    /// Rejects impossible bytes before a request's state is copied: a
    /// superset of every valid transition, not the predicate itself.
    pub fn allows_byte(&self, byte: u8) -> bool {
        match self {
            Self::Whitespace => WHITESPACE_BYTES.contains(&byte),
            Self::Number(_) => NUMBER_BYTES.contains(&byte),
            _ => true,
        }
    }

    /// Whether few distinct states follow each other, so that their
    /// transitions are worth keeping. A number retains its text.
    pub fn caches_transitions(&self) -> bool {
        !matches!(self, Self::Number(_))
    }

    /// Adds `byte` to the progress in `state`, which is empty at the start.
    /// The state is only meaningful while the result has a prefix.
    pub fn advance(&self, state: &mut Vec<u8>, byte: u8) -> Match {
        match self {
            Self::Whitespace => {
                let count = state.first().copied().unwrap_or(0);
                if count >= MAX_WHITESPACE || !WHITESPACE_BYTES.contains(&byte) {
                    return Match::default();
                }
                state.clear();
                state.push(count + 1);
                Match { prefix: count + 1 < MAX_WHITESPACE, complete: true }
            }
            Self::Number(number) => {
                state.push(byte);
                number.check(state)
            }
            Self::String(string) => string.advance(state, byte),
            Self::RawString(string) => string.advance(state, byte),
            Self::Reasoning(reasoning) => reasoning.advance(state, byte),
        }
    }

    /// The verdict on nothing read yet.
    fn start(&self) -> Match {
        let complete = match self {
            Self::RawString(string) => string.accepts_empty(),
            Self::Reasoning(reasoning) => reasoning.accepts_unfinished(),
            _ => false,
        };
        Match { prefix: true, complete }
    }

    /// The verdict on `bytes` as a whole.
    pub fn check(&self, bytes: &[u8]) -> Match {
        if let Self::Number(number) = self {
            return number.check(bytes);
        }
        let mut state = Vec::new();
        let mut result = self.start();
        for &byte in bytes {
            if !result.prefix {
                return match self {
                    Self::Reasoning(_) => result,
                    _ => Match::default(),
                };
            }
            result = self.advance(&mut state, byte);
        }
        result
    }

    /// Whether the empty value is one: such a value may be left out.
    pub fn accepts_empty(&self) -> bool {
        self.start().complete
    }

    /// Whether the JSON value is accepted.
    pub fn accepts(&self, value: &Value) -> Result<bool> {
        match self {
            Self::Number(number) => match value {
                Value::Number(_) => number.accept(json::dump(value)?.as_bytes()),
                _ => Ok(false),
            },
            _ => Ok(self.check(json::dump(value)?.as_bytes()).complete),
        }
    }

    /// Merges progress that admits the same tokens of up to `token_bytes`
    /// bytes. Only for a mask's key: a request keeps its true progress.
    pub fn canonicalize(&self, state: &mut [u8], token_bytes: usize) {
        match self {
            Self::String(string) => string.canonicalize(state, token_bytes),
            Self::RawString(string) => string.canonicalize(state, token_bytes),
            _ => {}
        }
    }

    /// Whether any token without `<` continues a reasoning phase here.
    pub fn plain_reasoning(&self, state: &[u8]) -> bool {
        matches!(self, Self::Reasoning(reasoning) if reasoning.is_plain(state))
    }
}

/// The least common multiple of two `multipleOf` values as a schema number.
pub fn common_multiple(a: &Value, b: &Value) -> Result<Value> {
    let (a_text, b_text) = (json::dump(a)?, json::dump(b)?);
    let common = number::intersect_multiple_of(
        &Keyword::read(Some(a), &a_text),
        &Keyword::read(Some(b), &b_text),
    )?;
    let result = match gufo_json::parse_value(&common, gufo_json::Limits::NONE) {
        Ok(result) => result,
        Err(gufo_json::ValueError::Rejected(reason)) => {
            return Err(Failure::Unreadable(format!("JSON parse error: {reason}")));
        }
        Err(_) => return Err(Failure::NoMemory),
    };
    // A double must hold the exact least common multiple.
    if !number::equal(json::dump(&result)?.as_bytes(), &common)? {
        return invalid("combined multipleOf exceeds the exact schema-number range");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_is_bounded() {
        let yes = |prefix| Match { prefix, complete: true };
        assert_eq!(Lexeme::Whitespace.check(b""), Match { prefix: true, complete: false });
        assert_eq!(Lexeme::Whitespace.check(&[b' '; 31]), yes(true));
        assert_eq!(Lexeme::Whitespace.check(&[b'\n'; 32]), yes(false));
        assert_eq!(Lexeme::Whitespace.check(&[b' '; 33]), Match::default());
        assert_eq!(Lexeme::Whitespace.check(b" x"), Match::default());
    }

    #[test]
    fn alphabets_cover_every_transition() {
        for lexeme in [Lexeme::Whitespace, Lexeme::number(&Value::Null, false).unwrap()] {
            for byte in 0..=u8::MAX {
                let found = lexeme.check(&[byte]);
                assert!(lexeme.allows_byte(byte) || !(found.prefix || found.complete));
            }
        }
    }
}
