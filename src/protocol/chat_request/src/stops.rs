//! Stop sequences: the checks of `stop` (Chat Completions, Completions) and
//! `stop_sequences` (Messages).

use crate::error::{Outcome, invalid};
use crate::fields::take_text;
use gufo_json::Value;

/// The limits `ValidateStopSequences` (src/serving/text/stop_sequences.hpp)
/// repeats for the engine.
const MAX_SEQUENCES: usize = 64;
const MAX_OPENAI_SEQUENCES: usize = 4;
const MAX_BYTES: usize = 4096;
const MAX_TOTAL_BYTES: usize = 16384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Null, one string or up to four.
    OpenAi,
    /// An array of strings.
    Anthropic,
}

/// A stop value: the byte length of each string, `None` for other items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stops<I> {
    Absent,
    Null,
    One(usize),
    Many(I),
    Other,
}

/// Checks a stop value; a failure is `Invalid`, for the caller to name.
pub fn check(
    format: Format,
    stops: Stops<impl ExactSizeIterator<Item = Option<usize>> + Clone>,
) -> Outcome<()> {
    let items = match (format, stops) {
        (_, Stops::Absent) | (Format::OpenAi, Stops::Null) => return Ok(()),
        (Format::OpenAi, Stops::One(length)) => return lengths([length].into_iter()),
        (_, Stops::Many(items)) => items,
        (Format::OpenAi, _) => {
            return invalid("'stop' must be null, a string, or an array of strings");
        }
        (Format::Anthropic, _) => return invalid("'stop_sequences' must be an array of strings"),
    };
    if items.clone().any(|item| item.is_none()) {
        return invalid("stop sequences must be strings");
    }
    let max = match format {
        Format::OpenAi => MAX_OPENAI_SEQUENCES,
        Format::Anthropic => MAX_SEQUENCES,
    };
    if items.len() > max {
        return invalid(format!("too many stop sequences (maximum {max})"));
    }
    lengths(items.flatten())
}

fn lengths(items: impl Iterator<Item = usize>) -> Outcome<()> {
    let mut total = 0;
    for length in items {
        if !(1..=MAX_BYTES).contains(&length) {
            return invalid(format!("stop sequences must contain 1 to {MAX_BYTES} UTF-8 bytes"));
        }
        total += length;
        if total > MAX_TOTAL_BYTES {
            return invalid("stop sequences exceed the total byte limit");
        }
    }
    Ok(())
}

/// Moves the checked sequences out of the body's stop value.
pub fn take(format: Format, value: Option<&mut Value>) -> Outcome<Vec<String>> {
    let stops = match value.as_deref() {
        None => Stops::Absent,
        Some(Value::Null) => Stops::Null,
        Some(Value::String(text)) => Stops::One(text.len()),
        Some(Value::Array(items)) => {
            Stops::Many(items.iter().map(|item| item.as_str().map(str::len)))
        }
        Some(_) => Stops::Other,
    };
    check(format, stops)?;
    let mut out = Vec::new();
    match value {
        Some(Value::Array(items)) => {
            out.try_reserve_exact(items.len())?;
            out.extend(items.iter_mut().map(take_text));
        }
        Some(text @ Value::String(_)) => {
            out.try_reserve_exact(1)?;
            out.push(take_text(text));
        }
        _ => {}
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Failure;
    use gufo_json::{Limits, parse_value};

    fn read(format: Format, text: &str) -> Result<Vec<String>, String> {
        let mut value = parse_value(text.as_bytes(), Limits::NONE).unwrap();
        take(format, Some(&mut value)).map_err(|failure| match failure {
            Failure::Invalid(message) => message,
            other => panic!("{other:?}"),
        })
    }

    #[test]
    fn each_format_takes_its_shapes() {
        assert_eq!(take(Format::Anthropic, None).unwrap(), [""; 0]);
        assert_eq!(read(Format::OpenAi, "null").unwrap(), [""; 0]);
        assert_eq!(read(Format::OpenAi, r#""a\u0000""#).unwrap(), ["a\0"]);
        assert_eq!(read(Format::OpenAi, r#"["b","a","b"]"#).unwrap(), ["b", "a", "b"]);
        assert_eq!(read(Format::Anthropic, r#"["a"]"#).unwrap(), ["a"]);
        assert_eq!(take(Format::OpenAi, None).unwrap(), [""; 0]);
        for text in ["null", r#""a""#, "1", "{}"] {
            assert_eq!(
                read(Format::Anthropic, text).unwrap_err(),
                "'stop_sequences' must be an array of strings"
            );
        }
        assert_eq!(
            read(Format::OpenAi, "true").unwrap_err(),
            "'stop' must be null, a string, or an array of strings"
        );
    }

    #[test]
    fn types_come_before_count_and_count_before_length() {
        let error = |format, text: &str| read(format, text).unwrap_err();
        assert_eq!(error(Format::OpenAi, r#"["","","","",1]"#), "stop sequences must be strings");
        assert_eq!(
            error(Format::OpenAi, r#"["","","","",""]"#),
            "too many stop sequences (maximum 4)"
        );
        assert_eq!(
            error(Format::Anthropic, r#"["a",""]"#),
            "stop sequences must contain 1 to 4096 UTF-8 bytes"
        );
        for format in [Format::OpenAi, Format::Anthropic] {
            assert_eq!(error(format, r#"["a",1]"#), "stop sequences must be strings");
        }
        let items = |count: usize, length: usize| {
            check(Format::Anthropic, Stops::Many(vec![Some(length); count].into_iter()))
        };
        assert_eq!(items(4, MAX_BYTES), Ok(()));
        assert_eq!(items(64, 256), Ok(()));
        assert!(items(65, 1).is_err());
        assert!(items(5, MAX_BYTES).is_err());
        assert!(items(1, MAX_BYTES + 1).is_err());
    }
}
