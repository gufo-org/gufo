//! Reads schema values the way the compiler needs them: a keyword of the
//! wrong type reads as absent content, and the compiler decides whether that
//! is an error.

use gufo_json::{Number, Numbers, Object, Value};

use crate::error::{Failure, Result, invalid};
use crate::work::{self, Work};

pub fn items(value: &Value) -> &[Value] {
    value.as_array().unwrap_or(&[])
}

pub fn members(value: &Value) -> &[(String, Value)] {
    value.as_object().map_or(&[], Object::members)
}

/// The number of items or members; 0 for a scalar.
pub fn size(value: &Value) -> usize {
    items(value).len() + members(value).len()
}

pub fn text(value: &Value) -> &str {
    value.as_str().unwrap_or("")
}

pub fn double(value: &Value) -> f64 {
    value.as_number().map_or(0.0, Number::value)
}

/// A nonnegative integer that fits, else 0.
pub fn count(value: &Value) -> usize {
    let number = double(value);
    if number < 0.0 || number.floor() != number || number >= usize::MAX as f64 {
        return 0;
    }
    number as usize
}

pub fn is_object(value: &Value) -> bool {
    matches!(value, Value::Object(_))
}

pub fn is_array(value: &Value) -> bool {
    matches!(value, Value::Array(_))
}

pub fn is_string(value: &Value) -> bool {
    matches!(value, Value::String(_))
}

pub fn is_number(value: &Value) -> bool {
    matches!(value, Value::Number(_))
}

pub fn has(value: &Value, key: &str) -> bool {
    value.get(key).is_some()
}

pub fn has_any(value: &Value, keys: &[&str]) -> bool {
    keys.iter().any(|key| has(value, key))
}

pub fn dump(value: &Value) -> Result<String> {
    Ok(gufo_json::dump(value, Numbers::Canonical)?)
}

/// `text` as a JSON string.
pub fn quoted(text: &str) -> Result<String> {
    dump(&Value::String(text.to_owned()))
}

pub fn number(value: f64) -> Result<Value> {
    Number::new(value).map(Value::Number).ok_or(Failure::NoMemory)
}

pub fn object<const N: usize>(members: [(&str, Value); N]) -> Result<Value> {
    let mut object = Object::new();
    for (key, value) in members {
        object.push(key.to_owned(), value)?;
    }
    Ok(Value::Object(object))
}

pub fn append(object: &mut Value, key: &str, value: Value) -> Result<()> {
    if let Value::Object(object) = object {
        object.push(key.to_owned(), value)?;
    }
    Ok(())
}

/// Replaces the member `key`, or appends it.
pub fn set(object: &mut Value, key: &str, value: Value) -> Result<()> {
    match object.get_mut(key) {
        Some(slot) => {
            *slot = value;
            Ok(())
        }
        None => append(object, key, value),
    }
}

/// The members of `schema` that `keep` admits, as a new object.
pub fn filtered(schema: &Value, keep: impl Fn(&str) -> bool) -> Result<Value> {
    let mut result = Object::new();
    for (key, value) in members(schema) {
        if keep(key) {
            result.push(key.clone(), value.clone())?;
        }
    }
    Ok(Value::Object(result))
}

/// The segments of a local JSON pointer, `#` or `#/...`, decoded one by one: a
/// missing value is reported before a bad escape that follows it.
pub fn pointer_segments(pointer: &str) -> Result<impl Iterator<Item = Result<String>>> {
    if pointer != "#" && !pointer.starts_with("#/") {
        return invalid("only local JSON pointer references are supported");
    }
    let decode = |segment: &str| {
        let mut decoded = String::with_capacity(segment.len());
        let mut chars = segment.chars();
        while let Some(c) = chars.next() {
            decoded.push(match c {
                '~' => match chars.next() {
                    Some('0') => '~',
                    Some('1') => '/',
                    _ => return invalid("invalid JSON pointer escape"),
                },
                _ => c,
            });
        }
        Ok(decoded)
    };
    // The part before the first slash is "#".
    Ok(pointer.split('/').skip(1).map(decode))
}

/// The value a local JSON pointer names in `root`.
pub fn reference<'a>(root: &'a Value, reference: &Value, work: &Work) -> Result<&'a Value> {
    let segments = pointer_segments(reference.as_str().unwrap_or_default())?;
    work.copy(reference)?;
    let mut target = root;
    for segment in segments {
        let segment = segment?;
        let found = match target {
            Value::Array(items) => {
                let digits = !segment.is_empty() && segment.bytes().all(|b| b.is_ascii_digit());
                let index = digits.then(|| segment.parse::<usize>().ok()).flatten();
                index.and_then(|index| items.get(index))
            }
            _ => {
                work.charge(work::RULE + work::SYMBOL * size(target) as u64)?;
                target.get(&segment)
            }
        };
        let Some(found) = found else {
            return invalid("local reference does not exist");
        };
        target = found;
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_json::{Limits, parse_value};

    fn parse(text: &str) -> Value {
        parse_value(text.as_bytes(), Limits::NONE).unwrap()
    }

    #[test]
    fn pointers() {
        let root = parse(r#"{"a/b":{"~":[1,{"":2}]},"":3}"#);
        let at = |pointer: &str| {
            reference(&root, &Value::String(pointer.into()), &Work::default())
                .map(|value| dump(value).unwrap())
        };
        assert_eq!(at("#/a~1b/~0/0").unwrap(), "1");
        assert_eq!(at("#/a~1b/~0/1/").unwrap(), "2");
        assert_eq!(at("#/").unwrap(), "3");
        assert_eq!(at("#").unwrap(), dump(&root).unwrap());
        assert_eq!(at("#/a~2"), invalid("invalid JSON pointer escape"));
        assert_eq!(at("#/a~"), invalid("invalid JSON pointer escape"));
        assert_eq!(at("#/missing/a~"), invalid("local reference does not exist"));
        for missing in ["#/x", "#/a~1b/~0/2", "#/a~1b/~0/+1", "#/a~1b/~0/"] {
            assert_eq!(at(missing), invalid("local reference does not exist"));
        }
        let only = "only local JSON pointer references are supported";
        for other in ["", "a", "#a", "https://example.invalid/#/a"] {
            assert_eq!(at(other), invalid(only));
        }
        assert_eq!(
            reference(&root, &Value::Null, &Work::default()).unwrap_err(),
            Failure::Rejected(only.into())
        );
    }
}
