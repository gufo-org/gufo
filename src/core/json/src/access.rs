//! `json::Value` accessors with the semantics of src/core/json.hpp, for the
//! Rust decoders that replace C++ ones.

use crate::{Object, Value};

/// A value whose members can be looked up: an object, or any value, which
/// has none unless it is an object.
pub trait Members {
    fn member(&self, key: &str) -> Option<&Value>;
}

impl Members for Value {
    fn member(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
}

impl Members for Object {
    fn member(&self, key: &str) -> Option<&Value> {
        self.get(key)
    }
}

/// The member named `key`, or `None` when it is missing or null, or when
/// `value` is not an object.
pub fn non_null<'a>(value: &'a (impl Members + ?Sized), key: &str) -> Option<&'a Value> {
    value
        .member(key)
        .filter(|value| !matches!(value, Value::Null))
}

/// `member_str(key)`: the member's string, or "" when it is missing or not a
/// string, or when `value` is not an object.
pub fn member_str<'a>(value: &'a (impl Members + ?Sized), key: &str) -> &'a str {
    member_str_or(value, key, "")
}

/// `member_str(key, default)`: the member's string, or `default`.
pub fn member_str_or<'a>(
    value: &'a (impl Members + ?Sized),
    key: &str,
    default: &'a str,
) -> &'a str {
    value.member(key).and_then(Value::as_str).unwrap_or(default)
}

/// `member_size(key)`: the member as `as_size` reads it, or 0 when missing.
pub fn member_size(value: &(impl Members + ?Sized), key: &str) -> usize {
    value.member(key).map_or(0, as_size)
}

/// `is_number() ? as_double()`.
pub fn number(value: &Value) -> Option<f64> {
    value.as_number().map(|number| number.value())
}

/// `as_double()`: the number, or 0 for other values.
pub fn as_double(value: &Value) -> f64 {
    number(value).unwrap_or(0.0)
}

/// `as_size()`: a nonnegative integral number below 2^bits(size_t), or 0.
pub fn as_size(value: &Value) -> usize {
    let Some(number) = number(value) else {
        return 0;
    };
    // The exclusive bound, which the largest size_t rounds up to as a double.
    let bound = 2f64.powi(usize::BITS as i32);
    if !number.is_finite() || number < 0.0 || number.floor() != number || number >= bound {
        return 0;
    }
    number as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Limits, parse_value};

    fn parse(text: &str) -> Value {
        parse_value(text.as_bytes(), Limits::NONE).unwrap()
    }

    #[test]
    fn members_follow_find() {
        let object = parse(r#"{"s":"x","n":null,"k":1}"#);
        assert_eq!(member_str(&object, "s"), "x");
        assert_eq!(member_str(&object, "k"), "");
        assert_eq!(member_str(&object, "m"), "");
        assert_eq!(member_str(&parse("[]"), "s"), "");
        assert!(non_null(&object, "n").is_none());
        assert!(non_null(&object, "k").is_some());
        assert!(non_null(&parse("1"), "k").is_none());
        assert_eq!(number(&parse("\"1\"")), None);
        assert_eq!(as_double(&parse("null")), 0.0);
        assert_eq!(as_double(&parse("1.5")), 1.5);
        assert_eq!(member_size(&object, "k"), 1);
        assert_eq!(member_size(&object, "s"), 0);
        let Value::Object(members) = &object else {
            unreachable!()
        };
        assert_eq!(member_str(members, "s"), "x");
    }

    #[test]
    fn member_str_or_falls_back_like_the_cpp() {
        let value = parse(r#"{"a":"x","b":1}"#);
        assert_eq!(member_str_or(&value, "a", "d"), "x");
        assert_eq!(member_str_or(&value, "z", "d"), "d");
        assert_eq!(member_str_or(&value, "b", "d"), "d");
        assert_eq!(member_str_or(&parse("[1]"), "a", "d"), "d");
    }

    #[test]
    fn sizes_follow_as_size() {
        let value = |text: &str| as_size(&parse(text));
        assert_eq!(value("-0"), 0);
        assert_eq!(value("1e0"), 1);
        assert_eq!(value("9007199254740992"), 1 << 53);
        assert_eq!(value("9007199254740993"), 1 << 53);
        assert_eq!(value("18446744073709551615"), 0);
        assert_eq!(value("18446744073709551616"), 0);
        assert_eq!(value("18446744073709549568"), 18446744073709549568);
        assert_eq!(value("-1"), 0);
        assert_eq!(value("1.5"), 0);
        assert_eq!(value("\"128\""), 0);
    }
}
