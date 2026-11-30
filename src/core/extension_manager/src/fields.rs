//! `json::Value` accessors (src/core/json.hpp) on `gufo_json::Value`: a
//! missing member or a value of another type reads as the default. Also the
//! builders for the objects the command writes.

use crate::error::{Error, Result};
use gufo_json::{Number, Object, Value};

/// `member_str`: the string member `key`, else "".
pub fn member_str<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).map_or("", get_str)
}

/// `member_size`: the number member `key` as `as_size` reads it, else 0.
pub fn member_size(value: &Value, key: &str) -> usize {
    value.get(key).map_or(0, as_size)
}

/// `as_size`: a finite, non-negative integral number below 2^bits, else 0.
pub fn as_size(value: &Value) -> usize {
    let Some(number) = value.as_number() else {
        return 0;
    };
    let number = number.value();
    let bound = 2f64.powi(usize::BITS as i32);
    if !number.is_finite() || number < 0.0 || number.floor() != number || number >= bound {
        return 0;
    }
    number as usize
}

/// `member_str`, owned.
pub fn text(value: &Value, key: &str) -> String {
    member_str(value, key).to_owned()
}

/// `get_str`: the string itself, else "".
pub fn get_str(value: &Value) -> &str {
    value.as_str().unwrap_or("")
}

/// The array member `key`, if it is one.
pub fn array<'a>(value: &'a Value, key: &str) -> Option<&'a [Value]> {
    value.get(key).and_then(Value::as_array)
}

/// The object member `key`, if it is one.
pub fn object_member<'a>(value: &'a Value, key: &str) -> Option<&'a Object> {
    value.get(key).and_then(Value::as_object)
}

/// An object with `members` in order.
pub fn object<'a>(members: impl IntoIterator<Item = (&'a str, Value)>) -> Result<Value> {
    let mut object = Object::new();
    for (key, value) in members {
        object.push(key.to_owned(), value)?;
    }
    Ok(Value::Object(object))
}

pub fn string(text: &str) -> Value {
    Value::String(text.to_owned())
}

/// A count as `json::Value` stores it, a double.
pub fn number(value: u64) -> Result<Value> {
    Ok(Value::Number(
        Number::new(value as f64).ok_or(Error::Internal)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::parse;

    #[test]
    fn defaults_follow_the_cpp_accessors() {
        let value =
            parse(br#"{"s":"x","n":2,"f":1.5,"neg":-1,"big":1e30,"a":[1],"o":{}}"#).unwrap();
        assert_eq!(member_str(&value, "s"), "x");
        assert_eq!(member_str(&value, "n"), "");
        assert_eq!(member_str(&value, "missing"), "");
        assert_eq!(member_size(&value, "n"), 2);
        assert_eq!(member_size(&value, "f"), 0);
        assert_eq!(member_size(&value, "neg"), 0);
        assert_eq!(member_size(&value, "big"), 0);
        assert_eq!(member_size(&value, "s"), 0);
        assert_eq!(array(&value, "a").map(<[Value]>::len), Some(1));
        assert!(array(&value, "o").is_none() && object_member(&value, "a").is_none());
        assert!(object_member(&value, "o").is_some());
        let size = parse(b"18446744073709551615").unwrap();
        assert_eq!(as_size(&size), 0, "2^64 after rounding");
        assert_eq!(as_size(&parse(b"-0").unwrap()), 0);
        assert_eq!(as_size(&parse(b"1e0").unwrap()), 1);
    }
}
