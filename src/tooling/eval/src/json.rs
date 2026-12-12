//! Building report values with the member semantics of C++ `json::Value`.

use gufo_json::{Number, Object, Value};

pub fn object() -> Value {
    Value::Object(Object::new())
}

/// A JSON number; non-finite values, which JSON cannot spell, become null.
pub fn number(value: f64) -> Value {
    Number::new(value).map_or(Value::Null, Value::Number)
}

pub fn string(value: impl Into<String>) -> Value {
    Value::String(value.into())
}

/// C++ `value[key]`: the member, added as null when missing, after turning a
/// value that is not an object into an empty one. With `Some(new)`, the
/// member is set to it, keeping its place.
pub fn set<'a>(value: &'a mut Value, key: &str, new: Option<Value>) -> &'a mut Value {
    if !matches!(value, Value::Object(_)) {
        *value = object();
    }
    let Value::Object(members) = value else { unreachable!("made an object above") };
    if members.get(key).is_none() {
        // Allocation failure aborts, as the C++ `std::bad_alloc` ended the run.
        members.push(key.to_owned(), Value::Null).expect("allocation failed");
    }
    let member = members.get_mut(key).expect("member was just added");
    if let Some(new) = new {
        *member = new;
    }
    member
}

/// An object with `members` in order.
pub fn object_of<const N: usize>(members: [(&str, Value); N]) -> Value {
    let mut value = object();
    for (key, member) in members {
        set(&mut value, key, Some(member));
    }
    value
}
