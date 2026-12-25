//! Which keywords a schema may have, and which JSON types they apply to.

use gufo_json::Value;

use super::Compiler;
use super::classify::annotation;
use crate::error::{Result, invalid};
use crate::json;

/// The types a keyword constrains; it says nothing about values of others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applies {
    Any,
    Object,
    Array,
    Number,
    String,
}

pub fn applies(key: &str) -> Applies {
    match key {
        "properties" | "required" | "additionalProperties" => Applies::Object,
        "items" | "prefixItems" | "minItems" | "maxItems" => Applies::Array,
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
            Applies::Number
        }
        "pattern" | "format" | "minLength" | "maxLength" => Applies::String,
        _ => Applies::Any,
    }
}

pub const NUMBER_BOUNDS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

fn supported(key: &str) -> bool {
    match applies(key) {
        Applies::Any => {
            matches!(key, "type" | "enum" | "const" | "anyOf" | "$defs" | "$ref")
        }
        _ => key != "prefixItems",
    }
}

impl<'a> Compiler<'a> {
    /// Refuses unsupported keywords, and malformed ones that a later step
    /// would not see.
    pub(super) fn check_keys(&self, schema: &Value) -> Result<()> {
        if !json::is_object(schema) {
            return invalid("each schema must be an object");
        }
        for (key, value) in json::members(schema) {
            let key = key.as_str();
            if !supported(key)
                && !annotation(key)
                && !self.mode.ignore_unknown_keys
                && !(key == "oneOf" && self.is_discriminated_one_of(schema)?)
            {
                return invalid(format!("unsupported keyword: {key}"));
            }
            if matches!(key, "title" | "description" | "$schema" | "$comment")
                && !json::is_string(value)
            {
                return invalid(format!("{key} must be a string"));
            }
            if key == "anyOf" && json::items(value).is_empty() {
                return invalid("anyOf needs at least one branch");
            }
        }
        Ok(())
    }

    /// A const or enum without a type takes the types of its values, as JSON
    /// Schema allows: a branch per tool often names its tool `{"const":"t3"}`.
    /// Keywords for other types do not apply to those values and are dropped,
    /// so `{"const":5,"minLength":2}` is the number 5. Other schemas are
    /// returned as they are.
    pub(super) fn value_typed(&self, schema: &'a Value) -> Result<&'a Value> {
        if !json::is_object(schema)
            || json::has(schema, "type")
            || !json::has_any(schema, &["const", "enum"])
        {
            return Ok(schema);
        }
        self.work.copy(schema)?;
        let listed = schema.get("enum").map_or(&[][..], json::items);
        let mut names: Vec<(&str, Applies)> = Vec::new();
        for value in schema.get("const").into_iter().chain(listed) {
            let name = match value {
                Value::Object(_) => ("object", Applies::Object),
                Value::Array(_) => ("array", Applies::Array),
                Value::String(_) => ("string", Applies::String),
                Value::Number(_) => ("number", Applies::Number),
                Value::Bool(_) => ("boolean", Applies::Any),
                Value::Null => ("null", Applies::Any),
            };
            if !names.contains(&name) {
                names.push(name);
            }
        }
        if names.is_empty() {
            return Ok(schema);
        }
        let mut typed = json::filtered(schema, |key| {
            let applies = applies(key);
            applies == Applies::Any || names.iter().any(|&(_, listed)| listed == applies)
        })?;
        let mut names: Vec<Value> =
            names.into_iter().map(|(name, _)| Value::String(name.to_owned())).collect();
        let kind = if names.len() == 1 { names.remove(0) } else { Value::Array(names) };
        json::set(&mut typed, "type", kind)?;
        self.derived.keep(typed)
    }
}
