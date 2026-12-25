//! Which tool parameters are text and how others nest as elements, as
//! llama.cpp's schema reader decides it.

use std::collections::HashSet;

use gufo_json::Value;

use super::arena::Store;
use super::keys::{Applies, applies};
use super::{Compiler, MAX_DEPTH as MAX_JSON_DEPTH};
use crate::error::{Result, supported};
use crate::grammar::Sequence;
use crate::json;
use crate::syntax::TaggedArguments;
use crate::work::Work;

/// llama.cpp's COMMON_RECURSIVE_LIMIT; deeper schemas are not strings, and
/// deeper values are JSON.
const MAX_DEPTH: usize = 64;

/// How a value is written between its tags.
pub enum Plan<'a> {
    Text,
    /// JSON the schema admits; any JSON without one.
    Json(Option<&'a Value>),
    /// One of several spellings.
    Choice(Vec<Plan<'a>>),
    /// Nested elements.
    Elements(Vec<Element<'a>>),
}

pub struct Element<'a> {
    tag: String,
    required: bool,
    value: Plan<'a>,
}

/// The string formats llama.cpp's schema reader knows.
fn has_string_format(schema: &Value) -> bool {
    matches!(
        schema.get("format").map(json::text),
        Some(
            "date"
                | "time"
                | "date-time"
                | "uuid"
                | "uuid1"
                | "uuid2"
                | "uuid3"
                | "uuid4"
                | "uuid5"
        )
    )
}

fn has_properties(schema: &Value) -> bool {
    json::has(schema, "properties")
        || schema.get("additionalProperties").is_some_and(|extra| extra.as_bool() != Some(true))
}

/// `schema` as llama.cpp reads it with no constraint at all.
fn is_unconstrained(schema: &Value) -> bool {
    const KEYS: [&str; 13] = [
        "$ref",
        "oneOf",
        "anyOf",
        "type",
        "const",
        "enum",
        "allOf",
        "items",
        "prefixItems",
        "pattern",
        "minLength",
        "maxLength",
        "properties",
    ];
    match schema {
        Value::Bool(any) => *any,
        Value::Object(_) => {
            !json::has_any(schema, &KEYS) && !has_properties(schema) && !has_string_format(schema)
        }
        _ => false,
    }
}

/// Whether a value of the schema can be a string, so that its tag holds text.
pub fn may_be_string(root: &Value, schema: &Value, work: &Work) -> Result<bool> {
    StringCheck { root, work, visited: HashSet::new() }.check(schema, None, 1)
}

struct StringCheck<'a> {
    root: &'a Value,
    work: &'a Work,
    visited: HashSet<*const Value>,
}

impl StringCheck<'_> {
    /// With `kind`, for one alternative of the schema's type list.
    fn check(&mut self, schema: &Value, kind: Option<&Value>, depth: usize) -> Result<bool> {
        if depth > MAX_DEPTH || !json::is_object(schema) {
            return Ok(false);
        }
        self.work.search(schema)?;
        if kind.is_none() {
            if let Some(reference) = schema.get("$ref") {
                // A cycle is taken as not a string, as in llama.cpp.
                let target = supported(json::reference(self.root, reference, self.work))?;
                let Some(target) = target else { return Ok(false) };
                let key = std::ptr::from_ref(target);
                if !self.visited.insert(key) {
                    return Ok(false);
                }
                let result = self.check(target, None, depth + 1)?;
                self.visited.remove(&key);
                return Ok(result);
            }
            if let Some(choices) = schema.get("oneOf").or_else(|| schema.get("anyOf")) {
                for choice in json::items(choices) {
                    if self.check(choice, None, depth + 1)? {
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
            if let Some(Value::Array(kinds)) = schema.get("type") {
                for kind in kinds {
                    if json::is_string(kind) && self.check(schema, Some(kind), depth + 1)? {
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
        }
        if let Some(constant) = schema.get("const") {
            return Ok(json::is_string(constant));
        }
        if let Some(listed) = schema.get("enum") {
            let Value::Array(values) = listed else { return Ok(false) };
            self.work.search(listed)?;
            return Ok(values.iter().any(json::is_string));
        }
        let all_of = json::has(schema, "allOf");
        match kind.or_else(|| schema.get("type")).map_or("", json::text) {
            "string" if !all_of => Ok(true),
            "object" | "" if has_properties(schema) => Ok(false),
            "string" | "object" | "" if all_of => self.check_parts(schema, depth),
            "" => Ok(!json::has_any(schema, &["items", "prefixItems"])
                && (json::has_any(schema, &["pattern", "minLength", "maxLength"])
                    || has_string_format(schema))),
            _ => Ok(false),
        }
    }

    /// Every constraining part of an `allOf` allows a string, and one does.
    fn check_parts(&mut self, schema: &Value, depth: usize) -> Result<bool> {
        let Some(listed @ Value::Array(parts)) = schema.get("allOf") else { return Ok(false) };
        self.work.search(listed)?;
        let mut any = false;
        for part in parts {
            self.work.search(part)?;
            if is_unconstrained(part) {
                continue;
            }
            if !self.check(part, None, depth + 1)? {
                return Ok(false);
            }
            any = true;
        }
        Ok(any)
    }
}

/// How the value of `schema` is written; `item` tags the items of an array.
pub fn plan<'a>(
    root: &Value,
    schema: &'a Value,
    item: &[u8],
    derived: &Store<'a>,
    work: &Work,
) -> Result<Plan<'a>> {
    Planner { root, item: &String::from_utf8_lossy(item), derived, work }.plan(schema, 0)
}

struct Planner<'p, 'a> {
    root: &'p Value,
    item: &'p str,
    derived: &'p Store<'a>,
    work: &'p Work,
}

impl<'a> Planner<'_, 'a> {
    fn plan(&self, schema: &'a Value, depth: usize) -> Result<Plan<'a>> {
        let nested = |schema: &'a Value| self.plan(schema, depth + 1);
        if may_be_string(self.root, schema, self.work)? {
            return Ok(Plan::Text);
        }
        if !json::is_object(schema) {
            return Ok(Plan::Json(None));
        }
        self.work.search(schema)?;
        // A reference, an intersection, a const or enum, a tuple, an object
        // without declared properties and a scalar are JSON, as in llama.cpp,
        // whose value_of follows no reference.
        let whole = Ok(Plan::Json(Some(schema)));
        if depth > MAX_DEPTH || json::has(schema, "$ref") {
            return whole;
        }
        if let Some(Value::Array(choices)) = schema.get("oneOf").or_else(|| schema.get("anyOf")) {
            return choices.iter().map(nested).collect::<Result<_>>().map(Plan::Choice);
        }
        if let Some(Value::Array(kinds)) = schema.get("type") {
            // {"type": ["a", "b"], ...} is {"anyOf": [{"type": "a", ...}, ...]}.
            return kinds
                .iter()
                .map(|kind| nested(self.derived.keep(self.one_type(schema, kind)?)?))
                .collect::<Result<_>>()
                .map(Plan::Choice);
        }
        if json::has_any(schema, &["const", "enum"]) {
            return whole;
        }
        let kind = schema.get("type").map_or("", json::text);
        let all_of = json::has(schema, "allOf");
        let object = match kind {
            "object" => has_properties(schema) || !all_of,
            "" => has_properties(schema),
            _ => false,
        };
        if object {
            let properties = schema.get("properties").map_or(&[][..], json::members);
            if properties.is_empty() {
                return whole;
            }
            let mut required = HashSet::new();
            if let Some(listed @ Value::Array(names)) = schema.get("required") {
                self.work.copy(listed)?;
                required.extend(names.iter().filter_map(Value::as_str));
            }
            return properties
                .iter()
                .map(|(name, property)| {
                    Ok(Element {
                        tag: name.clone(),
                        required: required.contains(name.as_str()),
                        value: nested(property)?,
                    })
                })
                .collect::<Result<_>>()
                .map(Plan::Elements);
        }
        // "items" wins over "prefixItems"; a list of schemas is a tuple.
        let items = schema.get("items").or_else(|| schema.get("prefixItems"));
        let array = kind == "array" || (kind.is_empty() && !all_of && items.is_some());
        if !array || items.is_some_and(json::is_array) {
            return whole;
        }
        let value = items.map_or(Ok(Plan::Json(None)), nested)?;
        Ok(Plan::Elements(vec![Element { tag: self.item.to_owned(), required: false, value }]))
    }

    /// `schema` for one of its types: each type reads only its own keywords, as
    /// llama.cpp's builders do.
    fn one_type(&self, schema: &Value, kind: &Value) -> Result<Value> {
        let mut alternative = self.work.filtered(schema, |key| match applies(key) {
            Applies::Any => true,
            Applies::Object => json::text(kind) == "object",
            Applies::Array => json::text(kind) == "array",
            Applies::Number => matches!(json::text(kind), "integer" | "number"),
            Applies::String => json::text(kind) == "string",
        })?;
        json::set(&mut alternative, "type", kind.clone())?;
        Ok(alternative)
    }
}

impl<'a> Compiler<'a> {
    pub(super) fn xml_value(
        &self,
        plan: &Plan<'a>,
        tags: &TaggedArguments,
        close: &[u8],
    ) -> Result<u32> {
        let r = &self.rules;
        let elements = match plan {
            Plan::Text => return self.any_raw_text(close),
            Plan::Json(Some(schema)) => return self.visit(schema, 1),
            Plan::Json(None) => return self.generic_value(MAX_JSON_DEPTH),
            Plan::Choice(choices) => {
                let choices = choices.iter().map(|choice| self.xml_value(choice, tags, close));
                return r.alt(&choices.collect::<Result<Vec<u32>>>()?);
            }
            Plan::Elements(elements) => elements,
        };
        let (mut required, mut optional) = (Sequence::new(), Sequence::new());
        for Element { tag, required: is_required, value } in elements {
            let end = tags.close(tag);
            let element = r.seq(vec![
                r.literal([&tags.parameter_open, tag.as_bytes(), &tags.raw_value_open].concat())?,
                self.xml_value(value, tags, &end)?,
                r.literal(&end)?,
            ])?;
            if !is_required {
                optional.push(element);
                continue;
            }
            if !required.is_empty() {
                required.push(self.space()?);
            }
            required.push(element);
        }
        if !optional.is_empty() {
            let more = r.seq(vec![self.space()?, r.alt(&optional)?])?;
            required.push(r.repeat(more)?);
        }
        required.push(self.space()?);
        r.seq(required)
    }

    /// llama.cpp's SPACE_RULE: empty, one space, or 1-2 newlines followed by
    /// up to 20 spaces or tabs.
    fn space(&self) -> Result<u32> {
        if let Some(space) = self.space.get() {
            return Ok(space);
        }
        let r = &self.rules;
        let space = r.alt(&[
            r.seq(vec![])?,
            r.literal(" ")?,
            r.seq(vec![
                r.alt(&[r.literal("\n")?, r.literal("\n\n")?])?,
                r.at_most(r.class(b" \t")?, 20)?,
            ])?,
        ])?;
        self.space.set(Some(space));
        Ok(space)
    }
}
