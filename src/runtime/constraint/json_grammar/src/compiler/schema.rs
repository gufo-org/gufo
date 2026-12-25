//! The rules of one schema.

use gufo_json::Value;

use super::keys::{Applies, NUMBER_BOUNDS, applies};
use super::values::has_type;
use super::{Compiler, MAX_DEPTH, MAX_NESTED_REFERENCES, NESTED_REFERENCES, byte};

use crate::error::{Result, empty, invalid, possible};
use crate::json;
use crate::lexeme::StringKeywords;
use std::sync::Arc;

const TYPES: [&str; 7] = ["object", "array", "string", "integer", "number", "boolean", "null"];

fn characters(text: &str) -> usize {
    text.chars().count()
}

impl<'a> Compiler<'a> {
    pub(super) fn visit(&self, schema: &'a Value, depth: usize) -> Result<u32> {
        let key = std::ptr::from_ref(schema);
        if let Some(&known) = self.compiled.borrow().get(&key) {
            return Ok(known);
        }
        let id = self.rules.rule(vec![])?;
        self.compiled.borrow_mut().insert(key, id);
        // A schema without values stays a rule without alternatives.
        if let Some(body) = possible(self.visit_body(schema, depth))? {
            self.rules.set(id, vec![vec![body]]);
        }
        Ok(id)
    }

    pub(super) fn count_strings(&self, text: &str) -> Result<()> {
        self.string_characters.set(self.string_characters.get() + characters(text));
        if self.string_characters.get() > 120_000 {
            return invalid(
                "property/definition names and enum/const strings exceed 120000 characters",
            );
        }
        Ok(())
    }

    fn count_value_strings(&self, value: &Value) -> Result<()> {
        match value {
            Value::String(text) => self.count_strings(text),
            Value::Array(items) => items.iter().try_for_each(|item| self.count_value_strings(item)),
            _ => json::members(value).iter().try_for_each(|(name, item)| {
                self.count_strings(name)?;
                self.count_value_strings(item)
            }),
        }
    }

    fn visit_body(&self, schema: &'a Value, depth: usize) -> Result<u32> {
        if !json::is_object(schema) {
            return invalid("each schema must be an object");
        }
        if depth > MAX_DEPTH {
            return invalid("maximum schema depth is 16");
        }
        self.work.search(schema)?;
        self.check_keys(schema)?;
        if let Some(definitions) = schema.get("$defs") {
            if !json::is_object(definitions) {
                return invalid("$defs must be an object");
            }
            for (name, value) in json::members(definitions) {
                self.count_strings(name)?;
                self.visit(value, depth)?;
            }
        }
        // A discriminated oneOf is its anyOf; `check_keys` refused any other
        // oneOf unless unknown keys are ignored.
        if self.is_discriminated_one_of(schema)?
            && let Some(one) = schema.get("oneOf")
        {
            let mut any = self.work.without(schema, &["oneOf", "$defs"])?;
            self.work.copy(one)?;
            json::set(&mut any, "anyOf", one.clone())?;
            return self.visit(self.derived.keep(any)?, depth);
        }
        if let Some(reference) = schema.get("$ref") {
            return self.visit_reference(schema, reference, depth);
        }
        if let Some(any) = schema.get("anyOf") {
            let siblings = self.constraints(schema, &["anyOf", "$defs"])?;
            let mut branches = Vec::new();
            for branch in json::items(any) {
                let branch = if json::size(&siblings) == 0 {
                    branch
                } else {
                    // The shared properties come first, as the schema
                    // declares them.
                    match possible(self.intersect(&siblings, branch))? {
                        Some(both) => self.derived.keep(both)?,
                        None => continue,
                    }
                };
                branches.push(self.visit(branch, depth + 1)?);
            }
            return self.rules.alt(&branches);
        }
        let typed = self.value_typed(schema)?;
        if !std::ptr::eq(typed, schema) {
            return self.visit(typed, depth);
        }
        // An unconstrained leaf is a valid JSON Schema, not a reason to
        // discard the requirements on its containing array or object.
        if !json::has(schema, "type")
            && self.mode.tool
            && !self.mode.strict
            && self.is_unconstrained(schema, &[])?
        {
            return self.generic_value(MAX_DEPTH - depth);
        }
        let types = listed_types(schema)?;
        self.check_applicable(schema, &types)?;
        if json::has_any(schema, &["enum", "const"]) {
            return self.finite(schema, &types, depth);
        }
        let mut alternatives = Vec::new();
        for name in types {
            // An impossible type must not discard the other alternatives.
            alternatives.extend(possible(self.typed(schema, name, depth))?);
        }
        self.rules.alt(&alternatives)
    }

    fn visit_reference(&self, schema: &'a Value, reference: &Value, depth: usize) -> Result<u32> {
        // References add no schema depth, so they are counted on their own.
        if self.nested_references.get() >= MAX_NESTED_REFERENCES {
            return invalid(NESTED_REFERENCES);
        }
        let siblings = self.constraints(schema, &["$ref", "$defs"])?;
        let mut target = self.reference(reference)?;
        if json::size(&siblings) != 0 {
            target = self.derived.keep(self.intersect(target, &siblings)?)?;
        }
        self.nested_references.set(self.nested_references.get() + 1);
        let visited = self.visit(target, depth);
        self.nested_references.set(self.nested_references.get() - 1);
        visited
    }

    fn check_applicable(&self, schema: &Value, types: &[&str]) -> Result<()> {
        for (key, _) in json::members(schema) {
            let (admitted, reason) = match applies(key) {
                Applies::Object => {
                    (types.contains(&"object"), "object keyword on a non-object schema")
                }
                Applies::Array => (
                    types.contains(&"array") || key == "prefixItems",
                    "array keyword on a non-array schema",
                ),
                Applies::Number => (
                    types.contains(&"integer") || types.contains(&"number"),
                    "numeric constraint on a non-numeric schema",
                ),
                Applies::String => (
                    types.contains(&"string") || (self.mode.ignore_unknown_keys && key == "format"),
                    "string constraint on a non-string schema",
                ),
                Applies::Any => continue,
            };
            if !admitted {
                return invalid(reason);
            }
        }
        Ok(())
    }

    /// The enum or const values that the rest of the schema admits.
    fn finite(&self, schema: &'a Value, types: &[&str], depth: usize) -> Result<u32> {
        // Validate the entire underlying schema even when the finite choices
        // would otherwise hide malformed properties, items or predicates.
        let base = self.work.without(schema, &["enum", "const", "$defs"])?;
        let base = self.derived.keep(base)?;
        self.visit(base, depth)?;
        let constant = schema.get("const");
        let values = match (schema.get("enum"), constant) {
            (Some(listed @ Value::Array(values)), _) if !values.is_empty() => {
                self.work.copy(listed)?;
                values.as_slice()
            }
            (Some(_), _) => return invalid("enum must be a nonempty array"),
            (None, constant) => constant.map_or(&[][..], std::slice::from_ref),
        };
        self.enum_values.set(self.enum_values.get() + values.len());
        if self.enum_values.get() > 1000 {
            return invalid("maximum enum/const value count is 1000");
        }
        let mut choices = Vec::new();
        let mut enum_characters = 0;
        for value in values {
            self.count_value_strings(value)?;
            if !types.iter().any(|name| has_type(value, name)) {
                return invalid("enum/const value does not match its type");
            }
            if let Value::String(text) = value {
                enum_characters += characters(text);
                if values.len() > 250 && enum_characters > 15_000 {
                    return invalid(
                        "an enum with more than 250 entries is limited to 15000 string characters",
                    );
                }
            }
            if let Some(constant) = constant
                && !self.work.equal(value, constant)?
            {
                continue;
            }
            if let Some(value) = possible(self.admitted(base, value))?.flatten() {
                choices.extend(possible(self.value_literal(&value, depth == 1))?);
            }
        }
        if choices.is_empty() {
            return empty("enum/const has no value satisfying its constraints");
        }
        self.rules.alt(&choices)
    }

    /// The values of one of the schema's types.
    fn typed(&self, schema: &'a Value, name: &str, depth: usize) -> Result<u32> {
        let has_multiple = json::has(schema, "multipleOf");
        match name {
            "object" => self.object(schema, depth),
            "array" => self.array(schema, depth),
            "integer" if !has_multiple => self.integer(schema),
            "integer" | "number" if has_multiple || json::has_any(schema, &NUMBER_BOUNDS) => {
                let number = self.number(schema, name == "integer")?;
                Ok(self.rules.lexeme(Arc::new(number)))
            }
            "string" if StringKeywords::constrain(schema) => {
                self.string_value(&self.string_keywords(schema)?, depth == 1)
            }
            _ => self.primitive(name, depth == 1),
        }
    }

    fn array(&self, schema: &'a Value, depth: usize) -> Result<u32> {
        let items = match schema.get("items") {
            Some(items) => items,
            // Best effort reads a missing items schema as any value, like
            // `items: {}`: one untyped array must not drop the rest of a
            // tool's arguments.
            None if self.mode.ignore_unknown_keys => self.any_item()?,
            None => return invalid("arrays require an items schema"),
        };
        let bound = |key: &str, otherwise: usize| {
            let Some(value) = schema.get(key) else { return Ok(otherwise) };
            let number = json::double(value);
            if !json::is_number(value)
                || !(0.0..=f64::from(u32::MAX)).contains(&number)
                || number.floor() != number
            {
                return invalid("array bounds must be nonnegative 32-bit integers");
            }
            Ok(number as usize)
        };
        let minimum = bound("minItems", 0)?;
        let maximum = bound("maxItems", u32::MAX as usize)?;
        if minimum > maximum {
            return empty("minItems exceeds maxItems");
        }
        let item = self.visit(items, depth + 1)?;
        let (r, ws) = (&self.rules, self.base.ws);
        if maximum == 0 {
            return r.seq(vec![byte(b'['), ws, byte(b']')]);
        }
        let additional = r.seq(vec![ws, byte(b','), ws, item])?;
        let required = minimum.saturating_sub(1);
        let tail = if json::has(schema, "maxItems") {
            r.at_most(additional, maximum - required - 1)?
        } else {
            r.repeat(additional)?
        };
        let mut members = r.seq(vec![item, r.exactly(additional, required)?, tail])?;
        if minimum == 0 {
            members = r.optional(members)?;
        }
        r.seq(vec![byte(b'['), ws, members, ws, byte(b']')])
    }

    /// The schema `{}`, one for every use.
    fn any_item(&self) -> Result<&'a Value> {
        if let Some(any) = self.any.get() {
            return Ok(any);
        }
        let any = self.derived.keep(json::object([])?)?;
        self.any.set(Some(any));
        Ok(any)
    }
}

/// The schema's types, which are few: each is known and listed once.
fn listed_types(schema: &Value) -> Result<Vec<&str>> {
    match schema.get("type") {
        Some(Value::String(name)) => Ok(vec![name]),
        // Like llama.cpp, each listed type contributes an alternative.
        Some(Value::Array(names)) if !names.is_empty() => {
            let mut types = Vec::with_capacity(names.len().min(TYPES.len()));
            for name in names {
                let Value::String(name) = name else {
                    return invalid("type members must be strings");
                };
                if !TYPES.contains(&name.as_str()) {
                    return invalid("unsupported or missing type");
                }
                if types.contains(&name.as_str()) {
                    return invalid("type members must be unique");
                }
                types.push(name.as_str());
            }
            Ok(types)
        }
        _ => invalid("type must be a string or nonempty type array"),
    }
}
