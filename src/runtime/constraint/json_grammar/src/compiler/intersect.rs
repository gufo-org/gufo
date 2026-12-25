//! One schema that admits what two schemas both admit.

use gufo_json::Value;

use super::Compiler;
use super::classify::annotation;
use crate::error::{Result, empty, invalid, possible};
use crate::{json, lexeme, string, work};

/// Whether `additionalProperties` is false.
fn is_closed(schema: &Value) -> bool {
    schema.get("additionalProperties").and_then(Value::as_bool) == Some(false)
}

/// The schema of a string format.
fn format_schema(name: &str) -> Result<Value> {
    let (pattern, cap) = string::format(name.as_bytes())?;
    let mut schema = json::object([("pattern", Value::String(pattern))])?;
    if cap != u32::MAX {
        json::append(&mut schema, "maxLength", json::number(f64::from(cap))?)?;
    }
    Ok(schema)
}

/// The tighter of two bounds that differ.
fn tighter(key: &str, a: &Value, b: &Value) -> Result<Value> {
    if !json::is_number(a) || !json::is_number(b) {
        return invalid("bounds must be numbers");
    }
    let (a, b) = (json::double(a), json::double(b));
    let lower = key.starts_with("min") || key == "exclusiveMinimum";
    json::number(if (lower && a < b) || (!lower && b < a) { b } else { a })
}

/// Two schemas being merged, and the members of the result so far.
#[derive(Clone, Copy)]
struct Sides<'s> {
    left: &'s Value,
    right: &'s Value,
    merged: usize,
}

impl Compiler<'_> {
    fn common_types(&self, a: &Value, b: &Value) -> Result<Value> {
        let names = |kind: &'_ Value| match kind {
            Value::Array(names) => names.clone(),
            _ => vec![kind.clone()],
        };
        let mut common: Vec<Value> = Vec::new();
        let mut add = |name: Value| -> Result<()> {
            if !self.work.any_equal(&common, &name)? {
                common.push(name);
            }
            Ok(())
        };
        let others = names(b);
        for name in &names(a) {
            for other in &others {
                if self.work.equal(name, other)? {
                    add(name.clone())?;
                } else if matches!(
                    (json::text(name), json::text(other)),
                    ("number", "integer") | ("integer", "number")
                ) {
                    add(Value::String("integer".to_owned()))?;
                }
            }
        }
        match common.len() {
            0 => empty("schema constraints have no common type"),
            1 => Ok(common.remove(0)),
            _ => Ok(Value::Array(common)),
        }
    }

    pub(super) fn intersect(&self, left: &Value, right: &Value) -> Result<Value> {
        self.work.intersecting(|| self.intersect_at(left, right, 0))
    }

    fn intersect_at(&self, left: &Value, right: &Value, depth: u32) -> Result<Value> {
        if depth > 64 {
            return invalid("schema intersection exceeds its reference budget");
        }
        // The result holds both; members are looked up in one another.
        let properties = |schema: &Value| schema.get("properties").map_or(0, json::size) as u64;
        let members = json::size(left) as u64 * json::size(right) as u64;
        let lookups = members + (properties(left) + properties(right)).pow(2);
        self.work.charge(work::CONJUNCTION + work::SYMBOL * lookups)?;
        self.work.copy(left)?;
        self.work.copy(right)?;
        let next = depth + 1;
        self.check_keys(left)?;
        self.check_keys(right)?;
        let follow = |schema: &Value, reference: &Value| {
            let siblings = self.work.without(schema, &["$ref", "$defs"])?;
            self.intersect_at(self.reference(reference)?, &siblings, next)
        };
        if let Some(reference) = left.get("$ref") {
            return self.intersect_at(&follow(left, reference)?, right, next);
        }
        if let Some(reference) = right.get("$ref") {
            return self.intersect_at(left, &follow(right, reference)?, next);
        }
        if let Some(any) = left.get("anyOf") {
            let siblings = self.work.without(left, &["anyOf"])?;
            let siblings = self.intersect_at(&siblings, right, next)?;
            let mut branches = Vec::new();
            for branch in json::items(any) {
                branches.extend(possible(self.intersect_at(&siblings, branch, next))?);
            }
            if branches.is_empty() {
                return empty("schema intersection is empty");
            }
            return json::object([("anyOf", Value::Array(branches))]);
        }
        if json::has(right, "anyOf") {
            return self.intersect_at(right, left, next);
        }
        if let (Some(known), Some(format)) = (left.get("format"), right.get("format"))
            && !self.work.equal(known, format)?
        {
            let Value::String(name) = format else {
                return invalid("format must be a string");
            };
            // An unknown format costs no copy.
            let format = format_schema(name)?;
            let rest = self.work.without(right, &["format"])?;
            let right = self.intersect_at(&rest, &format, next)?;
            return self.intersect_at(left, &right, next);
        }
        let mut result = left.clone();
        for (key, value) in json::members(right) {
            match left.get(key) {
                Some(known) if !annotation(key) => {
                    if !self.work.equal(known, value)? {
                        let sides = Sides { left, right, merged: json::size(&result) };
                        let both = self.intersect_keyword(key, known, value, sides, next)?;
                        json::set(&mut result, key, both)?;
                    }
                }
                _ => json::set(&mut result, key, value.clone())?,
            }
        }
        if let Some(properties) = result.get("properties") {
            let permits = |schema: &Value, name: &str| {
                !is_closed(schema)
                    || schema.get("properties").is_some_and(|fields| json::has(fields, name))
            };
            let allowed =
                json::filtered(properties, |name| permits(left, name) && permits(right, name))?;
            json::set(&mut result, "properties", allowed)?;
        }
        Ok(result)
    }

    /// Both values of one keyword of `left` and `right`, which differ.
    fn intersect_keyword(
        &self,
        key: &str,
        a: &Value,
        b: &Value,
        sides: Sides<'_>,
        depth: u32,
    ) -> Result<Value> {
        // For adding to a list of the merged schema.
        let add = || self.work.charge(work::SYMBOL * sides.merged as u64);
        match key {
            "minimum" | "exclusiveMinimum" | "minLength" | "minItems" | "maximum"
            | "exclusiveMaximum" | "maxLength" | "maxItems" => tighter(key, a, b),
            "multipleOf" => lexeme::common_multiple(a, b),
            "pattern" => match (a, b) {
                (Value::String(a), Value::String(b)) => {
                    Ok(Value::String(format!("(?=[\\s\\S]*(?:{a}))(?=[\\s\\S]*(?:{b}))")))
                }
                _ => invalid("pattern must be a string"),
            },
            "required" => match (a, b) {
                (Value::Array(a), Value::Array(b)) => {
                    let mut all = a.clone();
                    for name in b {
                        if !self.work.any_equal(a, name)? {
                            add()?;
                            all.push(name.clone());
                        }
                    }
                    Ok(Value::Array(all))
                }
                _ => invalid("required must be an array"),
            },
            "enum" => match (a, b) {
                (Value::Array(a), Value::Array(b)) => {
                    let mut common = Vec::new();
                    for item in a {
                        if self.work.equals_any(item, b)? {
                            add()?;
                            common.push(item.clone());
                        }
                    }
                    if common.is_empty() {
                        return empty("enum intersection is empty");
                    }
                    Ok(Value::Array(common))
                }
                _ => invalid("enum must be an array"),
            },
            "type" => self.common_types(a, b),
            "items" => self.intersect_at(a, b, depth),
            "properties" => {
                if !json::is_object(a) || !json::is_object(b) {
                    return invalid("properties must be an object");
                }
                let mut properties = json::object([])?;
                for (name, child) in json::members(a) {
                    if let Some(other) = b.get(name) {
                        let child = self.intersect_at(child, other, depth)?;
                        json::append(&mut properties, name, child)?;
                    } else if !is_closed(sides.right) {
                        json::append(&mut properties, name, child.clone())?;
                    }
                }
                for (name, child) in json::members(b) {
                    if !is_closed(sides.left) && !json::has(a, name) {
                        json::append(&mut properties, name, child.clone())?;
                    }
                }
                Ok(properties)
            }
            "const" => empty("const intersection is empty"),
            _ => invalid(format!("incompatible schema constraints for {key}")),
        }
    }
}
