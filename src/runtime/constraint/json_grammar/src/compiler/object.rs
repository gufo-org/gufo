//! Objects: declared members in schema order, or any order at a call's root,
//! then extra ones.

use std::collections::BTreeSet;

use gufo_json::Value;

use super::values::{excluding, is_identifier};
use super::{Compiler, MAX_DEPTH, byte, classify};
use crate::error::{Result, invalid};
use crate::grammar::Sequence;
use crate::json;
use crate::lexeme::StringKeywords;

/// Rules for the start of an object and for the place after a member, where a
/// comma is needed.
type Next = [u32; 2];

struct Members {
    names: Vec<String>,
    rules: Vec<u32>,
    /// Indices of the required ones, ascending.
    required: Vec<usize>,
}

impl<'a> Compiler<'a> {
    pub(super) fn object(&self, schema: &'a Value, depth: usize) -> Result<u32> {
        let r = &self.rules;
        let ws = self.base.ws;
        let properties = schema.get("properties");
        let additional = schema.get("additionalProperties");
        let best_effort = self.mode.ignore_unknown_keys;
        let open_objects = self.mode.tool && !self.mode.strict || self.mode.open_response_objects;
        // As in llama.cpp common/json-schema.cpp, an object declaring
        // properties without additionalProperties stays closed, including
        // nested tool values. Otherwise a misspelled key can become an
        // unbounded string (#1126).
        let closed = classify::closed_properties(schema, best_effort)
            || (open_objects
                && additional.is_none()
                && properties.is_some()
                && !(best_effort && classify::admits_extra_properties(schema)));
        if properties.is_some_and(|properties| !json::is_object(properties))
            || additional.is_some_and(|extra| !json::is_object(extra) && extra.as_bool().is_none())
        {
            return invalid("invalid object properties or additionalProperties");
        }
        if !closed && !open_objects {
            return invalid("objects require properties and additionalProperties: false");
        }
        let keywords = self.values.keyword_root && depth == 0;
        if keywords && !closed {
            return invalid("keyword arguments need a closed parameter object");
        }
        let count = properties.map_or(0, json::size);
        self.properties.set(self.properties.get() + count);
        if self.properties.get() > 5000 {
            return invalid("maximum property count is 5000");
        }
        let required = self.required_names(schema, count)?;
        // Two suffix states represent whether a comma is needed. Optional
        // fields remain in schema order without enumerating every subset.
        let mut suffix = [r.seq(vec![])?, r.seq(vec![])?];
        if !closed {
            // Open-object approach: llama.cpp common/json-schema-to-grammar.cpp
            // at e358d59178377be4c58ba567925e05faadbccb57. Retain declared
            // field schemas and allow extra keys after them. Exclude declared
            // names from the wildcard rule: otherwise an extra, incorrectly
            // typed duplicate could overwrite the validated field. Match
            // decoded Unicode so JSON escapes cannot bypass the exclusion.
            let declared =
                || properties.map_or(&[][..], json::members).iter().map(|(name, _)| name.as_str());
            let key = if self.values.bare_keys {
                self.bare_key(declared().collect::<BTreeSet<_>>().into_iter())?
            } else if count != 0 {
                let pattern = excluding(declared(), "");
                self.string_value(&StringKeywords::pattern(pattern.as_bytes()), false)?
            } else {
                self.base.key
            };
            let value = match self.extra_property_schema(schema) {
                Some(extra) => self.visit(extra, depth + 1)?,
                None => self.generic_value(MAX_DEPTH - depth)?,
            };
            let member = r.seq(vec![key, ws, byte(b':'), ws, value])?;
            let tail = r.repeat(r.seq(vec![ws, byte(b','), ws, member])?)?;
            suffix = [r.optional(r.seq(vec![member, tail])?)?, tail];
        }
        let mut members = Members { names: Vec::new(), rules: Vec::new(), required: Vec::new() };
        for (name, value) in self.ordered_members(properties.unwrap_or(&Value::Null))? {
            self.count_strings(name)?;
            if required.contains(name) {
                members.required.push(members.rules.len());
            }
            if keywords && !is_identifier(name) {
                return invalid("property name cannot be written as a keyword argument");
            }
            members.names.push(name.to_owned());
            let key = self.key_literal(name, keywords)?;
            let space = || if keywords { r.seq(vec![]) } else { Ok(ws) };
            let assign = byte(if keywords { b'=' } else { b':' });
            let member = vec![key, space()?, assign, space()?, self.visit(value, depth + 1)?];
            members.rules.push(r.seq(member)?);
        }
        let body = if self.values.any_order_root && depth == 0 && closed && !keywords {
            self.any_order_members(&members.names, &members.rules, &required)?
        } else {
            self.schema_order_members(&members, suffix)?
        };
        if keywords {
            return r.seq(vec![body]);
        }
        r.seq(vec![byte(b'{'), ws, body, ws, byte(b'}')])
    }

    fn required_names<'v>(&self, schema: &'v Value, count: usize) -> Result<BTreeSet<&'v str>> {
        let mut required = BTreeSet::new();
        if let Some(listed) = schema.get("required") {
            let Value::Array(names) = listed else {
                return invalid("required must be an array");
            };
            match schema.get("properties") {
                Some(properties) => self.work.names(properties, listed)?,
                None => self.work.names(&Value::Null, listed)?,
            }
            for name in names {
                let declared = schema
                    .get("properties")
                    .zip(name.as_str())
                    .is_some_and(|(properties, name)| json::has(properties, name));
                if !declared || !required.insert(json::text(name)) {
                    return invalid("required contains an unknown or duplicate property");
                }
            }
        }
        if self.mode.strict && required.len() != count {
            return invalid("strict schemas require every property (use null for optional values)");
        }
        Ok(required)
    }

    /// Members in schema order, or the required ones first; `suffix` follows.
    fn schema_order_members(&self, members: &Members, suffix: Next) -> Result<u32> {
        let ws = self.base.ws;
        let step = |comma: usize, member: u32, next: u32| -> Sequence {
            if comma == 0 { vec![member, next] } else { vec![ws, byte(b','), ws, member, next] }
        };
        // Index 0 starts the object; index 1 follows a member.
        let both = |rule: &dyn Fn(usize) -> Vec<Sequence>| -> Result<Next> {
            Ok([self.rules.rule(rule(0))?, self.rules.rule(rule(1))?])
        };
        let Members { rules: members, required, .. } = members;
        let is_required = |index: &usize| required.binary_search(index).is_ok();
        // after[p]: members from p onwards in schema order, then extra keys.
        let mut after = vec![suffix; members.len() + 1];
        for p in (0..members.len()).rev() {
            let next = after[p + 1];
            after[p] = both(&|comma| {
                let mut rule = vec![step(comma, members[p], next[1])];
                if !is_required(&p) {
                    rule.push(vec![next[comma]]);
                }
                rule
            })?;
        }
        // llama.cpp common/json-schema-to-grammar.cpp _build_object_rule
        // writes required properties first, then optional ones in schema
        // order. Accept both orders. They differ only when optional "early"
        // members precede the last required one: after every required member,
        // one of those selects llama.cpp's order. Each choice depends on the
        // next key, so a value is never matched twice and the rules stay
        // linear in the member count.
        let last = match required.last() {
            Some(&last) if last + 1 != required.len() => last,
            _ => return Ok(after[0][0]),
        };
        let early: Vec<usize> = (0..last).filter(|p| !is_required(p)).collect();
        // any_early: early members from one onwards in order, then the
        // members after `last`; some_early reads at least one early member.
        let mut any_early = after[last + 1];
        let mut some_early: Option<Next> = None;
        for &p in early.iter().rev() {
            // The rules of the two alternate.
            let mut next = ([0; 2], [0; 2]);
            for comma in 0..2 {
                let read = step(comma, members[p], any_early[1]);
                next.0[comma] = self.rules.rule(vec![read.clone(), vec![any_early[comma]]])?;
                let mut rule = vec![read];
                rule.extend(some_early.map(|some| vec![some[comma]]));
                next.1[comma] = self.rules.rule(rule)?;
            }
            any_early = next.0;
            some_early = Some(next.1);
        }
        // spine: the required members read so far, with no optional member
        // yet.
        let mut spine = both(&|comma| {
            let mut rule = vec![vec![after[last + 1][comma]]];
            rule.extend(some_early.map(|some| vec![some[comma]]));
            rule
        })?;
        for (i, &end) in required.iter().enumerate().rev() {
            // Optional members between the previous required member and this
            // one continue in schema order once at least one of them is read.
            let begin = if i == 0 { 0 } else { required[i - 1] + 1 };
            let mut block: Option<Next> = None;
            for q in (begin..end).rev() {
                block = Some(both(&|comma| {
                    let mut rule = vec![step(comma, members[q], after[q + 1][1])];
                    rule.extend(block.map(|block| vec![block[comma]]));
                    rule
                })?);
            }
            spine = both(&|comma| {
                let mut rule = vec![step(comma, members[end], spine[1])];
                rule.extend(block.map(|block| vec![block[comma]]));
                rule
            })?;
        }
        Ok(spine[0])
    }
}
