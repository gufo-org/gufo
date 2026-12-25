//! Values of any schema, finite values, strings and keys in the value syntax.

use std::rc::Rc;
use std::sync::Arc;

use gufo_json::Value;

use super::{Compiler, MAX_DEPTH, byte, classify};
use crate::error::{Result, invalid, possible};
use crate::lexeme::{Lexeme, QuotedString, StringKeywords};
use crate::{json, work};

/// The bytes of `text` as a pattern matches them.
pub fn regex_literal(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for c in text.chars() {
        if u32::from(c) < 0x20 {
            result += &format!("\\x{:02x}", u32::from(c));
            continue;
        }
        if "^$\\.*+?()[]{}|/".contains(c) {
            result.push('\\');
        }
        result.push(c);
    }
    result
}

/// `rest` for every name but `names`.
pub fn excluding<'n>(names: impl Iterator<Item = &'n str>, rest: &str) -> String {
    let names: Vec<String> = names.map(regex_literal).collect();
    if names.is_empty() {
        return format!("^{rest}");
    }
    format!("^(?!(?:{})$){rest}", names.join("|"))
}

pub fn has_type(value: &Value, name: &str) -> bool {
    match name {
        "object" => json::is_object(value),
        "array" => json::is_array(value),
        "string" => json::is_string(value),
        "boolean" => matches!(value, Value::Bool(_)),
        "null" => matches!(value, Value::Null),
        "number" => json::is_number(value),
        "integer" => json::is_number(value) && json::double(value).floor() == json::double(value),
        _ => false,
    }
}

pub fn is_identifier(name: &str) -> bool {
    !name.starts_with(|c: char| c.is_ascii_digit())
        && !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

impl<'a> Compiler<'a> {
    fn keyword_quote(&self) -> &str {
        str::from_utf8(&self.values.string_close).unwrap_or_default()
    }

    pub(super) fn generic_value(&self, depth: usize) -> Result<u32> {
        if let Some(&known) = self.generic_values.borrow().get(&depth) {
            return Ok(known);
        }
        let mut alternatives =
            vec![self.base.string, self.base.number, self.base.boolean, self.base.null];
        if depth != 0 {
            alternatives.push(self.generic_array(depth)?);
            alternatives.push(self.generic_object(depth)?);
        }
        let value = self.rules.alt(&alternatives)?;
        self.generic_values.borrow_mut().insert(depth, value);
        Ok(value)
    }

    pub(super) fn generic_array(&self, depth: usize) -> Result<u32> {
        let (r, ws) = (&self.rules, self.base.ws);
        let value = self.generic_value(depth - 1)?;
        let tail = r.repeat(r.seq(vec![ws, byte(b','), ws, value])?)?;
        let members = r.optional(r.seq(vec![value, tail])?)?;
        r.seq(vec![byte(b'['), ws, members, ws, byte(b']')])
    }

    pub(super) fn generic_object(&self, depth: usize) -> Result<u32> {
        let (r, ws) = (&self.rules, self.base.ws);
        let value = self.generic_value(depth - 1)?;
        let member = r.seq(vec![self.base.key, ws, byte(b':'), ws, value])?;
        let tail = r.repeat(r.seq(vec![ws, byte(b','), ws, member])?)?;
        let members = r.seq(vec![member, tail])?;
        r.seq(vec![byte(b'{'), ws, r.optional(members)?, ws, byte(b'}')])
    }

    /// Any keyword arguments: identifiers, `=`, any JSON value.
    pub(super) fn generic_keywords(&self) -> Result<u32> {
        let (r, ws) = (&self.rules, self.base.ws);
        let key = StringKeywords::pattern(b"^[A-Za-z_][A-Za-z0-9_]*$");
        let key = r.lexeme(self.raw_string(&key, b"=")?);
        // A root value may also be written as Python does.
        let json_value = self.generic_value(MAX_DEPTH)?;
        let value = r.alt(&[
            json_value,
            self.python_string(&StringKeywords::ANY)?,
            r.literal("True")?,
            r.literal("False")?,
            r.literal("None")?,
        ])?;
        let member = r.seq(vec![key, byte(b'='), value])?;
        let tail = r.repeat(r.seq(vec![ws, byte(b','), ws, member])?)?;
        r.optional(r.seq(vec![member, tail])?)
    }

    /// A quoted root string as raw text, so it cannot hold its own quote.
    fn python_string(&self, keywords: &StringKeywords<'_>) -> Result<u32> {
        let raw = self.raw_string(keywords, &self.values.string_close)?;
        let text = self.raw_text(raw)?;
        self.rules.seq(vec![
            self.rules.literal(&self.values.string_open)?,
            text,
            self.rules.literal(&self.values.string_close)?,
        ])
    }

    /// The raw string, left out where it may be empty.
    pub(super) fn raw_text(&self, raw: Arc<Lexeme>) -> Result<u32> {
        let empty = raw.accepts_empty();
        let text = self.rules.lexeme(raw);
        if empty { self.rules.optional(text) } else { Ok(text) }
    }

    fn quoted_string(&self, keywords: &StringKeywords<'_>) -> Result<Lexeme> {
        self.work.search_size(keywords.members)?;
        self.work.charge(work::LEXEME)?;
        let context = self.context;
        Ok(Lexeme::String(QuotedString::new(keywords, Some(&context.patterns), context.sets)?))
    }

    /// A string satisfying the keywords, in the value syntax.
    pub(super) fn string_value(&self, keywords: &StringKeywords<'_>, root: bool) -> Result<u32> {
        if !self.values.string_open.is_empty() && !self.values.keyword_root {
            return self.python_string(keywords);
        }
        let json_string = self.rules.lexeme(Arc::new(self.quoted_string(keywords)?));
        if root && self.values.keyword_root {
            return self.rules.alt(&[json_string, self.python_string(keywords)?]);
        }
        Ok(json_string)
    }

    /// The first UTF-8 character of a quoted string, which no bare key begins
    /// with.
    fn string_start(&self) -> &[u8] {
        let open = &self.values.string_open;
        let length = match open.first() {
            None => return b"\"",
            Some(0..0x80) => 1,
            Some(0x80..0xe0) => 2,
            Some(0xe0..0xf0) => 3,
            Some(0xf0..) => 4,
        };
        &open[..open.len().min(length)]
    }

    fn is_bare_key(&self, name: &str) -> bool {
        const SPACE: &[u8] = b" \t\r\n\x0c\x0b";
        let name = name.as_bytes();
        !name.iter().any(|byte| b":{}[],".contains(byte))
            && name.first().is_some_and(|byte| !SPACE.contains(byte))
            && name.last().is_some_and(|byte| !SPACE.contains(byte))
            && !name.starts_with(self.string_start())
    }

    /// A dynamic bare key other than the declared names.
    pub(super) fn bare_key<'n>(&self, declared: impl Iterator<Item = &'n str>) -> Result<u32> {
        let mut start = Vec::new();
        for &byte in self.string_start() {
            if b"\\]^-[".contains(&byte) {
                start.push(b'\\');
            }
            start.push(byte);
        }
        let mut pattern = excluding(declared, "[^:{}\\[\\],\\s").into_bytes();
        pattern.extend_from_slice(&start);
        pattern.extend_from_slice(b"](?:[^:{}\\[\\],]*[^:{}\\[\\],\\s])?$");
        Ok(self.rules.lexeme(self.raw_string(&StringKeywords::pattern(&pattern), b":")?))
    }

    pub(super) fn key_literal(&self, name: &str, keyword: bool) -> Result<u32> {
        let values = &self.values;
        if keyword || (!values.keyword_root && values.bare_keys && self.is_bare_key(name)) {
            return self.rules.literal(name);
        }
        if values.keyword_root || values.string_open.is_empty() {
            return self.rules.literal(json::quoted(name)?);
        }
        if self.holds_close(name) {
            return invalid("property name cannot be written in this value syntax");
        }
        self.quoted_literal(name)
    }

    fn holds_close(&self, text: &str) -> bool {
        crate::lexeme::find(text.as_bytes(), &self.values.string_close).is_some()
    }

    fn quoted_literal(&self, text: &str) -> Result<u32> {
        let values = &self.values;
        self.rules.literal([&values.string_open, text.as_bytes(), &values.string_close].concat())
    }

    /// Members in the order the value syntax writes them.
    pub(super) fn ordered_members<'v>(
        &self,
        object: &'v Value,
    ) -> Result<Vec<(&'v str, &'v Value)>> {
        self.work.copy(object)?;
        let mut members: Vec<_> =
            json::members(object).iter().map(|(name, value)| (name.as_str(), value)).collect();
        if self.values.sorted_keys {
            members.sort_by_key(|&(name, _)| name);
        }
        Ok(members)
    }

    /// One value, spelled in the value syntax. A root value of keyword
    /// arguments may also be written as Python does.
    pub(super) fn value_literal(&self, value: &Value, root: bool) -> Result<u32> {
        let r = &self.rules;
        if root && self.values.keyword_root {
            match value {
                Value::String(text) => {
                    let mut choices = vec![r.literal(json::dump(value)?)?];
                    if !text.contains(self.keyword_quote()) && !text.contains('\\') {
                        choices.push(self.quoted_literal(text)?);
                    }
                    return r.alt(&choices);
                }
                Value::Bool(set) => {
                    let python = if *set { "True" } else { "False" };
                    return r.alt(&[r.literal(json::dump(value)?)?, r.literal(python)?]);
                }
                Value::Null => return r.alt(&[r.literal("null")?, r.literal("None")?]),
                _ => {}
            }
        }
        let ws = self.base.ws;
        let mut parts = Vec::new();
        let separate = |parts: &mut Vec<u32>, open: u8| {
            if parts.is_empty() {
                parts.extend([byte(open), ws]);
            } else {
                parts.extend([ws, byte(b','), ws]);
            }
        };
        let (open, close) = match value {
            Value::Object(_) => {
                for (name, item) in self.ordered_members(value)? {
                    separate(&mut parts, b'{');
                    parts.extend([self.key_literal(name, false)?, ws, byte(b':'), ws]);
                    parts.push(self.value_literal(item, false)?);
                }
                (b'{', b'}')
            }
            Value::Array(items) => {
                for item in items {
                    separate(&mut parts, b'[');
                    parts.push(self.value_literal(item, false)?);
                }
                (b'[', b']')
            }
            Value::String(text)
                if !self.values.string_open.is_empty() && !self.values.keyword_root =>
            {
                if self.holds_close(text) {
                    return invalid("string value cannot be written in this value syntax");
                }
                return self.quoted_literal(text);
            }
            _ => return r.literal(json::dump(value)?),
        };
        if parts.is_empty() {
            parts.extend([byte(open), ws]);
        }
        parts.extend([ws, byte(close)]);
        r.seq(parts)
    }

    pub(super) fn primitive(&self, name: &str, root: bool) -> Result<u32> {
        let (r, base) = (&self.rules, &self.base);
        if root && self.values.keyword_root {
            match name {
                "string" => return self.string_value(&StringKeywords::ANY, true),
                "boolean" => {
                    return r.alt(&[base.boolean, r.literal("True")?, r.literal("False")?]);
                }
                "null" => return r.alt(&[base.null, r.literal("None")?]),
                _ => {}
            }
        }
        match name {
            "string" => Ok(base.string),
            "integer" => Ok(base.integer),
            "number" => Ok(base.number),
            "boolean" => Ok(base.boolean),
            "null" => Ok(base.null),
            _ => invalid("unsupported or missing type"),
        }
    }

    /// The value where `schema` admits it: finite enum and const values still
    /// have to satisfy every sibling constraint. Objects return in the order
    /// of the schema's properties, independent of the value's.
    pub(super) fn admitted(&self, schema: &'a Value, value: &Value) -> Result<Option<Value>> {
        self.admitted_at(schema, value, 0)
    }

    fn admitted_at(&self, schema: &'a Value, value: &Value, depth: usize) -> Result<Option<Value>> {
        if depth > 256 {
            return invalid("enum/const reference expansion exceeds its resource budget");
        }
        self.work.search(schema)?;
        self.work.copy(value)?;
        let mut result = None;
        if let Some(reference) = schema.get("$ref") {
            let referenced = self.admitted_at(self.reference(reference)?, value, depth + 1)?;
            if referenced.is_none() {
                return Ok(None);
            }
            result = referenced;
        }
        if let Some(any) = schema.get("anyOf") {
            let mut matched = None;
            for branch in json::items(any) {
                matched = possible(self.admitted_at(branch, value, depth + 1))?.flatten();
                if matched.is_some() {
                    break;
                }
            }
            if matched.is_none() {
                return Ok(None);
            }
            result = matched;
        }
        if let Some(kind) = schema.get("type") {
            self.work.search(kind)?;
            let is_type = |name: &Value| has_type(value, json::text(name));
            if !is_type(kind) && !json::items(kind).iter().any(is_type) {
                return Ok(None);
            }
        }
        if let Some(listed) = schema.get("enum")
            && !self.work.equals_any(value, json::items(listed))?
        {
            return Ok(None);
        }
        if let Some(constant) = schema.get("const")
            && !self.work.equal(value, constant)?
        {
            return Ok(None);
        }
        match value {
            Value::String(_) | Value::Number(_) => {
                if !self.scalar_check(schema, value)?.accepts(value)? {
                    return Ok(None);
                }
            }
            Value::Array(items) => {
                let bound = |key| schema.get(key).map(json::count);
                if bound("minItems").is_some_and(|minimum| items.len() < minimum)
                    || bound("maxItems").is_some_and(|maximum| items.len() > maximum)
                {
                    return Ok(None);
                }
                if let Some(schema) = schema.get("items") {
                    let mut admitted = Vec::with_capacity(items.len());
                    for item in items {
                        match self.admitted_at(schema, item, depth + 1)? {
                            Some(item) => admitted.push(item),
                            None => return Ok(None),
                        }
                    }
                    result = Some(Value::Array(admitted));
                }
            }
            Value::Object(_) => {
                let count = |key| schema.get(key).map_or(0, json::size) as u64;
                let lookup = work::MEMBER + work::SYMBOL * json::size(value) as u64;
                self.work.charge(lookup * (count("required") + 2 * count("properties")))?;
                let mut required = schema.get("required").map_or(&[][..], json::items).iter();
                if required.any(|name| !json::has(value, json::text(name))) {
                    return Ok(None);
                }
                if json::has_any(schema, &["properties", "additionalProperties"]) {
                    match self.admitted_members(schema, value, depth)? {
                        Some(members) => result = Some(members),
                        None => return Ok(None),
                    }
                }
            }
            _ => {}
        }
        Ok(Some(result.unwrap_or_else(|| value.clone())))
    }

    fn admitted_members(
        &self,
        schema: &'a Value,
        value: &Value,
        depth: usize,
    ) -> Result<Option<Value>> {
        let mut result = json::object([])?;
        let properties = schema.get("properties").map_or(&[][..], json::members);
        for (name, child) in properties {
            if let Some(item) = value.get(name) {
                match self.admitted_at(child, item, depth + 1)? {
                    Some(item) => json::append(&mut result, name, item)?,
                    None => return Ok(None),
                }
            }
        }
        let best_effort = self.mode.ignore_unknown_keys;
        let declared = |name: &str| {
            schema.get("properties").is_some_and(|properties| json::has(properties, name))
        };
        for (name, item) in json::members(value) {
            if declared(name) {
                continue;
            }
            if classify::closed_properties(schema, best_effort) {
                return Ok(None);
            }
            let item = match self.extra_property_schema(schema) {
                Some(extra) => match self.admitted_at(extra, item, depth + 1)? {
                    Some(item) => item,
                    None => return Ok(None),
                },
                None => item.clone(),
            };
            json::append(&mut result, name, item)?;
        }
        Ok(Some(result))
    }

    /// The schema of properties that are not declared, where one applies.
    pub(super) fn extra_property_schema(&self, schema: &'a Value) -> Option<&'a Value> {
        schema.get("additionalProperties").filter(|extra| {
            json::is_object(extra)
                && !(self.mode.ignore_unknown_keys && classify::admits_extra_properties(schema))
        })
    }

    /// The lexeme that decides a scalar. A schema without a type can admit
    /// both strings and numbers.
    fn scalar_check(&self, schema: &'a Value, value: &Value) -> Result<Rc<Lexeme>> {
        let string = json::is_string(value);
        let key = (std::ptr::from_ref(schema), string);
        if let Some(check) = self.value_checks.borrow().get(&key) {
            return Ok(Rc::clone(check));
        }
        let check = Rc::new(if string {
            self.quoted_string(&self.string_keywords(schema)?)?
        } else {
            self.number(schema, false)?
        });
        self.value_checks.borrow_mut().insert(key, Rc::clone(&check));
        Ok(check)
    }
}
