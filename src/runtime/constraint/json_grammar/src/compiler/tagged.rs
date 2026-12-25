//! Tool parameters in tags of their own, as Qwen and DeepSeek write them.

use std::collections::{BTreeSet, HashSet};

use gufo_json::Value;

use super::arguments::Names;
use super::classify::{self, ALL_KINDS, Kinds, STRING_KIND};
use super::values::excluding;
use super::{Compiler, MAX_DEPTH, MAX_NESTED_REFERENCES, xml};
use crate::error::{Result, supported};
use crate::grammar::Grammar;
use crate::json;
use crate::lexeme::{StringKeywords, find};
use crate::syntax::TaggedArguments;

/// What a dynamic parameter name is: it must survive the native parser's
/// trimming and cannot contain tag or attribute delimiters.
const NAME: &str = "[^<>\"=\\s](?:[^<>\"=\\r\\n]*[^<>\"=\\s])?$";

/// The spellings of one parameter's value.
struct Spelled {
    raw: Option<u32>,
    typed: Option<u32>,
}

#[derive(Default)]
struct Parameters {
    names: Vec<String>,
    rules: Vec<u32>,
}

impl<'a> Compiler<'a> {
    /// A typed parameter value: JSON, or with `xml_item` the tagged spelling
    /// `xml::plan` describes, ending before `close`.
    fn tagged_value(&self, schema: &'a Value, tags: &TaggedArguments, close: &[u8]) -> Result<u32> {
        if tags.xml_item.is_empty() {
            return self.visit(schema, 1);
        }
        let plan = xml::plan(self.schema, schema, &tags.xml_item, &self.derived, self.work)?;
        self.xml_value(&plan, tags, close)
    }

    /// Whether `tagged_value` compiles. Asked of another compiler, since a
    /// failed visit can leave unfinished recursive rules behind. With
    /// `whole`, an unsatisfiable value is a failure as well.
    fn can_tag(
        &self,
        schema: &'a Value,
        tags: &TaggedArguments,
        close: &[u8],
        whole: bool,
    ) -> Result<bool> {
        let compiled = self.probe().and_then(|probe| {
            let root = probe.tagged_value(schema, tags, close)?;
            if whole { probe.finish(root, String::new()).map(drop) } else { Ok(()) }
        });
        Ok(supported(compiled)?.is_some())
    }

    /// A value whose tag may say that it is raw text.
    fn spelled(&self, tags: &TaggedArguments, name: &str, value: &Spelled) -> Result<u32> {
        let r = &self.rules;
        let open = |tag: &[u8]| r.literal([&tags.parameter_open, name.as_bytes(), tag].concat());
        if tags.untyped() {
            let inner = value.raw.or(value.typed);
            let mut parts = vec![open(&tags.raw_value_open)?];
            parts.extend(inner);
            return r.seq(parts);
        }
        let mut choices = Vec::new();
        for (tag, inner) in
            [(&tags.raw_value_open, value.raw), (&tags.typed_value_open, value.typed)]
        {
            if let Some(inner) = inner {
                choices.push(r.seq(vec![open(tag)?, inner])?);
            }
        }
        r.alt(&choices)
    }

    /// Whether a parameter is raw text, as its tag has no type.
    fn is_text(&self, schema: &Value, kinds: Kinds, tags: &TaggedArguments) -> Result<bool> {
        if tags.xml_item.is_empty() {
            Ok(kinds & STRING_KIND != 0)
        } else {
            xml::may_be_string(self.schema, schema, self.work)
        }
    }

    /// The parameters as tags, or `None` when tags cannot carry them exactly.
    ///
    /// Native envelope/typed-parameter approach: llama.cpp common/parsers/
    /// qwen3-coder.cpp and deepseek.cpp at
    /// 6a2743f028f78bfb88a7189607b49bde30df3769. Unlike an injected JSON
    /// envelope, this retains the syntax already taught by each model's chat
    /// template.
    pub fn compile_tool_parameters(self, tags: &TaggedArguments) -> Result<Option<Grammar>> {
        let best_effort = self.mode.ignore_unknown_keys;
        let strict = self.mode.strict;
        let Some(root) = self.native_schema(self.schema)? else { return Ok(None) };
        // Object-level unions and finite values need the loose native route.
        if root.get("type").and_then(Value::as_str) != Some("object")
            || json::has_any(root, &["anyOf", "const", "enum"])
        {
            return Ok(None);
        }
        self.work.search(root)?;
        let Some(properties) = root.get("properties").filter(|p| json::is_object(p)) else {
            return Ok(None);
        };
        let extra = best_effort && classify::admits_extra_properties(root);
        let additional = root.get("additionalProperties");
        let open = !strict
            && !classify::closed_properties(root, best_effort)
            && (additional.is_some() || extra);
        // Qwen has no type flag for wildcard parameters. Unknown names are
        // text in its parser: emitting native tags would turn 1/true/null/[]/{}
        // into strings. Preserve JSON types instead of guessing from their
        // spelling.
        if (open && tags.untyped())
            || (additional.is_some_and(|schema| schema.as_bool().is_none()) && !extra)
        {
            return Ok(None);
        }
        let mut required = Names::new();
        if let Some(listed) = root.get("required") {
            let Value::Array(fields) = listed else { return Ok(None) };
            self.work.names(properties, listed)?;
            for field in fields {
                match field.as_str().filter(|name| json::has(properties, name)) {
                    Some(name) => required.insert(name),
                    None => return Ok(None),
                };
            }
        }
        let mut parameters = Parameters::default();
        for (name, original) in json::members(properties) {
            const SPACE: [char; 4] = [' ', '\t', '\x0c', '\x0b'];
            if name.is_empty()
                || name.contains(['<', '>', '"', '=', '\r', '\n'])
                // The loose route handles literal names outside this simple
                // subset.
                || (tags.untyped() && (name.starts_with(SPACE) || name.ends_with(SPACE)))
            {
                return Ok(None);
            }
            let Some(parameter) = self.exact_parameter(name, original, tags)? else {
                return Ok(None);
            };
            parameters.names.push(name.clone());
            parameters.rules.push(parameter);
        }
        let mut root =
            self.arguments(&parameters.names, &parameters.rules, &required, &BTreeSet::new())?;
        if open {
            let names = json::members(properties).iter().map(|(name, _)| name.as_str());
            let more = self.rules.repeat(self.open_parameter(tags, names)?)?;
            root = self.rules.seq(vec![root, more])?;
        }
        self.finish(root, String::new()).map(Some)
    }

    /// The rule of a parameter without unions, or of a union as llama.cpp
    /// reads it; `None` where its tag cannot carry it exactly.
    fn exact_parameter(
        &self,
        name: &str,
        original: &'a Value,
        tags: &TaggedArguments,
    ) -> Result<Option<u32>> {
        let r = &self.rules;
        let close = tags.close(name);
        // A const or enum without a type takes the types of its values, as in
        // `visit`.
        let schema = match self.native_schema(original)? {
            Some(native) => Some(self.value_typed(native)?),
            None => None,
        };
        let single = schema.and_then(|schema| {
            let kind = schema.get("type").and_then(Value::as_str)?;
            (!json::has(schema, "anyOf")).then_some((schema, kind))
        });
        let Some((schema, kind)) = single else {
            // Strict unions use the loose native route.
            if self.mode.strict {
                return Ok(None);
            }
            // Agent harnesses routinely declare unions. Switching the whole
            // request to a JSON envelope contradicts the chat template and the
            // native calls in history; long conversations then mix both
            // syntaxes (#383). Keep native framing as llama.cpp common/
            // parsers/qwen3-coder.cpp does at 46ca246de: a union admitting
            // strings is raw text, and the HTTP parser tries its typed
            // alternatives first.
            let kinds = self.value_kinds(original)?;
            if kinds == 0 {
                return Ok(None);
            }
            let text = self.is_text(original, kinds, tags)?;
            let typed = self.loose_typed(original, tags, &close, text, false)?;
            let raw = self.any_raw_text(&close)?;
            return self.union(name, tags, &close, kinds, text.then_some(raw), typed).map(Some);
        };
        let string = kind == "string";
        let value = if string && json::has_any(schema, &["const", "enum"]) {
            self.work.copy(schema)?;
            let mut choices = Vec::new();
            for item in finite_values(schema) {
                let text = json::text(item);
                if !self.ends_at(text, &close)? {
                    return Ok(None);
                }
                if self.admitted(schema, item)?.is_some() {
                    choices.push(r.literal(text)?);
                }
            }
            r.alt(&choices)?
        } else if string {
            // A regex may require the raw parameter delimiter itself. Its
            // intersection with native framing could then be empty even though
            // the JSON schema is satisfiable. Use the loose native route.
            if json::has(schema, "pattern") {
                return Ok(None);
            }
            self.raw_text(self.raw_string(&self.string_keywords(schema)?, &close)?)?
        } else if self.mode.ignore_unknown_keys && !self.can_tag(original, tags, &close, false)? {
            // An unsupported keyword elsewhere must not erase this parameter's
            // type.
            match kind {
                "array" => self.generic_array(MAX_DEPTH)?,
                "object" => self.generic_object(MAX_DEPTH)?,
                _ => self.primitive(kind, false)?,
            }
        } else {
            self.tagged_value(original, tags, &close)?
        };
        let tag = if string { &tags.raw_value_open } else { &tags.typed_value_open };
        let open = r.literal([&tags.parameter_open, name.as_bytes(), tag].concat())?;
        let end = r.literal([&close[..], &tags.parameter_separator].concat())?;
        r.seq(vec![open, value, end]).map(Some)
    }

    /// The typed spelling of a union, or any value where it does not compile.
    /// `None` for text whose tag has no type.
    fn loose_typed(
        &self,
        schema: &'a Value,
        tags: &TaggedArguments,
        close: &[u8],
        text: bool,
        whole: bool,
    ) -> Result<Option<u32>> {
        if text && tags.untyped() {
            return Ok(None);
        }
        if self.can_tag(schema, tags, close, whole)? {
            self.tagged_value(schema, tags, close).map(Some)
        } else {
            self.generic_value(MAX_DEPTH).map(Some)
        }
    }

    fn union(
        &self,
        name: &str,
        tags: &TaggedArguments,
        close: &[u8],
        kinds: Kinds,
        raw: Option<u32>,
        typed: Option<u32>,
    ) -> Result<u32> {
        // Text alone has no typed spelling.
        let other_kinds = kinds.count_ones() > u32::from(raw.is_some());
        let typed = typed.filter(|_| tags.untyped() || other_kinds);
        let value = self.spelled(tags, name, &Spelled { raw, typed })?;
        let end = self.rules.literal([close, &tags.parameter_separator].concat())?;
        self.rules.seq(vec![value, end])
    }

    /// Native parameters for schemas `compile_tool_parameters` cannot enforce
    /// exactly, as llama.cpp common/parsers/qwen3-coder.cpp and deepseek.cpp
    /// build them: only the root object's declared properties are parameters, a
    /// parameter admitting strings is raw text, and other values follow the
    /// supported parts of their schema. The request keeps the template's
    /// native syntax instead of a JSON envelope.
    pub fn compile_loose_tool_parameters(self, tags: &TaggedArguments) -> Result<Grammar> {
        let key_end = [tags.raw_value_open.first().copied().unwrap_or(b'\n'), b'\r', b'\n'];
        let readable = |name: &str| !name.is_empty() && !name.bytes().any(|b| key_end.contains(&b));
        // A root reference is followed as `compile_tool_parameters` does;
        // other roots that are not objects declare no parameters, as in
        // llama.cpp.
        let mut root = self.schema;
        let mut seen = HashSet::new();
        while let Some(reference) = root.get("$ref") {
            if !seen.insert(std::ptr::from_ref(root)) || seen.len() > MAX_NESTED_REFERENCES {
                break;
            }
            match supported(self.reference(reference))? {
                Some(target) => root = target,
                None => break,
            }
        }
        self.work.search(root)?;
        let mut properties = root
            .get("properties")
            .filter(|p| json::is_object(p) && !json::has_any(root, &["oneOf", "const", "enum"]));
        let mut alternatives = BTreeSet::new();
        if let Some(any) = root.get("anyOf") {
            if let Some(properties) = properties {
                alternatives = self.required_alternatives(any, properties, &readable)?;
            }
            if alternatives.is_empty() {
                properties = None;
            }
        }
        let mut required = Names::new();
        if let (Some(properties), Some(listed @ Value::Array(fields))) =
            (properties, root.get("required"))
        {
            self.work.names(properties, listed)?;
            let names = fields.iter().filter_map(Value::as_str);
            required.extend(names.filter(|name| json::has(properties, name)));
        }
        let mut parameters = Parameters::default();
        for (name, original) in properties.map_or(&[][..], json::members) {
            // A name holding the tag's own delimiter cannot be read back.
            // Other names, including surrounding spaces, are written literally
            // as llama.cpp does; the parser matches declared names exactly.
            if !readable(name) {
                required.remove(name.as_str());
                continue;
            }
            let close = tags.close(name);
            let kinds = match self.value_kinds(original)? {
                0 => ALL_KINDS,
                kinds => kinds,
            };
            let text = self.is_text(original, kinds, tags)?;
            // An unsatisfiable value is guidance here and must not make the
            // whole tool uncallable.
            let typed = self.loose_typed(original, tags, &close, text, true)?;
            let mut raw = self.any_raw_text(&close)?;
            // A plain string keeps the finite values, lengths and formats
            // `compile_tool_parameters` enforces, so another parameter needing
            // this route never relaxes it. Patterns stay raw, as on both
            // routes.
            if kinds.count_ones() == 1
                && text
                && let Some(plain) = supported(self.plain_string(original, &close))?.flatten()
            {
                raw = plain;
            }
            let raw = text.then_some(raw);
            parameters.rules.push(self.union(name, tags, &close, kinds, raw, typed)?);
            parameters.names.push(name.clone());
        }
        let root =
            self.arguments(&parameters.names, &parameters.rules, &required, &alternatives)?;
        self.finish(root, String::new())
    }

    /// The raw text of a schema with type string and no pattern.
    fn plain_string(&self, original: &'a Value, close: &[u8]) -> Result<Option<u32>> {
        let Some(native) = self.native_schema(original)? else { return Ok(None) };
        let schema = self.value_typed(native)?;
        if schema.get("type").and_then(Value::as_str) != Some("string")
            || json::has_any(schema, &["anyOf", "pattern"])
        {
            return Ok(None);
        }
        if !json::has_any(schema, &["const", "enum"]) {
            let raw = self.raw_string(&self.string_keywords(schema)?, close)?;
            return self.raw_text(raw).map(Some);
        }
        self.work.copy(schema)?;
        let mut choices = Vec::new();
        let mut literal = true;
        for item in finite_values(schema) {
            literal = match item.as_str() {
                Some(text) if literal => self.ends_at(text, close)?,
                _ => false,
            };
            if literal && self.admitted(schema, item)?.is_some() {
                choices.push(self.rules.literal(json::text(item))?);
            }
        }
        if !literal || choices.is_empty() {
            return Ok(None);
        }
        self.rules.alt(&choices).map(Some)
    }

    /// Any parameters.
    pub fn compile_open_parameters(self, tags: &TaggedArguments) -> Result<Grammar> {
        let root = self.rules.repeat(self.open_parameter(tags, std::iter::empty())?)?;
        self.finish(root, String::new())
    }

    /// A parameter with any name but the `declared` ones. Values retain
    /// literal UTF-8 text.
    fn open_parameter<'n>(
        &self,
        tags: &TaggedArguments,
        declared: impl Iterator<Item = &'n str>,
    ) -> Result<u32> {
        let r = &self.rules;
        let pattern = excluding(declared, NAME);
        let name_until = |tag: &[u8]| -> Result<u32> {
            // The names' schema also has a type.
            let mut keywords = StringKeywords::pattern(pattern.as_bytes());
            keywords.members += 1;
            Ok(r.lexeme(self.raw_string(&keywords, &tag[..tag.len().min(1)])?))
        };
        let name = name_until(&tags.raw_value_open)?;
        // A per-key closer cannot be tied to a name the grammar does not know:
        // raw text ends at its prefix and the closer admits any such name.
        let keyed = !tags.value_close_prefix.is_empty();
        let close = if keyed { &tags.value_close_prefix } else { &tags.value_close };
        let raw = self.any_raw_text(close)?;
        let text = r.seq(vec![r.literal(&tags.raw_value_open)?, raw])?;
        let value = if tags.untyped() {
            text
        } else {
            let open = r.literal(&tags.typed_value_open)?;
            r.alt(&[text, r.seq(vec![open, self.generic_value(MAX_DEPTH)?])?])?
        };
        let parameter = r.literal(&tags.parameter_open)?;
        let suffix = &tags.value_close_suffix;
        let closer = if keyed {
            r.seq(vec![
                r.literal(close)?,
                name_until(suffix)?,
                r.literal([&suffix[..], &tags.parameter_separator].concat())?,
            ])?
        } else {
            r.literal([&close[..], &tags.parameter_separator].concat())?
        };
        r.seq(vec![parameter, name, value, closer])
    }

    /// Whether `text` followed by `close` closes right after the text.
    fn ends_at(&self, text: &str, close: &[u8]) -> Result<bool> {
        let (length, end) = (text.len() as u64, close.len() as u64);
        self.work.charge(length + end + length * end / 16)?;
        Ok(find(&[text.as_bytes(), close].concat(), close) == Some(text.len()))
    }

    /// The names each branch of a root `anyOf` requires, or nothing where a
    /// branch says more. Tagged parsers get field types from the root
    /// properties, so alternatives can change only which of those fields must
    /// occur.
    fn required_alternatives<'v>(
        &self,
        any: &'v Value,
        properties: &Value,
        readable: &dyn Fn(&str) -> bool,
    ) -> Result<BTreeSet<Names<'v>>> {
        let mut alternatives = BTreeSet::new();
        let Value::Array(branches) = any else { return Ok(alternatives) };
        self.work.names(properties, any)?;
        for branch in branches {
            let mut members = json::members(branch).iter();
            if !json::is_object(branch)
                || members.any(|(key, _)| key != "required" && !classify::annotation(key))
            {
                return Ok(BTreeSet::new());
            }
            let mut names = Names::new();
            if let Some(fields) = branch.get("required") {
                let Value::Array(fields) = fields else { return Ok(BTreeSet::new()) };
                for field in fields {
                    match field.as_str().filter(|n| json::has(properties, n) && readable(n)) {
                        Some(name) => names.insert(name),
                        None => return Ok(BTreeSet::new()),
                    };
                }
            }
            alternatives.insert(names);
        }
        Ok(alternatives)
    }
}

fn finite_values(schema: &Value) -> &[Value] {
    match (schema.get("enum"), schema.get("const")) {
        (Some(values), _) => json::items(values),
        (None, constant) => constant.map_or(&[], std::slice::from_ref),
    }
}
