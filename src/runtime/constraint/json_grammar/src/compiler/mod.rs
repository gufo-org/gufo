//! Compiles JSON Schemas, and tool parameters in a model's own syntax, into
//! byte grammars. The rules, their order and every limit are part of the
//! contract: `tests/fixtures/json_constraint_grammars.json` compares them.

mod arena;
mod arguments;
mod classify;
mod integer;
mod intersect;
mod keys;
mod object;
mod productive;
mod rules;
mod schema;
mod tagged;
mod values;
mod xml;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use gufo_json::Value;

pub use arena::Arena;
use arena::Store;
pub use classify::{closed_properties, has_property_schemas};
use rules::{Rules, byte};

use crate::error::{Result, invalid};
use crate::grammar::Grammar;
use crate::json;
use crate::lexeme::{Lexeme, MAX_NUMBER_DIGITS, PatternCache, RawString, StringKeywords};
use crate::regex::UnicodeSets;
use crate::syntax::ValueSyntax;
use crate::work::{self, Work};

const MAX_DEPTH: usize = 16;
/// References being followed at once. They add no schema depth of their own.
const MAX_NESTED_REFERENCES: usize = 256;
const NESTED_REFERENCES: &str = "references are nested more than 256 levels deep";

/// What the compilers of one tool share.
pub struct Context<'a> {
    pub sets: &'a dyn UnicodeSets,
    pub patterns: PatternCache,
}

impl<'a> Context<'a> {
    pub fn new(sets: &'a dyn UnicodeSets) -> Self {
        Self::within(sets, Work::default())
    }

    /// For a schema that may cost no more than `work`.
    pub fn within(sets: &'a dyn UnicodeSets, work: Work) -> Self {
        Self { sets, patterns: PatternCache::within(work) }
    }

    pub const fn work(&self) -> &Work {
        &self.patterns.work
    }
}

/// Which schemas a compiler accepts.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mode {
    /// Every property is required and no object is open.
    pub strict: bool,
    /// Tool parameters: without `strict`, untyped leaves and open objects.
    pub tool: bool,
    /// Response formats: open objects, while untyped leaves and unsupported
    /// keywords stay errors.
    pub open_response_objects: bool,
    /// Best effort: unsupported keywords are guidance.
    pub ignore_unknown_keys: bool,
}

/// The rules every grammar begins with.
#[derive(Debug, Clone, Copy, Default)]
struct Base {
    ws: u32,
    string: u32,
    key: u32,
    integer: u32,
    number: u32,
    boolean: u32,
    null: u32,
}

pub struct Compiler<'a> {
    schema: &'a Value,
    mode: Mode,
    values: ValueSyntax,
    context: &'a Context<'a>,
    derived: Store<'a>,
    rules: Rules<'a>,
    work: &'a Work,
    base: Base,
    space: Cell<Option<u32>>,
    generic_values: RefCell<BTreeMap<usize, u32>>,
    /// The rule of each schema, by its address.
    compiled: RefCell<HashMap<*const Value, u32>>,
    /// The predicate of each scalar schema, for strings and for numbers.
    value_checks: RefCell<HashMap<(*const Value, bool), Rc<Lexeme>>>,
    properties: Cell<usize>,
    enum_values: Cell<usize>,
    string_characters: Cell<usize>,
    nested_references: Cell<usize>,
    /// The schema `{}`, once something needed it.
    any: Cell<Option<&'a Value>>,
}

impl<'a> Compiler<'a> {
    pub fn new(
        schema: &'a Value,
        mode: Mode,
        values: ValueSyntax,
        context: &'a Context<'a>,
        arena: &'a Arena,
    ) -> Result<Self> {
        Self::with_store(schema, mode, values, context, Store::new(arena))
    }

    fn with_store(
        schema: &'a Value,
        mode: Mode,
        values: ValueSyntax,
        context: &'a Context<'a>,
        derived: Store<'a>,
    ) -> Result<Self> {
        let mut compiler = Self {
            schema,
            mode,
            values,
            context,
            derived,
            rules: Rules::new(context.work()),
            work: context.work(),
            base: Base::default(),
            space: Cell::new(None),
            generic_values: RefCell::default(),
            compiled: RefCell::default(),
            value_checks: RefCell::default(),
            properties: Cell::new(0),
            enum_values: Cell::new(0),
            string_characters: Cell::new(0),
            nested_references: Cell::new(0),
            any: Cell::new(None),
        };
        compiler.base = compiler.work.at_price(work::PRELUDE, || compiler.json_rules())?;
        let values = &compiler.values;
        if values.string_open.is_empty() != values.string_close.is_empty() {
            return invalid("string delimiters must both be set or both be empty");
        }
        if !values.whitespace {
            compiler.base.ws = compiler.rules.seq(vec![])?;
        }
        let values = &compiler.values;
        if !values.string_open.is_empty() && !values.keyword_root {
            compiler.base.string = compiler.string_value(&StringKeywords::ANY, false)?;
        }
        if compiler.values.bare_keys {
            compiler.base.key = compiler.bare_key(std::iter::empty())?;
        }
        let values = &compiler.values;
        if values.keyword_root
            && (values.string_open.len() != 1 || values.string_open != values.string_close)
        {
            return invalid("keyword arguments quote strings with one byte");
        }
        Ok(compiler)
    }

    /// A compiler for the same schema, to try something that may fail and
    /// leave unfinished rules behind.
    fn probe(&self) -> Result<Self> {
        let store = self.derived.sibling();
        Self::with_store(self.schema, self.mode, ValueSyntax::default(), self.context, store)
    }

    fn json_rules(&self) -> Result<Base> {
        let r = &self.rules;
        let ws = r.optional(r.lexeme(Arc::new(Lexeme::Whitespace)))?;
        let digits = r.class(b"0123456789")?;
        let hex = r.class(b"0123456789abcdefABCDEF")?;
        let hex_tail = r.seq(vec![hex, hex])?;
        let unicode = r.alt(&[
            r.seq(vec![r.class(b"0123456789abcefABCEF")?, hex, hex, hex])?,
            r.seq(vec![r.class(b"dD")?, r.class(b"01234567")?, hex_tail])?,
            r.seq(vec![
                r.class(b"dD")?,
                r.class(b"89abAB")?,
                hex_tail,
                r.literal(b"\\u")?,
                r.class(b"dD")?,
                r.class(b"cdefCDEF")?,
                hex_tail,
            ])?,
        ])?;
        let more = r.range(0x80, 0xbf)?;
        let character = r.alt(&[
            r.range(0x20, 0x21)?,
            r.range(0x23, 0x5b)?,
            r.range(0x5d, 0x7f)?,
            r.seq(vec![r.range(0xc2, 0xdf)?, more])?,
            r.seq(vec![byte(0xe0), r.range(0xa0, 0xbf)?, more])?,
            r.seq(vec![r.range(0xe1, 0xec)?, more, more])?,
            r.seq(vec![byte(0xed), r.range(0x80, 0x9f)?, more])?,
            r.seq(vec![r.range(0xee, 0xef)?, more, more])?,
            r.seq(vec![byte(0xf0), r.range(0x90, 0xbf)?, more, more])?,
            r.seq(vec![r.range(0xf1, 0xf3)?, more, more, more])?,
            r.seq(vec![byte(0xf4), r.range(0x80, 0x8f)?, more, more])?,
            r.seq(vec![byte(b'\\'), r.class(b"\"\\/bfnrt")?])?,
            r.seq(vec![r.literal(b"\\u")?, unicode])?,
        ])?;
        let string = r.seq(vec![byte(b'"'), r.repeat(character)?, byte(b'"')])?;
        // As in llama.cpp, the exponent is also an integral part.
        let more_digits = MAX_NUMBER_DIGITS - 1;
        let positive = r.alt(&[
            byte(b'0'),
            r.seq(vec![r.range(b'1', b'9')?, r.at_most(digits, more_digits)?])?,
        ])?;
        let integer = r.seq(vec![r.optional(byte(b'-'))?, positive])?;
        let fraction = r.seq(vec![byte(b'.'), digits, r.at_most(digits, more_digits)?])?;
        let exponent = r.seq(vec![r.class(b"eE")?, r.optional(r.class(b"+-")?)?, positive])?;
        let number = r.seq(vec![integer, r.optional(fraction)?, r.optional(exponent)?])?;
        let boolean = r.alt(&[r.literal(b"true")?, r.literal(b"false")?])?;
        let null = r.literal(b"null")?;
        Ok(Base { ws, string, key: string, integer, number, boolean, null })
    }

    /// Any object, in the value syntax.
    pub fn compile_any_object(self) -> Result<Grammar> {
        let ws = self.base.ws;
        let (body, prompt) = if self.values.keyword_root {
            (self.generic_keywords()?, "Respond with keyword arguments.")
        } else {
            (self.generic_object(MAX_DEPTH)?, "Respond with a single valid JSON object.")
        };
        let root = self.rules.seq(vec![ws, body, ws])?;
        self.finish(root, prompt.to_owned())
    }

    /// The objects the schema admits, in the value syntax.
    pub fn compile(self) -> Result<Grammar> {
        let mut root = self.schema;
        let mut seen = HashSet::new();
        while let Some(reference) = root.get("$ref") {
            if !seen.insert(std::ptr::from_ref(root)) {
                return invalid("root reference cycle");
            }
            if seen.len() > MAX_NESTED_REFERENCES {
                return invalid(NESTED_REFERENCES);
            }
            root = self.reference(reference)?;
        }
        if !self.is_object_root(root)? {
            return invalid("the root must have type object, or be an anyOf of objects");
        }
        let ws = self.base.ws;
        let body = self.visit(self.schema, 0)?;
        let root = self.rules.seq(vec![ws, body, ws])?;
        let prompt = format!(
            "Respond with a single JSON object matching this JSON Schema:\n{}",
            json::dump(self.schema)?
        );
        self.finish(root, prompt)
    }

    /// The value a local reference names in the schema.
    fn reference(&self, reference: &Value) -> Result<&'a Value> {
        json::reference(self.schema, reference, self.work)
    }

    fn raw_string(&self, keywords: &StringKeywords<'_>, delimiter: &[u8]) -> Result<Arc<Lexeme>> {
        self.work.search_size(keywords.members)?;
        // The delimiter is matched against itself from each of its bytes.
        self.work.charge(work::LEXEME + 4 * (delimiter.len() as u64).pow(2))?;
        let raw =
            RawString::new(keywords, delimiter, Some(&self.context.patterns), self.context.sets)?;
        Ok(Arc::new(Lexeme::RawString(raw)))
    }

    /// Text up to `delimiter`, which may be empty.
    fn any_raw_text(&self, delimiter: &[u8]) -> Result<u32> {
        let any = self.raw_string(&StringKeywords::ANY, delimiter)?;
        self.rules.optional(self.rules.lexeme(any))
    }

    /// The string keywords of `schema`; best effort drops an unknown format.
    fn string_keywords<'v>(&self, schema: &'v Value) -> Result<StringKeywords<'v>> {
        let keywords = StringKeywords::of(schema);
        if self.mode.ignore_unknown_keys && keywords.has_unknown_format() {
            // Costs what a copy without the format does.
            self.work.without(schema, &["format"])?;
            return Ok(keywords.without_format());
        }
        self.work.copy(schema)?;
        Ok(keywords)
    }

    fn number(&self, schema: &Value, integer: bool) -> Result<Lexeme> {
        self.work.search(schema)?;
        self.work.charge(work::NUMBER)?;
        Lexeme::number(schema, integer)
    }
}
