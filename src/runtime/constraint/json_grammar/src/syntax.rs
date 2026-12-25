//! How a model spells tool calls and their arguments; the C++ header
//! `json_constraint.hpp` documents each field.

use crate::error::{Result, invalid};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueSyntax {
    pub string_open: Vec<u8>,
    pub string_close: Vec<u8>,
    pub bare_keys: bool,
    pub whitespace: bool,
    pub sorted_keys: bool,
    pub any_order_root: bool,
    pub keyword_root: bool,
}

/// JSON.
impl Default for ValueSyntax {
    fn default() -> Self {
        Self {
            string_open: Vec::new(),
            string_close: Vec::new(),
            bare_keys: false,
            whitespace: true,
            sorted_keys: false,
            any_order_root: false,
            keyword_root: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaggedArguments {
    pub parameter_open: Vec<u8>,
    pub raw_value_open: Vec<u8>,
    pub typed_value_open: Vec<u8>,
    pub value_close: Vec<u8>,
    pub parameter_separator: Vec<u8>,
    pub value_close_prefix: Vec<u8>,
    pub value_close_suffix: Vec<u8>,
    pub xml_item: Vec<u8>,
}

impl TaggedArguments {
    /// The closer of `key`'s value: `value_close`, or the per-key closer.
    pub fn close(&self, key: &str) -> Vec<u8> {
        if self.value_close_prefix.is_empty() {
            self.value_close.clone()
        } else {
            [&self.value_close_prefix, key.as_bytes(), &self.value_close_suffix].concat()
        }
    }

    /// The tag does not say whether a value is raw text or JSON.
    pub fn untyped(&self) -> bool {
        self.raw_value_open == self.typed_value_open
    }

    /// Whether every tag is present that reading a call back needs.
    pub fn check(&self) -> Result<()> {
        // A closer is `value_close` or, instead, both per-key parts.
        let keyed = !self.value_close_prefix.is_empty();
        if self.parameter_open.is_empty()
            || self.raw_value_open.is_empty()
            || self.raw_value_open.first() != self.typed_value_open.first()
            || self.value_close.is_empty() != keyed
            || self.value_close_suffix.is_empty() == keyed
        {
            return invalid(
                "tagged arguments need nonempty tags whose value openers share their first byte, \
                 and value_close or value_close_prefix/_suffix",
            );
        }
        // Nested elements close with their own keys, and their tags carry no
        // type.
        if !self.xml_item.is_empty() && !(keyed && self.untyped()) {
            return invalid("xml_item needs equal value openers and per-key closers");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ToolSyntax {
    pub open: Vec<u8>,
    pub name_prefix: Vec<u8>,
    pub name_suffix: Vec<u8>,
    pub repeat_prefix: Vec<u8>,
    pub repeat_suffix: Vec<u8>,
    pub close: Vec<u8>,
    pub call_separator: Vec<u8>,
    pub block_close: Vec<u8>,
    pub name_delimiters: Vec<u8>,
    pub values: ValueSyntax,
    pub tagged: Option<TaggedArguments>,
    pub reasoning_header: bool,
}
