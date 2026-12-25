//! Adds rules to the grammar under construction. The numbering follows the
//! order of the calls.

use std::cell::RefCell;
use std::sync::Arc;

use crate::error::{Result, invalid};
use crate::grammar::{ArgumentSet, Bytes, Grammar, MAX_RULES, Rule, Sequence, TERMINAL};
use crate::lexeme::Lexeme;
use crate::work::{self, Work};

pub const fn byte(byte: u8) -> u32 {
    TERMINAL | byte as u32
}

/// The grammar under construction. Methods take `&self`, so that calls nest
/// as the rules do.
pub struct Rules<'a> {
    grammar: RefCell<Grammar>,
    work: &'a Work,
}

impl<'a> Rules<'a> {
    pub fn new(work: &'a Work) -> Self {
        let mut grammar = Grammar::default();
        // Every schema starts with the same JSON rules. The classes of the
        // 256 single bytes come first.
        grammar.classes.reserve(256 + 32);
        grammar.classes.extend((0..=u8::MAX).map(|byte| Bytes::of(&[byte])));
        grammar.rules.reserve(128);
        Self { grammar: RefCell::new(grammar), work }
    }

    pub fn into_grammar(self) -> Grammar {
        self.grammar.into_inner()
    }

    pub fn rule(&self, rule: Rule) -> Result<u32> {
        let mut grammar = self.grammar.borrow_mut();
        if grammar.rules.len() >= MAX_RULES {
            return invalid("compiled grammar exceeds the rule limit");
        }
        let symbols: usize = rule.iter().map(Vec::len).sum();
        self.work.charge(
            work::RULE + work::SEQUENCE * rule.len() as u64 + work::SYMBOL * symbols as u64,
        )?;
        Ok(grammar.push_rule(rule))
    }

    /// Fills a rule that was reserved before its parts existed.
    pub fn set(&self, id: u32, rule: Rule) {
        self.grammar.borrow_mut().rules[id as usize] = rule;
    }

    pub fn seq(&self, sequence: Sequence) -> Result<u32> {
        self.rule(vec![sequence])
    }

    pub fn alt(&self, alternatives: &[u32]) -> Result<u32> {
        self.rule(alternatives.iter().map(|&id| vec![id]).collect())
    }

    pub fn class(&self, bytes: &[u8]) -> Result<u32> {
        self.work.charge(work::CLASS)?;
        Ok(self.grammar.borrow_mut().push_class(Bytes::of(bytes)))
    }

    pub fn range(&self, first: u8, last: u8) -> Result<u32> {
        self.work.charge(work::CLASS)?;
        Ok(self.grammar.borrow_mut().push_class(Bytes::range(first, last)))
    }

    pub fn lexeme(&self, lexeme: Arc<Lexeme>) -> u32 {
        self.grammar.borrow_mut().push_lexeme(lexeme)
    }

    pub fn argument_set(&self, set: ArgumentSet) -> Result<u32> {
        let id = {
            let mut grammar = self.grammar.borrow_mut();
            grammar.argument_sets.push(set);
            (grammar.argument_sets.len() - 1) as u32
        };
        self.seq(vec![crate::grammar::ARGUMENTS | id])
    }

    pub fn literal(&self, text: impl AsRef<[u8]>) -> Result<u32> {
        let chunks = text
            .as_ref()
            .chunks(64)
            .map(|chunk| self.seq(chunk.iter().map(|&b| byte(b)).collect()))
            .collect::<Result<_>>()?;
        self.seq(chunks)
    }

    pub fn optional(&self, rule: u32) -> Result<u32> {
        self.rule(vec![vec![], vec![rule]])
    }

    pub fn repeat(&self, rule: u32) -> Result<u32> {
        let id = self.rule(vec![])?;
        self.set(id, vec![vec![], vec![rule, id]]);
        Ok(id)
    }

    pub fn exactly(&self, mut item: u32, mut count: usize) -> Result<u32> {
        let mut parts = Vec::new();
        while count != 0 {
            if count & 1 != 0 {
                parts.push(item);
            }
            count >>= 1;
            if count != 0 {
                item = self.seq(vec![item, item])?;
            }
        }
        self.seq(parts)
    }

    pub fn at_most(&self, item: u32, count: usize) -> Result<u32> {
        match count {
            0 => self.seq(vec![]),
            1 => self.optional(item),
            // All counts up to N: pairs cover the even counts; a final item
            // covers the odd counts. For an even N the longest sequence of
            // pairs must have no extra item.
            _ if count & 1 != 0 => {
                let pairs = self.at_most(self.seq(vec![item, item])?, count / 2)?;
                self.seq(vec![pairs, self.optional(item)?])
            }
            _ => {
                let fewer = self.at_most(item, count - 1)?;
                self.alt(&[fewer, self.exactly(item, count)?])
            }
        }
    }
}
