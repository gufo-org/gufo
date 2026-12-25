//! A compiled byte grammar: immutable rules, byte classes, lexemes and sets
//! of native tool arguments, shared by every request that uses it.

use std::sync::Arc;

use crate::error::{Result, invalid};
use crate::json;
use crate::lexeme::Lexeme;

/// Symbols of a sequence: a byte class, a lexeme or a request-local set of
/// tool arguments, else an index into the grammar's rules.
pub const TERMINAL: u32 = 1 << 31;
pub const LEXEME: u32 = 1 << 30;
pub const ARGUMENTS: u32 = 1 << 29;
pub const LEAF: u32 = TERMINAL | LEXEME;

pub const MAX_RULES: usize = 262_144;

pub type Sequence = Vec<u32>;
pub type Rule = Vec<Sequence>;

/// A set of bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bytes([u64; 4]);

impl Bytes {
    pub fn of(bytes: &[u8]) -> Self {
        let mut set = Self::default();
        bytes.iter().for_each(|&byte| set.insert(byte));
        set
    }

    pub fn range(first: u8, last: u8) -> Self {
        let mut set = Self::default();
        (first..=last).for_each(|byte| set.insert(byte));
        set
    }

    pub fn insert(&mut self, byte: u8) {
        self.0[usize::from(byte >> 6)] |= 1 << (byte & 63);
    }

    pub fn contains(&self, byte: u8) -> bool {
        self.0[usize::from(byte >> 6)] >> (byte & 63) & 1 != 0
    }

    pub fn add(&mut self, other: &Self) {
        self.0.iter_mut().zip(other.0).for_each(|(word, more)| *word |= more);
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }

    /// The only byte of a set of one.
    pub fn single(&self) -> Option<u8> {
        let mut words = (0u8..4).filter(|&word| self.0[usize::from(word)] != 0);
        let word = words.next()?;
        let bits = self.0[usize::from(word)];
        (words.next().is_none() && bits.is_power_of_two())
            .then(|| word * 64 + bits.trailing_zeros() as u8)
    }
}

/// Outer native parameters in any order, each at most once. Their values are
/// ordinary rules, so sets never nest within a request's stack.
#[derive(Debug, Clone, Default)]
pub struct ArgumentSet {
    pub members: Sequence,
    /// A bit for each member that must occur.
    pub required: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct Grammar {
    pub rules: Vec<Rule>,
    pub classes: Vec<Bytes>,
    pub lexemes: Vec<Arc<Lexeme>>,
    pub argument_sets: Vec<ArgumentSet>,
    pub root: u32,
    /// What compiling it, or the grammars it is made of, took.
    pub work: u64,
    /// Tells a model without native structured output what to write.
    pub prompt: String,
    /// Once complete, only a stop token may follow.
    pub stop_only_when_complete: bool,
    /// Tools are optional and plain text is an answer.
    pub automatic_tools: bool,
    /// The call header that ends a reasoning phase, and the rule after it.
    pub reasoning_tool_prefix: Vec<u8>,
    pub reasoning_tool_root: u32,
    /// The rules and lexemes of a reasoning phase are numbered from these on.
    pub reasoning_rules: u32,
    pub reasoning_lexemes: u32,
}

impl Default for Grammar {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            classes: Vec::new(),
            lexemes: Vec::new(),
            argument_sets: Vec::new(),
            root: 0,
            work: 0,
            prompt: String::new(),
            stop_only_when_complete: true,
            automatic_tools: false,
            reasoning_tool_prefix: Vec::new(),
            reasoning_tool_root: 0,
            reasoning_rules: u32::MAX,
            reasoning_lexemes: u32::MAX,
        }
    }
}

impl Grammar {
    pub fn lexeme(&self, symbol: u32) -> &Lexeme {
        &self.lexemes[(symbol & !LEXEME) as usize]
    }

    pub fn class(&self, symbol: u32) -> &Bytes {
        &self.classes[(symbol & !TERMINAL) as usize]
    }

    pub fn arguments(&self, symbol: u32) -> &ArgumentSet {
        &self.argument_sets[(symbol & !ARGUMENTS) as usize]
    }

    /// Appends a rule whose index the caller checked or bounds itself.
    pub fn push_rule(&mut self, rule: Rule) -> u32 {
        self.rules.push(rule);
        (self.rules.len() - 1) as u32
    }

    pub fn push_class(&mut self, class: Bytes) -> u32 {
        self.classes.push(class);
        TERMINAL | (self.classes.len() - 1) as u32
    }

    pub fn push_lexeme(&mut self, lexeme: Arc<Lexeme>) -> u32 {
        self.lexemes.push(lexeme);
        LEXEME | (self.lexemes.len() - 1) as u32
    }

    /// Appends the rules, classes, lexemes and argument sets of `other` and
    /// returns its root.
    pub fn import(&mut self, other: &Grammar) -> u32 {
        let rules = self.rules.len() as u32;
        let classes = self.classes.len() as u32;
        let lexemes = self.lexemes.len() as u32;
        let sets = self.argument_sets.len() as u32;
        self.classes.extend_from_slice(&other.classes);
        self.lexemes.extend(other.lexemes.iter().cloned());
        self.argument_sets.extend(other.argument_sets.iter().map(|set| ArgumentSet {
            members: set.members.iter().map(|member| member + rules).collect(),
            required: set.required.clone(),
        }));
        let moved = |&symbol: &u32| match symbol {
            _ if symbol & TERMINAL != 0 => symbol + classes,
            _ if symbol & LEXEME != 0 => symbol + lexemes,
            _ if symbol & ARGUMENTS != 0 => symbol + sets,
            _ => symbol + rules,
        };
        self.rules.extend(other.rules.iter().map(|rule| {
            rule.iter().map(|sequence| sequence.iter().map(moved).collect()).collect::<Rule>()
        }));
        other.root + rules
    }

    /// Refuses to grow beyond the size limit.
    pub fn check_capacity(
        &self,
        rules: usize,
        classes: usize,
        lexemes: usize,
        argument_sets: usize,
    ) -> Result<()> {
        let fits =
            |current: usize, extra: usize| current <= MAX_RULES && extra <= MAX_RULES - current;
        if fits(self.rules.len(), rules)
            && fits(self.classes.len(), classes)
            && fits(self.lexemes.len(), lexemes)
            && fits(self.argument_sets.len(), argument_sets)
        {
            return Ok(());
        }
        invalid("combined tool grammar exceeds its resource budget")
    }

    /// The whole grammar as text, for tests that compare compilers.
    pub fn describe(&self) -> Result<String> {
        // Lexemes are opaque; their alphabet and verdicts on probes that
        // cover strings, numbers, raw text and reasoning stand in for them.
        const PROBES: [&str; 24] = [
            "",
            "\"",
            "\"a\"",
            "\"\\u00e9\"",
            "\"abcdefgh\"",
            "a",
            "abc",
            "x</parameter>",
            "0",
            "-0",
            "1",
            "-1",
            "1.5",
            "1e3",
            "12345678901",
            "-0.25",
            "true",
            "null",
            " ",
            "\n\t ",
            "</think>",
            "plan",
            "<tool_call>",
            "\"x\" ",
        ];
        let numbers = |values: &[u32]| values.iter().map(|v| format!("{v} ")).collect::<String>();
        let bytes = |set: &dyn Fn(u8) -> bool| {
            let nibble = |i: u8| (0..4).fold(0, |n, bit| n | u32::from(set(i * 4 + bit)) << bit);
            (0..64).map(|i| format!("{:x}", nibble(i))).collect::<String>()
        };
        let mut out = format!(
            "root {} \nprompt {}\nflags {} {} {} {} {} {}\n",
            self.root,
            json::quoted(&self.prompt)?,
            u32::from(self.stop_only_when_complete),
            u32::from(self.automatic_tools),
            self.reasoning_tool_root,
            self.reasoning_rules,
            self.reasoning_lexemes,
            json::quoted(&String::from_utf8_lossy(&self.reasoning_tool_prefix))?,
        );
        for (i, rule) in self.rules.iter().enumerate() {
            out += &format!("rule {i} ");
            for sequence in rule {
                out += "| ";
                out += &numbers(sequence);
            }
            out += "\n";
        }
        for (i, class) in self.classes.iter().enumerate() {
            out += &format!("class {i} {}\n", bytes(&|byte| class.contains(byte)));
        }
        for (i, lexeme) in self.lexemes.iter().enumerate() {
            out += &format!("lexeme {i} {} ", u32::from(lexeme.caches_transitions()));
            for probe in PROBES {
                let found = lexeme.check(probe.as_bytes());
                out.push(if found.prefix { 'p' } else { '-' });
                out.push(if found.complete { 'c' } else { '-' });
            }
            out += &format!(" {}\n", bytes(&|byte| lexeme.allows_byte(byte)));
        }
        for (i, set) in self.argument_sets.iter().enumerate() {
            out += &format!("arguments {i} {}| ", numbers(&set.members));
            out += &set.required.iter().map(|v| format!("{v} ")).collect::<String>();
            out += "\n";
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_sets() {
        let mut set = Bytes::range(b'0', b'9');
        assert!(set.contains(b'5') && !set.contains(b':') && set.single().is_none());
        assert_eq!(Bytes::of(b"\xff").single(), Some(0xff));
        assert_eq!(Bytes::of(b"\0").single(), Some(0));
        assert_eq!(Bytes::of(b"a\x01").single(), None);
        assert!(Bytes::default().is_empty() && Bytes::default().single().is_none());
        set.add(&Bytes::of(b"x"));
        assert!(set.contains(b'x') && set.contains(b'9'));
    }
}
