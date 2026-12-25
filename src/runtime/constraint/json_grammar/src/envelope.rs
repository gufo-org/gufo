//! Tool calls around compiled arguments, with an answer or free text beside
//! them.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::automaton::until_marker;
use crate::error::{Result, invalid};
use crate::grammar::{Bytes, Grammar, Rule, TERMINAL};
use crate::json;
use crate::syntax::ToolSyntax;

#[derive(Debug, Clone)]
pub struct Tool {
    pub name: Vec<u8>,
    pub arguments: Arc<Grammar>,
}

/// Which calls an output may have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Calls {
    pub required: bool,
    pub parallel: bool,
}

/// The JSON envelope a model without native calls is instructed to write.
const JSON_OPEN: &[u8] = b"<tool_call>";
const JSON_CLOSE: &[u8] = b"}</tool_call>";

struct Builder(Grammar);

impl Builder {
    fn literal(&mut self, text: &[u8]) -> Result<u32> {
        self.0.check_capacity(1, 0, 0, 0)?;
        let bytes = text.iter().map(|&byte| TERMINAL | u32::from(byte)).collect();
        Ok(self.0.push_rule(vec![bytes]))
    }

    /// llama.cpp's SPACE_RULE (common/json-schema-to-grammar.cpp): empty, one
    /// space, or 1-2 newlines followed by up to 20 spaces or tabs.
    fn space(&mut self) -> Result<u32> {
        let space = self.0.push_rule(vec![vec![]]);
        let single = self.literal(b" ")?;
        let newline = self.literal(b"\n")?;
        let double = self.literal(b"\n\n")?;
        let indent = self.0.push_class(Bytes::of(b" \t"));
        let mut padding = self.0.push_rule(vec![vec![]]);
        for _ in 0..20 {
            padding = self.0.push_rule(vec![vec![], vec![indent, padding]]);
        }
        self.0.rules[space as usize].extend([
            vec![single],
            vec![newline, padding],
            vec![double, padding],
        ]);
        Ok(space)
    }

    fn alternative(&mut self, rule: u32, sequence: Vec<u32>) {
        self.0.rules[rule as usize].push(sequence);
    }

    /// Text that is free until a complete `marker`. The small prefix automaton
    /// is carried by the request's grammar, including across tokens,
    /// speculative rollback and sampler copies.
    fn text(&mut self, marker: &[u8], target: Option<u32>) -> Result<u32> {
        self.0.check_capacity(marker.len(), marker.len() * 256, 0, 0)?;
        Ok(until_marker(&mut self.0, marker, target, true, |_, _| true))
    }
}

fn marker(syntax: Option<&ToolSyntax>) -> &[u8] {
    syntax.map_or(JSON_OPEN, |syntax| &syntax.open)
}

/// `answer`, or free text without one, and calls of `tools`. Without a syntax
/// calls use the JSON envelope. `any` is the grammar of any JSON object.
pub fn with_tools(
    answer: Option<&Arc<Grammar>>,
    tools: &[Tool],
    calls: Calls,
    syntax: Option<&ToolSyntax>,
    any: &Grammar,
) -> Result<Grammar> {
    let Calls { required, parallel } = calls;
    let plain_answer = answer.is_none();
    let mut b = Builder(answer.map_or(any, |answer| answer).clone());
    b.0.stop_only_when_complete = !plain_answer && !parallel;
    b.0.automatic_tools = plain_answer && !required;
    let mut alternatives = Rule::new();
    if let Some(answer) = answer.filter(|_| !required) {
        alternatives.push(vec![answer.root]);
    }
    let tagged = syntax.is_some_and(|syntax| syntax.tagged.is_some());
    // Tagged calls in one shared block (DeepSeek's) or one block each
    // (Qwen's).
    let block_close = syntax.map(|syntax| &syntax.block_close).filter(|close| !close.is_empty());
    let separator = syntax.map_or(&b""[..], |syntax| &syntax.call_separator);
    let marker = marker(syntax);
    let next_call = [separator, marker].concat();
    let end = b.literal(syntax.map_or(JSON_CLOSE, |syntax| &syntax.close))?;
    let calls = b.0.push_rule(vec![]);
    // Without an answer, ordinary text remains unconstrained until a marker.
    let prose = if plain_answer { Some(b.text(marker, Some(calls))?) } else { None };
    // As in llama.cpp's DeepSeek V4 and Qwen3-Coder parsers, calls end the
    // output: parallel calls share one DeepSeek block, Qwen calls may follow
    // each other, and no text may follow them. Text after a call is where
    // echoed framing used to leak into content (#383, #438).
    let mut after = match prose {
        Some(prose) if !tagged && block_close.is_none() => {
            if parallel {
                prose
            } else {
                b.text(marker, None)?
            }
        }
        _ => {
            let after = b.0.push_rule(vec![vec![]]);
            if tagged && block_close.is_none() {
                let space = b.space()?;
                b.0.rules[after as usize] = vec![vec![space]];
                if parallel {
                    let next = b.literal(&next_call)?;
                    b.alternative(after, vec![space, next, calls]);
                }
            } else if parallel && block_close.is_none() {
                let next = b.literal(&next_call)?;
                b.alternative(after, vec![next, calls]);
            }
            after
        }
    };
    if let Some(close) = block_close {
        let finish = b.literal(close)?;
        let tail = b.0.push_rule(vec![vec![finish, after]]);
        if parallel {
            let mut next = vec![calls];
            if !separator.is_empty() {
                next.insert(0, b.literal(separator)?);
            }
            b.alternative(tail, next);
        }
        after = tail;
    }
    let mut imported = BTreeMap::new();
    if let Some(answer) = answer {
        imported.insert(Arc::as_ptr(answer), answer.root);
    }
    // Native headers may end the reasoning phase.
    let header = syntax.filter(|syntax| syntax.reasoning_header);
    if let Some(syntax) = header {
        b.0.reasoning_tool_prefix = [&syntax.open[..], &syntax.name_prefix].concat();
        b.0.reasoning_tool_root = b.0.push_rule(vec![]);
    }
    for Tool { name, arguments } in tools {
        let begin = match syntax {
            None => {
                let name = json::quoted(&String::from_utf8_lossy(name))?;
                b.literal(format!("{{\"name\":{name},\"arguments\":").as_bytes())?
            }
            Some(syntax) => {
                if name.iter().any(|byte| syntax.name_delimiters.contains(byte)) {
                    return invalid(format!(
                        "function name cannot be written in this tool syntax: {}",
                        String::from_utf8_lossy(name)
                    ));
                }
                b.literal(&[&syntax.name_prefix[..], &header_tail(syntax, name)].concat())?
            }
        };
        let root = match imported.get(&Arc::as_ptr(arguments)) {
            Some(&root) => root,
            None => {
                b.0.check_capacity(
                    arguments.rules.len(),
                    arguments.classes.len(),
                    arguments.lexemes.len(),
                    arguments.argument_sets.len(),
                )?;
                let root = b.0.import(arguments);
                b.0.work += arguments.work;
                imported.insert(Arc::as_ptr(arguments), root);
                root
            }
        };
        b.alternative(calls, vec![begin, root, end, after]);
        if let Some(syntax) = header {
            let named = b.literal(&header_tail(syntax, name))?;
            b.alternative(b.0.reasoning_tool_root, vec![named, root, end, after]);
        }
    }
    match prose.filter(|_| !required) {
        Some(prose) => alternatives.push(vec![prose]),
        None => {
            // A provider call starts at its marker. Unbounded whitespace would
            // let a model refuse a required call with newlines until its token
            // limit.
            let mut call = Vec::new();
            if syntax.is_some() {
                call.push(b.space()?);
            }
            call.extend([b.literal(marker)?, calls]);
            alternatives.push(call);
        }
    }
    b.0.check_capacity(1, 0, 0, 0)?;
    b.0.root = b.0.push_rule(alternatives);
    Ok(b.0)
}

/// A call's header after the name prefix.
fn header_tail(syntax: &ToolSyntax, name: &[u8]) -> Vec<u8> {
    let mut tail = [name, &syntax.name_suffix].concat();
    if !syntax.repeat_prefix.is_empty() || !syntax.repeat_suffix.is_empty() {
        tail.extend([&syntax.repeat_prefix, name, &syntax.repeat_suffix].concat());
    }
    tail
}

/// Text that never completes the marker of a call; a complete `end`, unless
/// that is empty, ends it.
pub fn without_tools(syntax: Option<&ToolSyntax>, end: &[u8], any: &Grammar) -> Result<Grammar> {
    let marker = marker(syntax);
    let mut b = Builder(any.clone());
    b.0.stop_only_when_complete = false;
    b.0.automatic_tools = true;
    b.literal(syntax.map_or(JSON_CLOSE, |syntax| &syntax.close))?;
    b.0.push_rule(vec![]);
    // The states are the proper prefixes of both literals, each byte moving
    // to the longest suffix that is one.
    let mut states: Vec<&[u8]> = vec![b""];
    for literal in [marker, end] {
        for length in 1..literal.len() {
            if !states.contains(&&literal[..length]) {
                states.push(&literal[..length]);
            }
        }
    }
    b.0.check_capacity(states.len() + 1, states.len() * 256, 0, 0)?;
    let base = b.0.rules.len() as u32;
    let ended = base + states.len() as u32;
    for state in &states {
        let mut transitions = BTreeMap::<u32, Bytes>::new();
        for byte in 0..=u8::MAX {
            let text = [state, &[byte][..]].concat();
            if text.ends_with(marker) {
                continue;
            }
            let next = if !end.is_empty() && text.ends_with(end) {
                ended
            } else {
                let mut next = 0;
                for (other, prefix) in states.iter().enumerate() {
                    if prefix.len() > states[next].len() && text.ends_with(prefix) {
                        next = other;
                    }
                }
                base + next as u32
            };
            transitions.entry(next).or_default().insert(byte);
        }
        let mut rule = vec![vec![]];
        for (target, bytes) in transitions {
            rule.push(vec![b.0.push_class(bytes), target]);
        }
        b.0.push_rule(rule);
    }
    b.0.push_rule(vec![vec![]]);
    b.0.root = base;
    Ok(b.0)
}
