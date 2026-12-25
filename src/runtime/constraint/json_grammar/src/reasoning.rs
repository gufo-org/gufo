//! A reasoning phase before an answer.

use std::sync::Arc;

use crate::automaton::until_marker;
use crate::error::{Failure, Result};
use crate::grammar::{Grammar, TERMINAL};
use crate::lexeme::{Lexeme, Reasoning, ReasoningEnd};

/// How the phase starts and ends; the C++ header documents `strict`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phase {
    pub close: Vec<u8>,
    /// Empty when the phase is open already.
    pub open: Vec<u8>,
    pub strict: usize,
    pub open_required: bool,
}

/// `answer` after the phase. No mutable phase belongs to the model or a cache:
/// the grammar's stack carries it through sampler copies, draft rejection and
/// request restarts.
pub fn with_reasoning(answer: &Grammar, phase: &Phase) -> Result<Grammar> {
    let Phase { close, open, strict, open_required } = phase;
    let strict = *strict;
    if close.is_empty() {
        return Err(Failure::Argument("reasoning close delimiter must not be empty"));
    }
    if strict >= close.len() {
        return Err(Failure::Argument("strict reasoning close must end inside it"));
    }
    if *open_required && open.is_empty() {
        return Err(Failure::Argument("a required reasoning opener must not be empty"));
    }
    let mut grammar = answer.clone();
    grammar.reasoning_rules = answer.rules.len() as u32;
    grammar.reasoning_lexemes = answer.lexemes.len() as u32;
    if answer.reasoning_tool_prefix.is_empty() {
        // Automatic calls must not turn a natural reasoning-only stop into a
        // mandatory call. The request's output cap also remains independent.
        let may_end = grammar.automatic_tools;
        // Past `strict` bytes of the close, only its next byte continues.
        let admits = |prefix, matched| strict == 0 || prefix < strict || matched == prefix + 1;
        grammar.root = until_marker(&mut grammar, close, Some(answer.root), may_end, admits);
    } else {
        let mut ends = |end| {
            let reasoning = Reasoning::new(&answer.reasoning_tool_prefix, end, close);
            grammar.push_lexeme(Arc::new(Lexeme::Reasoning(reasoning)))
        };
        let mut roots = vec![
            vec![ends(ReasoningEnd::Explicit), answer.root],
            vec![ends(ReasoningEnd::Tool), answer.reasoning_tool_root],
        ];
        if answer.automatic_tools {
            roots.extend([vec![], vec![ends(ReasoningEnd::Unfinished)]]);
        }
        grammar.root = grammar.push_rule(roots);
    }
    if !open.is_empty() {
        // The output starts with the provider's opener, then reasons, or
        // (unless the opener is required) answers directly.
        let mut opened: Vec<u32> = open.iter().map(|&byte| TERMINAL | u32::from(byte)).collect();
        opened.push(grammar.root);
        let mut rule = vec![opened];
        if !open_required {
            rule.insert(0, vec![answer.root]);
        }
        grammar.root = grammar.push_rule(rule);
    }
    Ok(grammar)
}
