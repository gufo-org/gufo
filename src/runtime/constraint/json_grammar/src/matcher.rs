//! The live alternatives of a grammar after some bytes, and the bytes it
//! forces next.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use crate::error::{Failure, Result};
use crate::grammar::{ARGUMENTS, Bytes, Grammar, LEAF, LEXEME, TERMINAL};
use crate::lexeme::Lexeme;

pub const MAX_STATES: usize = 8192;
const MAX_STACK: usize = 16_384;
const MAX_WORK: usize = 2_000_000;

const STATE_LIMIT: Failure = Failure::Runtime("JSON grammar state limit exceeded");
const STACK_LIMIT: Failure = Failure::Runtime("JSON grammar stack limit exceeded");

/// One way to read the text so far: what must follow, innermost last.
#[derive(Debug, Clone, Default, Eq)]
pub struct Stack {
    pub symbols: Vec<u32>,
    /// Progress through the lexeme on top.
    pub lexeme: Vec<u8>,
    /// The members read of the argument set the stack is in; they never nest.
    pub used: Vec<u64>,
}

/// Most stacks have no lexeme or argument set, and comparing the bytes of two
/// empty vectors is slow: glibc's AVX-512 `memcmp` reads their dangling
/// pointers under an empty mask, which takes the processor about 200 ns.
fn compare<T: Ord>(a: &[T], b: &[T]) -> Ordering {
    if a.is_empty() || b.is_empty() { a.len().cmp(&b.len()) } else { a.cmp(b) }
}

fn is_same<T: Eq>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len() && (a.is_empty() || a == b)
}

impl PartialEq for Stack {
    fn eq(&self, other: &Self) -> bool {
        is_same(&self.symbols, &other.symbols)
            && is_same(&self.lexeme, &other.lexeme)
            && is_same(&self.used, &other.used)
    }
}

impl Ord for Stack {
    fn cmp(&self, other: &Self) -> Ordering {
        compare(&self.symbols, &other.symbols)
            .then_with(|| compare(&self.lexeme, &other.lexeme))
            .then_with(|| compare(&self.used, &other.used))
    }
}

impl PartialOrd for Stack {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Stack {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (&self.symbols, &self.lexeme, &self.used).hash(state);
    }
}

impl Stack {
    /// The lexeme on top of the stack.
    pub fn top_lexeme<'g>(&self, grammar: &'g Grammar) -> Option<&'g Lexeme> {
        let &symbol = self.symbols.last()?;
        (symbol & LEXEME != 0).then(|| grammar.lexeme(symbol))
    }
}

/// Sorted and without duplicates, so that equal states compare equal. Empty
/// after a byte the grammar refuses.
pub type Stacks = Vec<Stack>;

fn normalize(stacks: &mut Stacks) {
    stacks.sort_unstable();
    stacks.dedup();
}

/// Replaces rules on top of stacks by their alternatives until each stack
/// ends in a class or a lexeme, or is complete. Also returns the steps taken.
fn expand(grammar: &Grammar, mut pending: Stacks) -> Result<(Stacks, usize)> {
    let mut output = Stacks::new();
    let mut work = 0;
    while let Some(mut stack) = pending.pop() {
        work += 1;
        if work > MAX_WORK || pending.len() + 1 + output.len() > MAX_STATES {
            return Err(STATE_LIMIT);
        }
        let Some(rule) = stack.symbols.pop_if(|symbol| *symbol & LEAF == 0) else {
            output.push(stack);
            continue;
        };
        if rule & ARGUMENTS != 0 {
            expand_arguments(grammar, stack, rule, &mut pending, output.len())?;
            continue;
        }
        let Some((last, choices)) = grammar.rules[rule as usize].split_last() else { continue };
        for sequence in choices {
            if stack.symbols.len() + sequence.len() > MAX_STACK {
                return Err(STACK_LIMIT);
            }
            let mut symbols = Vec::with_capacity(stack.symbols.len() + sequence.len().max(4));
            symbols.extend_from_slice(&stack.symbols);
            symbols.extend(sequence.iter().rev());
            pending.push(Stack { symbols, lexeme: stack.lexeme.clone(), used: stack.used.clone() });
        }
        // The last alternative takes over the stack and its buffers.
        if stack.symbols.len() + last.len() > MAX_STACK {
            return Err(STACK_LIMIT);
        }
        stack.symbols.extend(last.iter().rev());
        pending.push(stack);
    }
    normalize(&mut output);
    Ok((output, work))
}

fn expand_arguments(
    grammar: &Grammar,
    mut stack: Stack,
    symbol: u32,
    pending: &mut Stacks,
    finished: usize,
) -> Result<()> {
    let arguments = grammar.arguments(symbol);
    if stack.used.is_empty() {
        stack.used.resize(arguments.required.len(), 0);
    }
    if stack.symbols.len() + 2 > MAX_STACK {
        return Err(STACK_LIMIT);
    }
    let complete =
        stack.used.iter().zip(&arguments.required).all(|(used, needed)| used & needed == *needed);
    for (i, &member) in arguments.members.iter().enumerate() {
        if stack.used[i / 64] >> (i % 64) & 1 != 0 {
            continue;
        }
        if pending.len() + finished >= MAX_STATES {
            return Err(STATE_LIMIT);
        }
        let mut next = stack.clone();
        next.used[i / 64] |= 1 << (i % 64);
        next.symbols.extend([symbol, member]);
        pending.push(next);
    }
    if complete {
        stack.used.clear();
        pending.push(stack);
    }
    Ok(())
}

/// The first state, and the steps that reaching it took.
pub fn start(grammar: &Grammar) -> Result<(Stacks, usize)> {
    expand(grammar, vec![Stack { symbols: vec![grammar.root], ..Stack::default() }])
}

/// The state after `byte`.
pub fn advance(grammar: &Grammar, state: &[Stack], byte: u8) -> Result<Stacks> {
    let mut next = Stacks::with_capacity(state.len());
    for stack in state {
        let Some((&symbol, below)) = stack.symbols.split_last() else { continue };
        if symbol & TERMINAL != 0 {
            if grammar.class(symbol).contains(byte) {
                next.push(Stack {
                    symbols: below.to_vec(),
                    lexeme: stack.lexeme.clone(),
                    used: stack.used.clone(),
                });
            }
            continue;
        }
        let lexeme = grammar.lexeme(symbol);
        if !lexeme.allows_byte(byte) {
            continue;
        }
        let mut progress = stack.lexeme.clone();
        let result = lexeme.advance(&mut progress, byte);
        if result.prefix {
            next.push(Stack {
                symbols: stack.symbols.clone(),
                lexeme: progress,
                used: stack.used.clone(),
            });
        }
        if result.complete {
            next.push(Stack {
                symbols: below.to_vec(),
                lexeme: Vec::new(),
                used: stack.used.clone(),
            });
        }
    }
    expand(grammar, next).map(|(state, _)| state)
}

/// The state after all of `bytes`, or `None` where the grammar refuses one.
pub fn advance_all(grammar: &Grammar, state: &[Stack], bytes: &[u8]) -> Result<Option<Stacks>> {
    let mut next: Option<Stacks> = None;
    for &byte in bytes {
        let after = advance(grammar, next.as_deref().unwrap_or(state), byte)?;
        if after.is_empty() {
            return Ok(None);
        }
        next = Some(after);
    }
    Ok(Some(next.unwrap_or_else(|| state.to_vec())))
}

pub fn is_complete(state: &[Stack]) -> bool {
    state.iter().any(|stack| stack.symbols.is_empty())
}

/// Until the close or a call header completes, some stack still holds a
/// reasoning rule or lexeme, even where another reads the close's last byte.
pub fn in_reasoning(grammar: &Grammar, state: &[Stack]) -> bool {
    state.iter().flat_map(|stack| &stack.symbols).any(|&symbol| {
        if symbol & TERMINAL != 0 {
            false
        } else if symbol & LEXEME != 0 {
            symbol & !LEXEME >= grammar.reasoning_lexemes
        } else {
            symbol & ARGUMENTS == 0 && symbol >= grammar.reasoning_rules
        }
    })
}

/// The state that stands for all states with the same mask, for tokens of at
/// most `token_bytes` bytes.
pub fn canonical<'a>(
    grammar: &Grammar,
    state: &'a [Stack],
    token_bytes: usize,
) -> Cow<'a, [Stack]> {
    let mut canonical = Cow::Borrowed(state);
    let mut lexeme = Vec::new();
    for (i, stack) in state.iter().enumerate() {
        if stack.lexeme.is_empty() {
            continue;
        }
        let Some(top) = stack.top_lexeme(grammar) else { continue };
        lexeme.clone_from(&stack.lexeme);
        top.canonicalize(&mut lexeme, token_bytes);
        if lexeme != stack.lexeme {
            canonical.to_mut()[i].lexeme.clone_from(&lexeme);
        }
    }
    if let Cow::Owned(stacks) = &mut canonical {
        normalize(stacks);
    }
    canonical
}

/// The whitespace a request's JSON writes at each place, where it was seen.
#[derive(Debug, Clone, Copy, Default)]
pub struct WhitespaceStyle<'a> {
    pub after_open: Option<&'a [u8]>,
    pub before_close: Option<&'a [u8]>,
    pub after_colon: Option<&'a [u8]>,
    pub after_comma: Option<&'a [u8]>,
}

impl<'a> WhitespaceStyle<'a> {
    fn is_indented(&self) -> bool {
        [self.after_open, self.after_comma].into_iter().flatten().any(|ws| ws.contains(&b'\n'))
    }

    /// What this style writes between `previous` and `next`; `None` when that
    /// is not known.
    fn between(&self, previous: u8, next: u8, depth_changed: bool) -> Option<&'a [u8]> {
        let indented = self.is_indented();
        if depth_changed && indented {
            return None;
        }
        let closes = matches!(next, b'}' | b']');
        if matches!(next, b':' | b',') || matches!(previous, b' ' | b'\t') {
            return Some(b"");
        }
        match previous {
            b'\n' => {
                let ws = if closes {
                    self.before_close?
                } else {
                    self.after_comma.or(self.after_open)?
                };
                Some(ws.strip_prefix(b"\n").unwrap_or(ws))
            }
            _ if closes => {
                self.before_close.or((self.after_open.is_some() && !indented).then_some(b""))
            }
            b':' => self.after_colon,
            b',' => self.after_comma.or(self.after_open),
            b'{' | b'[' => self.after_open,
            0 => Some(b""),
            _ => None,
        }
    }
}

/// The text the grammar admits as the only continuation, up to `max_bytes`.
/// Optional whitespace follows `style`; without one it ends the prefix.
pub fn forced_prefix(
    grammar: &Grammar,
    state: &[Stack],
    max_bytes: usize,
    style: Option<&WhitespaceStyle<'_>>,
    previous_byte: u8,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if state.is_empty() {
        return Ok(out);
    }
    let mut state = state.to_vec();
    let mut previous = previous_byte;
    let mut depth_changed = false;
    while out.len() < max_bytes && !is_complete(&state) && !in_reasoning(grammar, &state) {
        let mut bytes = Bytes::default();
        let mut optional_ws = false;
        let mut open = false;
        for stack in &state {
            match stack.top_lexeme(grammar) {
                Some(Lexeme::Whitespace) => optional_ws = true,
                Some(_) => {
                    open = true;
                    break;
                }
                None => {
                    if let Some(&symbol) = stack.symbols.last() {
                        bytes.add(grammar.class(symbol));
                    }
                }
            }
        }
        let forced = if open { None } else { bytes.single() };
        let Some(forced) = forced else {
            // Even when the value after a colon offers a choice (boolean,
            // number, union), write the space seen after colons, so that
            // tokenizers match their merged `": "` token instead of stopping
            // at the bare `":"`.
            if let Some(space) = style.and_then(|style| style.after_colon)
                && optional_ws
                && !out.is_empty()
                && previous == b':'
                && out.len() + space.len() <= max_bytes
                && advance_all(grammar, &state, space)?.is_some()
            {
                out.extend_from_slice(space);
            }
            break;
        };
        let ws = if optional_ws {
            style.and_then(|style| style.between(previous, forced, depth_changed))
        } else {
            Some(&b""[..])
        };
        let Some(ws) = ws.filter(|ws| out.len() + ws.len() < max_bytes) else { break };
        let Some(after) = advance_all(grammar, &state, &[ws, &[forced]].concat())? else {
            break;
        };
        state = after;
        out.extend_from_slice(ws);
        out.push(forced);
        depth_changed |= matches!(forced, b'{' | b'[' | b'}' | b']');
        previous = forced;
    }
    Ok(out)
}
