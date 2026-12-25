//! A model's tokens as a prefix tree, and the ones a grammar admits.

use std::collections::HashMap;
use std::rc::Rc;

use crate::error::{Failure, Result};
use crate::grammar::Grammar;
use crate::lexeme::Lexeme;
use crate::matcher::{self, Stack, Stacks};

const NONE: u32 = u32::MAX;
const MAX_TOKENS: usize = 1_048_576;
const MAX_NODES: usize = 4_000_000;
const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_TOKEN_BYTES: usize = 4096;
/// Tree nodes one mask may visit.
const MAX_WORK: usize = 2_000_000;
/// Interned states of one mask; a limit of the cache, not of the language.
const MAX_LIVE_STATES: usize = 8191;

struct Piece {
    text: Box<[u8]>,
    stop: bool,
}

/// Flat links avoid tiny heap allocations.
struct Node {
    child: u32,
    sibling: u32,
    token: u32,
    byte: u8,
}

pub struct Vocabulary {
    nodes: Vec<Node>,
    pieces: Vec<Piece>,
    /// Tokens with the same text, linked from the node.
    next_token: Vec<u32>,
    /// Tokens that can hold the start of a reasoning phase's end.
    boundary_tokens: Vec<u32>,
    max_token_bytes: usize,
}

/// Finds children while the tree is built: dense tables for nodes with many.
struct Builder {
    nodes: Vec<Node>,
    dense_ids: Vec<u32>,
    dense: Vec<[u32; 256]>,
}

impl Builder {
    fn child(&mut self, node: u32, byte: u8) -> Result<u32> {
        let at = node as usize;
        let mut index = self.dense_ids[at];
        let mut child;
        if index != NONE {
            child = self.dense[index as usize][usize::from(byte)];
        } else {
            child = self.nodes[at].child;
            let mut searched = 0;
            while child != NONE && self.nodes[child as usize].byte != byte {
                child = self.nodes[child as usize].sibling;
                searched += 1;
            }
            if searched >= 8 && self.dense.len() < 8192 {
                index = self.dense.len() as u32;
                self.dense_ids[at] = index;
                let mut entries = [NONE; 256];
                let mut edge = self.nodes[at].child;
                while edge != NONE {
                    entries[usize::from(self.nodes[edge as usize].byte)] = edge;
                    edge = self.nodes[edge as usize].sibling;
                }
                self.dense.push(entries);
            }
        }
        if child != NONE {
            return Ok(child);
        }
        if self.nodes.len() >= MAX_NODES {
            return Err(Failure::Argument("constraint token trie exceeds its node limit"));
        }
        child = self.nodes.len() as u32;
        let sibling = std::mem::replace(&mut self.nodes[at].child, child);
        if index != NONE {
            self.dense[index as usize][usize::from(byte)] = child;
        }
        self.nodes.push(Node { child: NONE, sibling, token: NONE, byte });
        self.dense_ids.push(NONE);
        Ok(child)
    }
}

impl Vocabulary {
    /// `read` hands out a token's text and whether it stops the output. It is
    /// called for each token in turn, up to the first that breaks a limit.
    pub fn new(count: u32, mut read: impl FnMut(u32) -> Result<(Box<[u8]>, bool)>) -> Result<Self> {
        let size = count as usize;
        if size == 0 || size > MAX_TOKENS {
            return Err(Failure::Argument("constraint vocabulary size is unsupported"));
        }
        let expected = (size * 4).min(MAX_NODES);
        let mut builder =
            Builder { nodes: Vec::new(), dense_ids: vec![0], dense: vec![[NONE; 256]] };
        builder.nodes.try_reserve(expected)?;
        builder.dense_ids.try_reserve(expected)?;
        builder.nodes.push(Node { child: NONE, sibling: NONE, token: NONE, byte: 0 });
        let mut vocabulary = Self {
            nodes: Vec::new(),
            pieces: Vec::with_capacity(size),
            next_token: vec![NONE; size],
            boundary_tokens: Vec::new(),
            max_token_bytes: 0,
        };
        let mut total = 0;
        for token in 0..count {
            let (text, stop) = read(token)?;
            let plain = !stop && !text.is_empty();
            if !plain || text.contains(&b'<') {
                vocabulary.boundary_tokens.push(token);
            }
            total += text.len();
            if total > MAX_BYTES {
                return Err(Failure::Argument("constraint vocabulary exceeds 64 MiB"));
            }
            if !plain {
                vocabulary.pieces.push(Piece { text, stop });
                continue;
            }
            if text.len() > MAX_TOKEN_BYTES {
                return Err(Failure::Argument("constraint vocabulary token exceeds 4096 bytes"));
            }
            vocabulary.max_token_bytes = vocabulary.max_token_bytes.max(text.len());
            let node = text.iter().try_fold(0, |node, &byte| builder.child(node, byte))?;
            let first = &mut builder.nodes[node as usize].token;
            vocabulary.next_token[token as usize] = std::mem::replace(first, token);
            vocabulary.pieces.push(Piece { text, stop });
        }
        vocabulary.nodes = builder.nodes;
        Ok(vocabulary)
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }

    pub fn text(&self, token: u32) -> &[u8] {
        self.pieces.get(token as usize).map_or(&[], |piece| &piece.text)
    }

    fn piece(&self, token: u32) -> Result<&Piece> {
        self.pieces.get(token as usize).ok_or(Failure::Range)
    }

    fn children(&self, node: u32) -> impl Iterator<Item = (u32, u8)> {
        let mut child = self.nodes[node as usize].child;
        std::iter::from_fn(move || {
            let node = self.nodes.get(child as usize)?;
            Some((std::mem::replace(&mut child, node.sibling), node.byte))
        })
    }

    fn tokens(&self, node: u32) -> impl Iterator<Item = u32> {
        let mut token = self.nodes[node as usize].token;
        std::iter::from_fn(move || {
            let next = *self.next_token.get(token as usize)?;
            Some(std::mem::replace(&mut token, next))
        })
    }

    /// Whether `token` may follow `state`.
    pub fn allows(&self, grammar: &Grammar, state: &[Stack], token: u32) -> Result<bool> {
        let piece = self.piece(token)?;
        let complete = matcher::is_complete(state);
        if grammar.stop_only_when_complete && complete {
            return Ok(piece.stop);
        }
        if piece.stop {
            return Ok(complete);
        }
        if piece.text.is_empty() {
            return Ok(grammar.automatic_tools && complete);
        }
        Ok(matcher::advance_all(grammar, state, &piece.text)?.is_some())
    }

    /// The state after `token`, or `None` for the same state.
    pub fn accept(&self, grammar: &Grammar, state: &[Stack], token: u32) -> Result<Option<Stacks>> {
        const INVALID: Failure = Failure::Runtime("invalid token accepted by JSON constraint");
        let piece = self.piece(token)?;
        if (piece.stop || (grammar.automatic_tools && piece.text.is_empty()))
            && matcher::is_complete(state)
        {
            return Ok(None);
        }
        if piece.stop || piece.text.is_empty() {
            return Err(INVALID);
        }
        matcher::advance_all(grammar, state, &piece.text)?.map(Some).ok_or(INVALID)
    }

    /// Sets a byte of `mask`, which is zero and as long as the vocabulary,
    /// for every token that may follow `state`.
    pub fn mask(&self, grammar: &Grammar, state: &[Stack], mask: &mut [u8]) -> Result<()> {
        let is_plain = |stack: &Stack| {
            stack.top_lexeme(grammar).is_some_and(|lexeme| lexeme.plain_reasoning(&stack.lexeme))
        };
        if state.iter().any(is_plain) {
            // Neither end of the phase can begin without '<', so most tokens
            // are valid without walking their bytes. The others still use the
            // complete grammar, including tokens that contain both an end and
            // constrained output.
            mask.fill(1);
            for &token in &self.boundary_tokens {
                mask[token as usize] = u8::from(self.allows(grammar, state, token)?);
            }
            return Ok(());
        }
        if matcher::is_complete(state) {
            for (allowed, piece) in mask.iter_mut().zip(&self.pieces) {
                *allowed =
                    u8::from(piece.stop || (grammar.automatic_tools && piece.text.is_empty()));
            }
            if grammar.stop_only_when_complete {
                return Ok(());
            }
        }
        Walk { vocabulary: self, grammar, mask, work: 0 }.run(state)?;
        if mask.iter().all(|&allowed| allowed == 0) {
            return Err(Failure::Runtime("JSON constraint has no valid token"));
        }
        Ok(())
    }

    /// Tokens that spell a prefix of `bytes`, at most `max_tokens`, each
    /// admitted by the grammar.
    ///
    /// Minimizes the token count, then the sum of the ids. In BPE
    /// vocabularies lower ids are earlier merges, so among equally short
    /// splits this selects the canonical one (`customer` + `_record` over
    /// `customer_r` + `ecord`). No token straddles JSON punctuation and
    /// letters.
    pub fn tokenize_forced_prefix(
        &self,
        grammar: &Grammar,
        state: &[Stack],
        bytes: &[u8],
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        let mut tokens = Vec::new();
        if max_tokens == 0 {
            return Ok(tokens);
        }
        let mut next: Option<Stacks> = None;
        for token in self.shortest_split(bytes) {
            let state = next.as_deref().unwrap_or(state);
            if tokens.len() >= max_tokens || !self.allows(grammar, state, token)? {
                break;
            }
            if let Some(after) = self.accept(grammar, state, token)? {
                next = Some(after);
            }
            tokens.push(token);
        }
        Ok(tokens)
    }

    fn shortest_split(&self, bytes: &[u8]) -> Vec<u32> {
        #[derive(Clone, Copy)]
        struct Best {
            count: u32,
            id_sum: u64,
            previous: usize,
            token: u32,
        }
        let mut best: Vec<Option<Best>> = vec![None; bytes.len() + 1];
        best[0] = Some(Best { count: 0, id_sum: 0, previous: 0, token: NONE });
        let mut farthest = 0;
        for start in 0..bytes.len() {
            let Some(from) = best[start] else { continue };
            let mut node = 0;
            let (mut letter, mut punctuation) = (false, false);
            for (end, &byte) in bytes.iter().enumerate().skip(start) {
                letter |= byte.is_ascii_alphabetic();
                punctuation |= b"\":,{}[]".contains(&byte);
                if end > start && letter && punctuation {
                    break;
                }
                let Some((child, _)) = self.children(node).find(|&(_, edge)| edge == byte) else {
                    break;
                };
                node = child;
                let Some(token) = self.tokens(node).min() else { continue };
                let count = from.count + 1;
                let id_sum = from.id_sum + u64::from(token);
                let better =
                    best[end + 1].is_none_or(|old| (count, id_sum) < (old.count, old.id_sum));
                if better {
                    best[end + 1] = Some(Best { count, id_sum, previous: start, token });
                    farthest = farthest.max(end + 1);
                }
            }
        }
        let mut path = Vec::new();
        while farthest > 0
            && let Some(step) = best[farthest]
        {
            path.push(step.token);
            farthest = step.previous;
        }
        path.reverse();
        path
    }
}

/// Transitions not computed yet, and refused ones.
const UNKNOWN: u32 = u32::MAX;
const REFUSED: u32 = u32::MAX - 1;

struct LiveState {
    stacks: Rc<Stacks>,
    /// Numbers retain their text, so their states rarely repeat: walk them
    /// without a table per state.
    direct: bool,
    next: [u32; 256],
}

impl LiveState {
    fn new(stacks: Rc<Stacks>, grammar: &Grammar) -> Self {
        let direct = stacks.iter().any(|stack| {
            stack.top_lexeme(grammar).is_some_and(|lexeme| !Lexeme::caches_transitions(lexeme))
        });
        Self { stacks, direct, next: [UNKNOWN; 256] }
    }
}

/// One walk over the tree. Long word tokens share both prefixes and string
/// transitions, so the states reached are interned; expanding a pushdown state
/// once per edge would otherwise dominate.
struct Walk<'a> {
    vocabulary: &'a Vocabulary,
    grammar: &'a Grammar,
    mask: &'a mut [u8],
    work: usize,
}

impl Walk<'_> {
    fn enter(&mut self, node: u32) -> Result<()> {
        self.work += 1;
        if self.work > MAX_WORK {
            return Err(Failure::Runtime("JSON token mask work limit exceeded"));
        }
        for token in self.vocabulary.tokens(node) {
            self.mask[token as usize] = 1;
        }
        Ok(())
    }

    fn run(&mut self, state: &[Stack]) -> Result<()> {
        let vocabulary = self.vocabulary;
        let first = Rc::new(state.to_vec());
        let mut known = HashMap::from([(Rc::clone(&first), 0u32)]);
        let mut states = vec![LiveState::new(first, self.grammar)];
        let mut pending = vec![(0u32, 0u32)];
        while let Some((node, current)) = pending.pop() {
            let at = current as usize;
            if states[at].direct {
                let stacks = Rc::clone(&states[at].stacks);
                self.run_direct(node, &stacks)?;
                continue;
            }
            self.enter(node)?;
            for (child, byte) in vocabulary.children(node) {
                let mut next = states[at].next[usize::from(byte)];
                if next == UNKNOWN {
                    let stacks = matcher::advance(self.grammar, &states[at].stacks, byte)?;
                    next = if stacks.is_empty() {
                        REFUSED
                    } else if let Some(&next) = known.get(&stacks) {
                        next
                    } else if states.len() >= MAX_LIVE_STATES {
                        self.run_direct(child, &stacks)?;
                        continue;
                    } else {
                        let next = states.len() as u32;
                        let stacks = Rc::new(stacks);
                        known.insert(Rc::clone(&stacks), next);
                        states.push(LiveState::new(stacks, self.grammar));
                        next
                    };
                    states[at].next[usize::from(byte)] = next;
                }
                if next != REFUSED {
                    pending.push((child, next));
                }
            }
        }
        Ok(())
    }

    fn run_direct(&mut self, node: u32, stacks: &[Stack]) -> Result<()> {
        let vocabulary = self.vocabulary;
        self.enter(node)?;
        let mut pending = Vec::new();
        let expand = |pending: &mut Vec<(u32, Stacks)>, node, stacks: &[Stack]| -> Result<()> {
            for (child, byte) in vocabulary.children(node) {
                let next = matcher::advance(self.grammar, stacks, byte)?;
                if !next.is_empty() {
                    pending.push((child, next));
                }
            }
            Ok(())
        };
        expand(&mut pending, node, stacks)?;
        while let Some((node, stacks)) = pending.pop() {
            self.enter(node)?;
            expand(&mut pending, node, &stacks)?;
        }
        Ok(())
    }
}
