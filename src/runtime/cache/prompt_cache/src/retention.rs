//! Which RAM checkpoint leaves when bytes or records run out. The rules are
//! documented at `RetentionPolicy` in `src/runtime/cache/retention.hpp`, whose
//! class owns the checkpoints and carries out what is decided here.

use crate::ledger::Ledger;
use crate::trie::Token;
use std::cell::Cell;
use std::sync::Arc;

/// Record sets are `u128` bits by slot.
pub const RECORD_LIMIT: usize = 128;
/// Fraction of the RAM budget a cheap conversation keeps its recency for.
const CHEAP_GRACE: u64 = 16;
/// An unchanged retry's full-prompt copy may replace the checkpoint it was
/// restored from when only the assistant framing separates them: the copy
/// covers every prompt the source did except an edit inside those few tokens,
/// and no other conversation loses a checkpoint.
const RETRY_FRAMING: u64 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Purpose {
    Retry = 0,
    History = 1,
    Continuation = 2,
    BranchPoint = 3,
}

impl Purpose {
    pub fn from_index(index: u8) -> Option<Self> {
        Some(match index {
            0 => Self::Retry,
            1 => Self::History,
            2 => Self::Continuation,
            3 => Self::BranchPoint,
            _ => return None,
        })
    }
    fn continues(self) -> bool {
        matches!(self, Self::Continuation | Self::BranchPoint)
    }
    /// The highest rank a capture with this purpose may evict.
    fn max_rank(self) -> u32 {
        match self {
            Self::Retry => 0,
            Self::History => 1,
            Self::Continuation | Self::BranchPoint => 3,
        }
    }
}

/// What a checkpoint restores: its tokens under one compatibility and input
/// identity.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sequence<'a> {
    pub tokens: &'a [Token],
    pub compatibility: &'a [u8],
    pub input: &'a [u8],
}

impl Sequence<'_> {
    fn same_identity(&self, other: &Self) -> bool {
        self.compatibility == other.compatibility && self.input == other.input
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Chunk {
    /// Equal exactly for the same live immutable chunk.
    pub id: usize,
    pub bytes: usize,
}

/// One component of a checkpoint. Chunks align by row: `first` is the chunk
/// number of the first one, past 0 for a window.
#[derive(Debug, Clone, Default)]
pub struct Component {
    pub id: u32,
    pub first: usize,
    pub chunks: Vec<Chunk>,
}

impl Component {
    fn end(&self) -> usize {
        self.first + self.chunks.len()
    }
    fn at(&self, row: usize) -> Option<usize> {
        self.chunks.get(row.checked_sub(self.first)?).map(|chunk| chunk.id)
    }
}

/// How a record's conversation was used, which its exact replacement keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reuse {
    /// Admitted bytes at the conversation's last reuse.
    pub reused_at: Option<u64>,
    pub frontier_used: bool,
    /// Admitted by a turn that reused a cached prefix. A restore of this
    /// record by another request does not set it.
    pub turn_reused: bool,
}

/// A checkpoint to retain.
pub struct Admission {
    pub id: u64,
    pub generated: bool,
    pub persistable: bool,
    pub purpose: Purpose,
    pub stable: u64,
    /// 0 for a turn of its own.
    pub turn: u64,
    /// This turn itself reused a prefix, of `reused_tokens`.
    pub reused: bool,
    pub reused_tokens: u64,
    pub inherited: Reuse,
    /// Row and private bytes, by which a short prompt counts as cheap.
    pub row_bytes: usize,
    pub state_bytes: usize,
    /// Payload never shared with another checkpoint: tails, private state.
    pub own_bytes: usize,
    pub components: Vec<Component>,
}

pub struct Record {
    pub id: u64,
    pub boundary: u64,
    pub generated: bool,
    pub persistable: bool,
    pub purpose: Purpose,
    pub last_used: u64,
    pub reuse: Reuse,
    stable: u64,
    turn: u64,
    /// Admitted bytes after the admission or last use.
    used_bytes: u64,
    /// Two continuations once extended this record directly.
    forked: bool,
    /// A short prompt, which is cheap to prefill again.
    small: bool,
    /// Retained records extending this one, and each one's next token.
    below: u128,
    end: End,
    next: Box<[Token; RECORD_LIMIT]>,
    own_bytes: usize,
    components: Vec<Component>,
}

/// The capture that needs room.
pub struct Request<'a> {
    pub sequence: Sequence<'a>,
    pub purpose: Purpose,
    pub source: u64,
    pub protected: &'a [u64],
    pub preserve_source: bool,
    pub reused: bool,
    pub reused_tokens: u64,
    pub optional_frontier: bool,
    pub supersedes_prefixes: bool,
}

/// What only the owner of a record's payload knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Question {
    /// A disk job pins the record: removing it frees nothing until the write
    /// ends, and would only drop a restorable boundary.
    Persisting = 0,
    /// Removing the record returns memory the request can use. Asked at most
    /// once per record and selection.
    ReturnsMemory = 1,
    /// The record itself has a complete copy on disk.
    Durable = 2,
    /// Any entry at the record's boundary has one.
    DurableCopy = 3,
}
pub type Ask<'a> = &'a dyn Fn(Question, usize) -> bool;

/// The last tokens of a sequence. Conversations share long system prompts, so
/// these tell most of them apart without reading the tokens of every record,
/// which are rarely in the CPU's caches.
type End = [Token; 4];
fn end(tokens: &[Token]) -> End {
    tokens.last_chunk().copied().unwrap_or_else(|| {
        let mut end = End::default();
        end[..tokens.len()].copy_from_slice(tokens);
        end
    })
}

fn bits(mut set: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let slot = (set != 0).then(|| set.trailing_zeros() as usize)?;
        set &= set - 1;
        Some(slot)
    })
}
fn has(set: u128, slot: usize) -> bool {
    set >> slot & 1 != 0
}

/// The records a request's tokens extend or equal, and those of its identity.
struct Incoming<'a> {
    sequences: &'a [Sequence<'a>],
    request: &'a Request<'a>,
    tokens: u64,
    prefixes: u128,
    related: u128,
}

pub struct Retention {
    ledger: Arc<Ledger>,
    records: Vec<Option<Record>>,
    size: usize,
    clock: u64,
    /// Unique payload bytes admitted so far; measures budget turnover.
    admitted_bytes: u64,
    /// Payload bytes of all records, shared chunks once.
    payload_bytes: usize,
}

impl Retention {
    /// `limit` is at most `RECORD_LIMIT`.
    pub fn new(ledger: Arc<Ledger>, limit: usize) -> Option<Self> {
        if limit == 0 || limit > RECORD_LIMIT {
            return None;
        }
        let records = std::iter::repeat_with(|| None).take(limit).collect();
        Some(Self { ledger, records, size: 0, clock: 0, admitted_bytes: 0, payload_bytes: 0 })
    }

    pub fn limit(&self) -> usize {
        self.records.len()
    }
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    fn live(&self) -> impl DoubleEndedIterator<Item = (usize, &Record)> {
        self.records.iter().enumerate().filter_map(|(i, r)| Some((i, r.as_ref()?)))
    }
    pub fn get(&self, slot: usize) -> Option<&Record> {
        self.records.get(slot)?.as_ref()
    }
    /// The records of a `below` set or of a slot found by `live`.
    fn record(&self, slot: usize) -> &Record {
        self.get(slot).expect("a related record is retained")
    }
    pub fn find(&self, id: u64) -> Option<usize> {
        self.live().find(|(_, record)| record.id == id).map(|(slot, _)| slot)
    }

    fn branch(&self, slot: usize) -> bool {
        let e = self.record(slot);
        let peers =
            || bits(e.below).map(|i| (i, self.record(i))).filter(|(_, r)| r.purpose.continues());
        if e.forked {
            // A shared fallback can precede the actual divergence by hundreds
            // of tokens. Its immediate next token then agrees on both
            // branches. Use the recorded prefix relation to protect it while
            // both branches live.
            let mut deepest: Option<(usize, &Record)> = None;
            for (i, peer) in peers() {
                match deepest {
                    Some((at, deep)) if !has(deep.below, i) => {
                        if !has(peer.below, at) {
                            return true;
                        }
                    }
                    _ => deepest = Some((i, peer)),
                }
            }
        }
        if !e.purpose.continues() {
            return false;
        }
        let mut learned = e.purpose == Purpose::BranchPoint;
        let mut next = None;
        for (i, peer) in peers() {
            learned &= peer.purpose != Purpose::BranchPoint;
            if *next.get_or_insert(e.next[i]) != e.next[i] {
                return true;
            }
        }
        learned
    }

    /// The rank of a record: 0 disposable, 3 a last copy or fork.
    fn priority(&self, slot: usize, incoming: Option<&Incoming>) -> u32 {
        let e = self.record(slot);
        if self.branch(slot) {
            return 3;
        }
        // Before its first restore a generated copy is speculative extra
        // state. Let prompt captures reclaim it before losing an exact retry
        // checkpoint.
        if e.generated && !e.reuse.frontier_used && !e.forked {
            return 0;
        }
        if incoming.is_some_and(|r| r.request.purpose.continues() && r.extends(slot, e)) {
            return match e.purpose {
                Purpose::Retry => 0,
                Purpose::History => 1,
                _ => 2,
            };
        }
        // An exact prompt that was actually restored is no longer a disposable
        // retry copy. Unrelated cold retries must not evict it immediately
        // merely because its earlier stable prefix is also retained. Advancing
        // the same history above still permits replacement; reuse protection
        // ages by bytes. A warm turn marks its new copy reused too, but only a
        // restore sets frontier_used: an unrestored copy still yields to its
        // stable boundary, which the conversation's next turn resumes from
        // (#1932).
        if e.purpose == Purpose::Retry && e.reuse.frontier_used && self.fresh(e, self.turnover()) {
            return 3;
        }
        for (i, peer) in self.live().filter(|(_, peer)| peer.purpose.continues()) {
            match e.purpose {
                Purpose::Retry if peer.boundary <= e.stable && has(peer.below, slot) => return 0,
                Purpose::History if has(e.below, i) => return 1,
                Purpose::Continuation | Purpose::BranchPoint if has(e.below, i) => return 2,
                _ => {}
            }
        }
        3
    }

    fn turnover(&self) -> u64 {
        self.ledger.limits().ram_bytes as u64
    }
    /// The conversation was reused within one turnover of the budget.
    fn fresh(&self, e: &Record, turnover: u64) -> bool {
        e.reuse.reused_at.is_some_and(|at| self.admitted_bytes - at < turnover)
    }
    fn recency(&self, e: &Record) -> u64 {
        bits(e.below).map(|i| self.record(i).last_used).fold(e.last_used, u64::max)
    }

    pub fn rank(&self, slot: usize, sequences: &[Sequence], request: Option<&Request>) -> u32 {
        let incoming = request.map(|request| self.incoming(sequences, request));
        self.priority(slot, incoming.as_ref())
    }

    /// Under byte pressure the lowest order leaves first.
    fn pressure_order(&self, slot: usize, r: &Incoming, priority: u32, ask: Ask) -> [u64; 6] {
        let e = self.record(slot);
        if priority == 0 {
            let used = u64::from(!e.generated || e.reuse.frontier_used);
            return [0, used, e.last_used, 0, 0, 0];
        }
        let turnover = self.turnover();
        let fresh = |x: &Record| self.fresh(x, turnover);
        // A new short conversation keeps its recency for a sixteenth of the
        // budget: otherwise the next unrelated request evicts it ahead of
        // stale ones, and its follow-up misses. Older ones still give way
        // before deep idle ones.
        let young = |x: &Record| self.admitted_bytes - x.used_bytes < turnover / CHEAP_GRACE;
        let graced = |x: &Record| young(x) || bits(x.below).any(|i| young(self.record(i)));
        // A short prompt is cheap to prefill again. Once reused it competes by
        // recency with unreused conversations instead: evicting the checkpoint
        // a retry restored one request ago turns its next turn into a full
        // miss. A shared system/tools prefix of the incoming prompt is also
        // not cheap: removing it to admit the new conversation leaves the next
        // one with no checkpoint at the prefix they share (tool-agent peers).
        let cheap = e.small && !r.extends(slot, e);
        if cheap && !fresh(e) && !graced(e) {
            return [1, 0, e.last_used, 0, 0, 0];
        }
        let below = || bits(e.below).map(|i| self.record(i));
        let reused = fresh(e) || below().any(fresh);
        let ever_reused = e.reuse.turn_reused || below().any(|x| x.reuse.turn_reused);
        let recency = self.recency(e);
        let covered = e.below != 0;
        let rooted = self.live().any(|(_, x)| has(x.below, slot));
        let fork = e.forked || self.branch(slot);
        // Shared boundaries outlive the leaves that extend them: forks, and
        // the shallowest history boundary, which other prompts may also reach.
        let root = matches!(e.purpose, Purpose::History | Purpose::BranchPoint);
        let shared = fork || (covered && !rooted && root);
        let depth = u64::MAX - e.boundary;
        let durable = u64::from(!ask(Question::Durable, slot));
        if reused && !cheap {
            // Count turns, not captures: prompt, stable and generated
            // checkpoints of one request must not age its predecessor several
            // times. Retain the two newest covered turns ahead of older
            // covered history under pressure.
            let mut turns = [0; 3];
            let mut count = 0;
            for peer in below().filter(|x| x.purpose.continues() && x.turn > e.turn) {
                if count < turns.len() && !turns[..count].contains(&peer.turn) {
                    turns[count] = peer.turn;
                    count += 1;
                }
            }
            let role = match (fork, covered) {
                (true, _) => 3,
                (false, true) => u64::from(count < turns.len()),
                (false, false) => 2,
            };
            return [3, durable, role, recency, depth, 0];
        }
        // The grace protects a short checkpoint against other short ones and
        // deep conversations no turn continued from cache, never against a
        // deep one a turn did: its next turn would prefill the whole history
        // again (#1932). A restore alone, such as of a shared system prompt
        // that another conversation starts from, does not count. Such a
        // conversation keeps at least the recency of the newest graced short
        // checkpoint, and outlives it on equal recency. Its own recency still
        // orders it against other lifted ones, so they leave least recently
        // used first, not deepest first.
        let mut order = 2 * recency;
        if !cheap && ever_reused {
            for (i, peer) in self.live().filter(|&(i, _)| i != slot) {
                if peer.small && !fresh(peer) && graced(peer) && !r.extends(i, peer) {
                    order = order.max(2 * self.recency(peer) + 1);
                }
            }
        }
        let role = if shared { 2 } else { u64::from(!covered) };
        [2, durable, order, recency, role, depth]
    }

    /// The records whose tokens start `tokens`. Comparing the longest first
    /// settles each conversation with one long comparison: what a prefix
    /// extends is a prefix too.
    fn prefixes(&self, sequences: &[Sequence], tokens: &[Token]) -> u128 {
        let mut longest = [(0, 0); RECORD_LIMIT];
        let mut count = 0;
        for (slot, _) in
            self.live().filter(|&(slot, _)| sequences[slot].tokens.len() <= tokens.len())
        {
            longest[count] = (sequences[slot].tokens.len(), slot);
            count += 1;
        }
        longest[..count].sort_unstable_by(|a, b| b.cmp(a));
        let mut prefixes = 0;
        for &(_, slot) in &longest[..count] {
            let head = sequences[slot].tokens;
            let ends = self.record(slot).end == end(&tokens[..head.len()]);
            if has(prefixes, slot) || !ends || !tokens.starts_with(head) {
                continue;
            }
            prefixes |= 1 << slot;
            for (above, _) in self.live().filter(|(_, record)| has(record.below, slot)) {
                prefixes |= 1 << above;
            }
        }
        prefixes
    }

    fn incoming<'a>(
        &self,
        sequences: &'a [Sequence<'a>],
        request: &'a Request<'a>,
    ) -> Incoming<'a> {
        let related = self
            .live()
            .filter(|&(slot, _)| sequences[slot].same_identity(&request.sequence))
            .fold(0, |set, (slot, _)| set | 1 << slot);
        let prefixes = self.prefixes(sequences, request.sequence.tokens);
        let tokens = request.sequence.tokens.len() as u64;
        Incoming { sequences, request, tokens, prefixes, related }
    }

    /// The record at exactly the request's boundary, and whether its
    /// replacement stays a branch point.
    pub fn exact(&self, sequences: &[Sequence], sequence: &Sequence) -> Option<(usize, bool)> {
        let end = end(sequence.tokens);
        let same = |slot: usize| {
            sequences[slot].same_identity(sequence) && sequences[slot].tokens == sequence.tokens
        };
        let (slot, e) = self.live().find(|&(slot, e)| e.end == end && same(slot))?;
        Some((slot, e.purpose == Purpose::BranchPoint || self.branch(slot)))
    }

    /// Whether the victim is an edited tail of the source's conversation.
    pub fn edited(&self, sequences: &[Sequence], request: &Request, victim: usize) -> bool {
        self.find(request.source).is_some_and(|source| {
            let tail = sequences[victim].tokens;
            !request.sequence.tokens.starts_with(tail) && tail.starts_with(sequences[source].tokens)
        })
    }

    /// The record that leaves for `request`, if one may.
    pub fn victim(
        &self,
        sequences: &[Sequence],
        request: &Request,
        record_pressure: bool,
        ask: Ask,
    ) -> Option<usize> {
        let incoming = self.incoming(sequences, request);
        Selection {
            policy: self,
            r: &incoming,
            record_pressure,
            source: self.find(request.source),
            resumed_tail: request.reused
                && request.reused_tokens != 0
                && incoming
                    .tokens
                    .checked_sub(request.reused_tokens)
                    .is_some_and(|new| new <= RETRY_FRAMING),
            ask,
            priorities: [const { Cell::new(None) }; RECORD_LIMIT],
            returning: [const { Cell::new(None) }; RECORD_LIMIT],
        }
        .victim()
    }

    /// Payload bytes a record adds, by the longest run of chunks it shares
    /// with any other record. This estimate ages admissions.
    fn unique_run_bytes(&self, slot: usize) -> usize {
        let e = self.record(slot);
        let mut bytes = e.own_bytes;
        for (k, c) in e.components.iter().enumerate() {
            let mut shared = 0..0;
            for (_, peer) in self.live().filter(|&(j, _)| j != slot) {
                let Some(peer) = peer.components.get(k).filter(|peer| peer.id == c.id) else {
                    continue;
                };
                // From the first row both retain, row 0 unless windowed.
                let start = c.first.max(peer.first);
                let own = c.chunks.get(start - c.first..).unwrap_or_default();
                let other = peer.chunks.get(start - peer.first..).unwrap_or_default();
                let run = own.iter().zip(other).take_while(|(a, b)| a.id == b.id).count();
                if run > shared.len() {
                    shared = start - c.first..start - c.first + run;
                }
            }
            let unshared = c.chunks.iter().enumerate().filter(|(n, _)| !shared.contains(n));
            bytes += unshared.map(|(_, chunk)| chunk.bytes).sum::<usize>();
        }
        bytes
    }

    /// Payload bytes only this record retains.
    fn unique_bytes(&self, slot: usize) -> usize {
        let e = self.record(slot);
        let mut bytes = e.own_bytes;
        let mut peers: Vec<&Component> = Vec::with_capacity(self.size);
        for (k, c) in e.components.iter().enumerate().filter(|(_, c)| !c.chunks.is_empty()) {
            peers.clear();
            peers.extend(self.live().filter(|&(j, _)| j != slot).filter_map(|(_, peer)| {
                // One adapter lists components in the same order everywhere.
                let same = |peer: &&Component| peer.id == c.id;
                let aligned = peer.components.get(k).filter(same);
                aligned.or_else(|| peer.components.iter().find(same))
            }));
            // Try the deepest peers first; a peer ending at or before a row
            // cannot own it. Shared rows come in runs, so the peer that held
            // the previous chunk is tried before the rest.
            peers.sort_by_key(|peer| std::cmp::Reverse(peer.end()));
            let mut previous: Option<&Component> = None;
            for (row, chunk) in (c.first..).zip(&c.chunks) {
                let holds = |peer: &&Component| peer.at(row) == Some(chunk.id);
                if previous.as_ref().is_some_and(holds) {
                    continue;
                }
                let deep = peers.iter().take_while(|peer| peer.end() > row);
                match deep.copied().find(holds) {
                    Some(peer) => previous = Some(peer),
                    None => bytes += chunk.bytes,
                }
            }
        }
        bytes
    }

    /// Records `added` below the records it extends and the others below it.
    fn relate(&mut self, added: usize, sequences: &[Sequence]) {
        let own = sequences[added];
        let prefixes = self.prefixes(sequences, own.tokens);
        let (mut below, mut next) = (0u128, [0; RECORD_LIMIT]);
        let mut parent: Option<usize> = None;
        for slot in bits(prefixes) {
            let other = &sequences[slot];
            let Some(peer) = &mut self.records[slot] else { continue };
            if !own.same_identity(other) || other.tokens.len() == own.tokens.len() {
                continue;
            }
            peer.below |= 1 << added;
            peer.next[added] = own.tokens[other.tokens.len()];
            let depth = peer.boundary;
            if parent.is_none_or(|at| depth > self.record(at).boundary) {
                parent = Some(slot);
            }
        }
        // What extends this record extends its deepest prefix as well.
        let candidates = parent.map_or(u128::MAX, |parent| self.record(parent).below);
        for (slot, peer) in self.live().filter(|&(slot, _)| has(candidates, slot)) {
            let other = &sequences[slot];
            if other.tokens.len() > own.tokens.len()
                && own.same_identity(other)
                && (has(below, slot) || other.tokens.starts_with(own.tokens))
            {
                below |= 1 << slot | peer.below;
                next[slot] = other.tokens[own.tokens.len()];
            }
        }
        // The deepest retained prefix forks when another record extends it
        // apart from this one; no deeper record can be prefix to both.
        let forked = parent.is_some_and(|parent| {
            let peers = self.record(parent).below & !below & !(1 << added);
            bits(peers).any(|peer| !has(self.record(peer).below, added))
        });
        if let Some(parent) = parent.and_then(|slot| self.records[slot].as_mut()) {
            parent.forked |= forked;
        }
        if let Some(record) = &mut self.records[added] {
            (record.below, *record.next) = (below, next);
        }
    }

    /// Where the next admitted record goes, if any slot is free.
    pub fn free_slot(&self) -> Option<usize> {
        self.records.iter().position(Option::is_none)
    }

    /// Retains a checkpoint in the free slot, whose sequence is already in
    /// `sequences`. Returns its rank.
    pub fn admit(&mut self, new: Admission, sequences: &[Sequence]) -> Option<(usize, u32)> {
        let slot = self.free_slot()?;
        let boundary = sequences[slot].tokens.len() as u64;
        self.clock += 1;
        self.records[slot] = Some(Record {
            id: new.id,
            boundary,
            generated: new.generated,
            persistable: new.persistable,
            purpose: new.purpose,
            last_used: self.clock,
            // A checkpoint at the frontier this turn restored was used by that
            // restore, also when it came from disk, which no RAM touch records.
            reuse: Reuse {
                reused_at: None,
                frontier_used: new.inherited.frontier_used
                    || (new.reused && new.reused_tokens == boundary),
                turn_reused: new.inherited.turn_reused || new.reused,
            },
            stable: new.stable,
            turn: if new.turn != 0 { new.turn } else { self.clock },
            used_bytes: 0,
            forked: false,
            small: new.row_bytes * 8 < new.state_bytes,
            below: 0,
            end: end(sequences[slot].tokens),
            next: Box::new([0; RECORD_LIMIT]),
            own_bytes: new.own_bytes,
            components: new.components,
        });
        self.size += 1;
        self.payload_bytes += self.unique_bytes(slot);
        self.admitted_bytes += self.unique_run_bytes(slot) as u64;
        self.relate(slot, sequences);
        let now = self.admitted_bytes;
        let record = self.records[slot].as_mut()?;
        record.used_bytes = now;
        record.reuse.reused_at = if new.reused { Some(now) } else { new.inherited.reused_at };
        Some((slot, self.priority(slot, None)))
    }

    pub fn erase(&mut self, slot: usize) {
        if self.get(slot).is_none() {
            return;
        }
        self.payload_bytes -= self.unique_bytes(slot);
        self.records[slot] = None;
        self.size -= 1;
        for record in self.records.iter_mut().flatten() {
            record.below &= !(1 << slot);
        }
    }

    /// Records a restore.
    pub fn touch(&mut self, slot: usize) {
        self.clock += 1;
        let (clock, now) = (self.clock, self.admitted_bytes);
        if let Some(e) = self.records.get_mut(slot).and_then(Option::as_mut) {
            e.last_used = clock;
            e.reuse.frontier_used = true;
            e.reuse.reused_at = Some(now);
            e.used_bytes = now;
        }
    }

    pub fn is_unused_frontier(&self, slot: usize) -> bool {
        self.get(slot).is_some_and(|e| self.unused_frontier(slot, e))
    }
    fn unused_frontier(&self, slot: usize, e: &Record) -> bool {
        e.generated && !e.reuse.frontier_used && !e.forked && !self.branch(slot)
    }
}

impl Incoming<'_> {
    fn prefix(&self, slot: usize) -> bool {
        has(self.prefixes, slot)
    }
    /// The request continues this record's exact conversation past it.
    fn extends(&self, slot: usize, e: &Record) -> bool {
        self.prefix(slot) && has(self.related, slot) && e.boundary < self.tokens
    }
}

/// One choice of a victim. Records and the request do not change during it,
/// so each rank and answer is found once.
struct Selection<'a> {
    policy: &'a Retention,
    r: &'a Incoming<'a>,
    record_pressure: bool,
    source: Option<usize>,
    /// Only the retry framing separates the prompt from what it resumed.
    resumed_tail: bool,
    ask: Ask<'a>,
    priorities: [Cell<Option<u32>>; RECORD_LIMIT],
    returning: [Cell<Option<bool>>; RECORD_LIMIT],
}

fn once<T: Copy>(cell: &Cell<Option<T>>, find: impl FnOnce() -> T) -> T {
    let value = cell.get().unwrap_or_else(find);
    cell.set(Some(value));
    value
}

impl Selection<'_> {
    fn priority(&self, slot: usize) -> u32 {
        once(&self.priorities[slot], || self.policy.priority(slot, Some(self.r)))
    }
    fn returns_memory(&self, slot: usize) -> bool {
        once(&self.returning[slot], || (self.ask)(Question::ReturnsMemory, slot))
    }
    fn removable(&self, slot: usize, e: &Record) -> bool {
        !(self.ask)(Question::Persisting, slot) && !self.r.request.protected.contains(&e.id)
    }

    fn eligible(&self, slot: usize) -> bool {
        // Byte admission for an edit boundary must not starve behind last
        // copies of older families. A short resumed tail may also replace
        // other conversations' covered history to retain its complete retry
        // state; faster captures can otherwise fill the pool with older
        // ancestors before this final boundary is reached.
        // Retry admission still protects last copies, forks and current edit
        // boundaries. A larger resumed turn can reclaim its own covered prefix
        // history, without taking another conversation's history for
        // compaction. Cold retries and record pressure keep their limits.
        let request = self.r.request;
        let byte_retry = !self.record_pressure && request.purpose == Purpose::Retry;
        let maximum = match request.purpose {
            Purpose::History if !self.record_pressure => 3,
            Purpose::Retry if byte_retry && self.resumed_tail => 2,
            purpose => purpose.max_rank(),
        };
        let Some(e) = self.policy.get(slot).filter(|e| self.removable(slot, e)) else {
            return false;
        };
        let level = self.priority(slot);
        if request.optional_frontier && !self.policy.unused_frontier(slot, e) {
            return false;
        }
        let own_history = has(self.r.related, slot) && e.boundary <= request.reused_tokens;
        // A short resumed tail's copy saves at most the retry framing, which
        // the stable boundary it resumed from already restores. Its own
        // conversation's history below that boundary is what an edit of the
        // last turn resumes from, so the copy never displaces it; only
        // last-resort rank-0 copies.
        if self.resumed_tail
            && request.purpose == Purpose::Retry
            && level > 0
            && own_history
            && self.r.prefix(slot)
        {
            return false;
        }
        if level <= maximum {
            return self.returns_memory(slot);
        }
        byte_retry
            && request.reused
            && request.reused_tokens != 0
            && request.reused_tokens <= self.r.tokens
            && level <= 2
            && own_history
            && match self.reused_source() {
                Some(source) => slot == source || has(e.below, source),
                None => self.r.prefix(slot),
            }
            && self.returns_memory(slot)
    }

    /// The restored record, when a longer resumed turn may take its history.
    fn reused_source(&self) -> Option<usize> {
        let request = self.r.request;
        self.source.filter(|&source| {
            !self.record_pressure
                && request.purpose == Purpose::Retry
                && request.reused
                && !self.resumed_tail
                && self.policy.record(source).boundary <= request.reused_tokens
                && self.r.prefix(source)
        })
    }

    fn replaces_source(&self, source: usize) -> bool {
        let e = self.policy.record(source);
        !self.record_pressure
            && self.r.request.purpose == Purpose::Retry
            && self.r.extends(source, e)
            && self.r.tokens - e.boundary <= RETRY_FRAMING
            && !self.policy.branch(source)
            && self.removable(source, e)
    }

    /// Record capacity is not byte capacity: a model with small checkpoints
    /// can fill every record long before byte pressure applies its turnover
    /// rule. An optional copy may then displace a conversation that it and its
    /// retained descendants have not used within one turnover of the record
    /// table, after every rank-eligible record. Otherwise the table freezes
    /// and refuses every later retry copy and grid point.
    fn stale(&self, slot: usize, e: &Record) -> bool {
        self.record_pressure
            && !self.r.request.purpose.continues()
            && self.removable(slot, e)
            && self.policy.clock - self.policy.recency(e) >= self.policy.records.len() as u64
    }

    /// Full-record publication first replaces an incompatible edited tail of
    /// the leased source's family.
    fn edited_tail(&self, source: usize) -> Option<usize> {
        if !self.record_pressure || !self.r.prefix(source) {
            return None;
        }
        let start = self.r.sequences[source].tokens;
        let below = |slot: usize| {
            let tokens = self.r.sequences[slot].tokens;
            tokens.len() > start.len() && tokens.starts_with(start)
        };
        bits(self.r.related & !self.r.prefixes)
            .filter(|&slot| below(slot) && self.eligible(slot))
            .min_by_key(|&slot| self.policy.record(slot).last_used)
    }

    /// A disk-only capture supersedes the RAM records its tokens extend that
    /// already have a disk copy: the next turn restores the deeper disk
    /// checkpoint, and any other prompt that reaches one of them still
    /// restores it from disk. Take the shallowest of those, which saves the
    /// least prefill, before another conversation's last copy, but after
    /// disposable rank-0 copies. A record with no disk copy keeps the plain
    /// order: it may be a shared system/tools root that the next conversation
    /// needs, or another conversation's leaf that this one extends, and
    /// evicting it would demote it, pinning its backing until the write ends.
    /// Forks and branch points serve other continuations and are not taken;
    /// the caller protects the source and this turn's edit boundaries.
    fn superseded(&self) -> Option<usize> {
        let candidates = self.policy.live().filter(|&(slot, e)| {
            Some(slot) != self.source
                && self.r.extends(slot, e)
                && !e.forked
                && e.purpose != Purpose::BranchPoint
                && self.eligible(slot)
                && !self.policy.branch(slot)
                && (self.ask)(Question::DurableCopy, slot)
        });
        candidates.min_by_key(|(_, e)| (e.boundary, e.last_used)).map(|(slot, _)| slot)
    }

    fn record_order(&self, slot: usize, e: &Record) -> [u64; 3] {
        let level = self.priority(slot);
        [level.into(), u64::from(level != 0 || !e.generated), e.last_used]
    }

    fn victim(&self) -> Option<usize> {
        if let Some(tail) = self.source.and_then(|source| self.edited_tail(source)) {
            return Some(tail);
        }
        let mut target: Option<(usize, [u64; 6])> = None;
        // Byte pressure may select a last copy while covered records remain.
        // The redundant source still advances only when every candidate is a
        // last copy.
        let mut lowest = 3;
        for (slot, e) in self.policy.live().filter(|&(slot, _)| Some(slot) != self.source) {
            if !self.eligible(slot) && !self.stale(slot, e) {
                continue;
            }
            let priority = self.priority(slot);
            let order = if self.record_pressure {
                let [level, used, last] = self.record_order(slot, e);
                [level, used, last, 0, 0, 0]
            } else {
                self.policy.pressure_order(slot, self.r, priority, self.ask)
            };
            lowest = lowest.min(priority);
            if target.is_none_or(|(_, best)| order < best) {
                target = Some((slot, order));
            }
        }
        let target = target.map(|(slot, _)| slot);
        let request = self.r.request;
        if request.supersedes_prefixes
            && !self.record_pressure
            && target.is_none_or(|slot| self.priority(slot) != 0)
            && let Some(slot) = self.superseded()
        {
            return Some(slot);
        }
        let Some(source) = self.source else { return target };
        if target.is_none() && self.replaces_source(source) {
            return Some(source);
        }
        // preserve_source protects byte admission while capture is incomplete.
        // At full-record publication, advance a redundant source before
        // another family's last copy regardless of that flag.
        let continues = request.purpose.continues();
        let last_copy = match target {
            Some(slot) if self.record_pressure => self.priority(slot) == 3,
            Some(_) => lowest == 3,
            None => true,
        };
        if (self.record_pressure || !request.preserve_source)
            && continues
            && last_copy
            && self.r.extends(source, self.policy.record(source))
            && self.eligible(source)
            && self.priority(source) < 3
        {
            return Some(source);
        }
        let sole = self.policy.records.len() == 1 && continues;
        let permitted = if self.record_pressure { sole } else { !request.preserve_source };
        if target.is_none() && permitted && self.eligible(source) {
            return Some(source);
        }
        target
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Limits;

    const PAIR: Sequence = Sequence { tokens: &[], compatibility: b"m", input: b"" };

    struct Table {
        policy: Retention,
        tokens: Vec<&'static [Token]>,
    }
    impl Table {
        fn new(limit: usize) -> Self {
            let limits = Limits { total_bytes: 1000, ram_bytes: 1000, ..Limits::default() };
            let ledger = Arc::new(Ledger::new(limits, false));
            Self { policy: Retention::new(ledger, limit).unwrap(), tokens: vec![&[]; limit] }
        }
        fn sequences(&self) -> Vec<Sequence<'static>> {
            self.tokens.iter().map(|&tokens| Sequence { tokens, ..PAIR }).collect()
        }
        fn admit(&mut self, id: u64, purpose: Purpose, tokens: &'static [Token]) -> u32 {
            self.tokens[self.policy.free_slot().unwrap()] = tokens;
            let chunks = tokens.iter().map(|&t| Chunk { id: t as usize, bytes: 10 }).collect();
            let new = Admission {
                id,
                generated: false,
                persistable: true,
                purpose,
                stable: 0,
                turn: 0,
                reused: false,
                reused_tokens: 0,
                inherited: Reuse::default(),
                row_bytes: 1,
                state_bytes: 1,
                own_bytes: 5,
                components: vec![Component { id: 1, first: 0, chunks }],
            };
            self.policy.admit(new, &self.sequences()).unwrap().1
        }
        fn victim(&self, purpose: Purpose, tokens: &[Token], records: bool) -> Option<u64> {
            let request = Request {
                sequence: Sequence { tokens, ..PAIR },
                purpose,
                source: 0,
                protected: &[],
                preserve_source: true,
                reused: false,
                reused_tokens: 0,
                optional_frontier: false,
                supersedes_prefixes: false,
            };
            let ask = |question, _| question == Question::ReturnsMemory;
            let slot = self.policy.victim(&self.sequences(), &request, records, &ask)?;
            Some(self.policy.get(slot).unwrap().id)
        }
    }

    #[test]
    fn forks_and_last_copies_outlive_covered_records() {
        let mut table = Table::new(4);
        assert_eq!(table.admit(1, Purpose::Continuation, &[1, 2]), 3);
        assert_eq!(table.admit(2, Purpose::Continuation, &[1, 2, 3]), 3);
        assert_eq!(table.policy.rank(0, &table.sequences(), None), 2);
        // Shared chunks count once: 5 + 20, then 5 + 10.
        assert_eq!(table.policy.payload_bytes(), 40);
        assert_eq!(table.victim(Purpose::Continuation, &[9], true), Some(1));
        assert_eq!(table.admit(3, Purpose::Continuation, &[1, 2, 4]), 3);
        assert_eq!(table.policy.rank(0, &table.sequences(), None), 3);
        // The fork stays while two branches extend it.
        table.policy.touch(1);
        assert_eq!(table.victim(Purpose::Continuation, &[9], true), Some(1));
        table.policy.touch(0);
        assert_eq!(table.victim(Purpose::Continuation, &[9], true), Some(3));
        table.policy.erase(2);
        assert_eq!(table.policy.payload_bytes(), 40);
        assert_eq!(table.policy.free_slot(), Some(2));
    }

    #[test]
    fn an_optional_copy_takes_no_last_copy_until_it_is_stale() {
        let mut table = Table::new(2);
        table.admit(1, Purpose::Continuation, &[1]);
        table.admit(2, Purpose::Continuation, &[2]);
        assert_eq!(table.victim(Purpose::Retry, &[9], true), None);
        table.policy.touch(1);
        assert_eq!(table.victim(Purpose::Retry, &[9], true), Some(1));
        assert_eq!(table.victim(Purpose::Retry, &[9], false), None);
    }
}
