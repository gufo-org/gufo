//! The disk checkpoints a server tracks: their tokens, which files they share
//! and which one leaves first when the disk or its metadata allowance is full.
//! `DiskCatalog` in `src/runtime/cache/disk_catalog.hpp` owns the store's
//! descriptions and carries out what is decided here.

use crate::ledger::{Ledger, Refusal};
use crate::trie::{NodeId, Records, Token, Trie};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Refusal>;
pub type Digest = [u8; 32];

// Ledger charges. They decide how many checkpoints an allowance holds, so they
// are constants of the cache rather than the sizes of today's structures.
const NODE_BYTES: usize = 144;
const TREE_BYTES: usize = 120;
const PENDING_BYTES: usize = 144;
const RECORD_BYTES: usize = 328;
const BUCKET_BYTES: usize = 136;
const REFERENCE_BYTES: usize = 8;

const fn bucket_bytes(capacity: usize) -> usize {
    BUCKET_BYTES + capacity * REFERENCE_BYTES
}
/// The capacity a full bucket of `capacity` slots grows to.
const fn grown(capacity: usize) -> usize {
    if capacity == 0 { 1 } else { capacity * 2 }
}

/// A payload file a checkpoint needs. Private state and chunks are separate
/// namespaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct File {
    pub private: bool,
    pub id: [u8; 16],
}

#[derive(Debug, Clone, Copy)]
pub struct Payload {
    pub file: File,
    pub bytes: u64,
}

/// File ids are random, so mixing their halves spreads them well.
#[derive(Default)]
pub struct FileHasher(u64);
impl Hasher for FileHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(29) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_u8(&mut self, byte: u8) {
        self.write_u64(byte.into());
    }
    fn write_usize(&mut self, _length: usize) {}
}

/// The records whose tokens end at a trie node, and the depth-first interval
/// `Catalog::rank` numbers it with.
#[derive(Default)]
struct Ends {
    ids: Vec<u64>,
    /// Recovered tokens whose record does not exist yet.
    pending: usize,
    enter: u64,
    exit: u64,
}
impl Records for Ends {
    fn is_empty(&self) -> bool {
        self.ids.is_empty() && self.pending == 0
    }
}

/// A recovered entry's tokens before its record exists. The checkpoint, token
/// count and digest let the catalog refuse tokens recovered from another store
/// whose epoch happens to match.
struct Pending {
    node: NodeId,
    digest: Digest,
    checkpoint: u64,
    tokens: usize,
}

/// The records that reference one file.
struct Bucket {
    file: File,
    /// Sorted, and charged by capacity. Flat: it is probed and changed once
    /// per reference in recovery, publication and every retirement.
    ids: Vec<u64>,
    /// The file's size, from its first reference. The store gives every
    /// reference of one file the same size.
    bytes: u64,
}

pub struct Record {
    pub used: u64,
    /// Admission tick; startup discovery uses the persisted last use.
    pub published: u64,
    /// Wall-clock seconds of the last store or restore.
    pub used_at: i64,
    pub reused_at: Option<u64>,
    /// `reused_at` came from the restore this publication continued, not from
    /// reading this checkpoint.
    lent: bool,
    pub invalid: bool,
    pub tokens: usize,
    /// Valid peers on this record's branch: its prefixes, its descendants and
    /// checkpoints of the same tokens.
    pub branch: usize,
    pub order: Order,
    /// Bytes of the files only this record references.
    pub unique_bytes: u64,
    epoch: u64,
    node: NodeId,
    digest: Digest,
    lineage: u64,
    purpose: Purpose,
    input: Box<[u8]>,
    buckets: Vec<u32>,
    /// Its share of the metadata, beyond buckets and trie nodes.
    footprint: usize,
    /// The catalog's version at the last flush of its use history.
    flushed: Option<u64>,
}

/// The lowest leaves first; all ones once tried.
pub type Order = [u64; 5];
const TRIED: Order = [u64::MAX; 5];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Prompt,
    Learned,
    Generated,
}

/// A publication to track.
pub struct New<'a> {
    pub id: u64,
    pub epoch: u64,
    pub digest: Digest,
    pub lineage: u64,
    pub purpose: Purpose,
    pub input: &'a [u8],
    /// The tokens, or `None` to take recovery's pending ones.
    pub tokens: Option<&'a [Token]>,
    pub payloads: &'a [Payload],
    /// RAM the store holds for it.
    pub store_bytes: usize,
    pub used: u64,
    pub used_at: i64,
    pub reused_at: Option<u64>,
    /// Found at startup rather than published now.
    pub recovered: bool,
}

/// A publication that a retirement makes room for.
pub struct Incoming<'a> {
    pub digest: &'a Digest,
    pub tokens: &'a [Token],
}

pub struct Catalog {
    ledger: Arc<Ledger>,
    trie: Trie<Ends>,
    /// One trie per compatibility digest.
    trees: BTreeMap<Digest, NodeId>,
    /// By store epoch, which no other entry of the store shares.
    pending: BTreeMap<u64, Pending>,
    records: BTreeMap<u64, Record>,
    files: HashMap<File, u32, BuildHasherDefault<FileHasher>>,
    buckets: Vec<Bucket>,
    free_buckets: Vec<u32>,
    /// The last ranking's untried records, best first.
    ranked: BinaryHeap<Reverse<(Order, u64)>>,
    clock: u64,
    admitted_bytes: u64,
    turnover_bytes: u64,
    /// Records and buckets; the trie counts its own.
    metadata_bytes: usize,
    /// Changes whenever every record's use history needs writing again.
    version: u64,
}

/// What the other records say about one record's place in the order.
struct Standing<'a> {
    id: u64,
    record: &'a Record,
    enter: u64,
    exit: u64,
    branch: usize,
    /// Including descendants and, for an unshared branch, prefixes.
    recency: u64,
    newer: usize,
    /// The numbering interval of the child its first descendant is in. A
    /// descendant outside it continues with another token.
    child: Option<(u64, u64)>,
    reused: bool,
    rooted: bool,
    fork: bool,
}

impl Standing<'_> {
    /// `self`'s tokens are a strict prefix of `other`'s, and they share their
    /// input or their lineage.
    fn below(&self, other: &Standing) -> bool {
        self.record.node != other.record.node
            && (self.record.lineage == other.record.lineage
                || self.record.input == other.record.input)
    }

    fn order(&self) -> Order {
        let generated = self.record.purpose == Purpose::Generated;
        let superseded = generated && !self.fork && self.newer >= 3;
        let covered = self.child.is_some();
        let shared = self.fork || (covered && !self.rooted);
        // Superseded intermediates leave before any conversation's last
        // frontier. Within each conversation keep its leaves, then
        // learned/shared forks. Prefer a retirement that actually releases
        // more unique payload when recency and role tie; shared chunks are
        // never credited twice.
        [
            if superseded { 0 } else { 1 + u64::from(self.reused) },
            if superseded { 0 } else { self.recency },
            if shared { 2 } else { u64::from(!covered) },
            u64::MAX - self.record.unique_bytes,
            self.id,
        ]
    }
}

/// Visits every pair of records of which one's tokens extend, or equal, the
/// other's: the prefix first. `standings` is in numbering order, so a node's
/// subtree follows it directly and the open prefixes form a stack. The cost
/// is the pairs on common paths, not all pairs.
fn for_each_nested(
    standings: &mut [Standing],
    mut visit: impl FnMut(&mut Standing, &mut Standing),
) {
    let mut open: Vec<usize> = Vec::new();
    for i in 0..standings.len() {
        let (before, rest) = standings.split_at_mut(i);
        let record = &mut rest[0];
        while open.last().is_some_and(|&last| before[last].exit < record.enter) {
            open.pop();
        }
        for &prefix in &open {
            visit(&mut before[prefix], record);
        }
        open.push(i);
    }
}

impl Catalog {
    pub fn new(ledger: Arc<Ledger>) -> Self {
        Self {
            trie: Trie::new(Arc::clone(&ledger), NODE_BYTES),
            ledger,
            trees: BTreeMap::new(),
            pending: BTreeMap::new(),
            records: BTreeMap::new(),
            files: HashMap::default(),
            buckets: Vec::new(),
            free_buckets: Vec::new(),
            ranked: BinaryHeap::new(),
            clock: 0,
            admitted_bytes: 0,
            turnover_bytes: 0,
            metadata_bytes: 0,
            version: 0,
        }
    }

    pub fn set_turnover(&mut self, bytes: u64) {
        self.turnover_bytes = bytes;
    }
    pub fn admitted_bytes(&self) -> u64 {
        self.admitted_bytes
    }
    /// Follows the byte clock a recovered use history was written at.
    pub fn restore_admitted_bytes(&mut self, bytes: u64) {
        self.admitted_bytes = self.admitted_bytes.max(bytes);
    }
    pub fn metadata_bytes(&self) -> usize {
        self.metadata_bytes + self.trie.charged() + self.trees.len() * TREE_BYTES
    }
    /// The bytes of the tokens held.
    pub fn token_bytes(&self) -> usize {
        self.trie.tokens() * size_of::<Token>()
    }
    pub fn len(&self) -> usize {
        self.records.len()
    }
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    pub fn get(&self, id: u64) -> Option<&Record> {
        self.records.get(&id)
    }

    /// The node where `tokens` end, for one more record or pending entry.
    fn place(&mut self, digest: &Digest, tokens: &[Token]) -> Result<NodeId> {
        let root = match self.trees.get(digest) {
            Some(&root) => root,
            None => {
                self.ledger.charge_metadata(TREE_BYTES)?;
                let root = self.trie.add_root();
                let root = root.inspect_err(|_| self.ledger.release_metadata(TREE_BYTES))?;
                self.trees.insert(*digest, root);
                root
            }
        };
        self.trie.place(root, tokens).inspect_err(|_| self.drop_if_bare(digest))
    }
    /// Removes what no record needs any more from `node` up.
    fn vacate(&mut self, digest: &Digest, node: NodeId) {
        self.trie.prune(node);
        self.drop_if_bare(digest);
    }
    fn drop_if_bare(&mut self, digest: &Digest) {
        let Some(&root) = self.trees.get(digest) else { return };
        if self.trie.is_bare(root) {
            self.trie.remove_root(root);
            self.trees.remove(digest);
            self.ledger.release_metadata(TREE_BYTES);
        }
    }

    /// Holds a recovered entry's tokens until its record is added.
    pub fn add_pending(
        &mut self,
        epoch: u64,
        digest: &Digest,
        checkpoint: u64,
        tokens: &[Token],
    ) -> Result<()> {
        if self.pending.contains_key(&epoch) {
            return Ok(());
        }
        self.ledger.charge_metadata(PENDING_BYTES)?;
        let node = self.place(digest, tokens);
        let node = node.inspect_err(|_| self.ledger.release_metadata(PENDING_BYTES))?;
        self.trie.records_mut(node).pending += 1;
        let tokens = tokens.len();
        self.pending.insert(epoch, Pending { node, digest: *digest, checkpoint, tokens });
        Ok(())
    }
    /// Whether recovery left tokens for this entry, and whether they are its.
    pub fn pending(&self, epoch: u64, digest: &Digest, id: u64, tokens: usize) -> Option<bool> {
        let entry = self.pending.get(&epoch)?;
        Some((&entry.digest, entry.checkpoint, entry.tokens) == (digest, id, tokens))
    }
    /// Drops recovered tokens no record took: entries recovery rejected.
    pub fn release_pending(&mut self) {
        while let Some((_, entry)) = self.pending.pop_first() {
            self.trie.records_mut(entry.node).pending -= 1;
            self.vacate(&entry.digest, entry.node);
            self.ledger.release_metadata(PENDING_BYTES);
        }
    }

    fn fresh(&self, record: &Record) -> bool {
        record
            .reused_at
            .is_some_and(|at| self.admitted_bytes.wrapping_sub(at) < self.turnover_bytes)
    }

    /// The next use tick, or `None` once the clock is exhausted.
    pub fn tick(&mut self) -> Option<u64> {
        self.clock = self.clock.checked_add(1)?;
        Some(self.clock)
    }

    /// What `add` would add to `metadata_bytes`. Retirements in between can
    /// prune nodes counted as shared, so it can add up to its own token bytes
    /// more.
    pub fn preview(&self, new: &New) -> usize {
        let tokens = new.tokens.unwrap_or_default();
        let mut bytes = new.store_bytes + RECORD_BYTES;
        for payload in new.payloads {
            bytes += match self.files.get(&payload.file) {
                None => bucket_bytes(1),
                Some(&bucket) => {
                    let ids = &self.buckets[bucket as usize].ids;
                    let full = ids.len() == ids.capacity();
                    let more = grown(ids.capacity()) - ids.capacity();
                    if full { more * REFERENCE_BYTES } else { 0 }
                }
            };
        }
        bytes
            + match self.trees.get(&new.digest) {
                Some(&root) => self.trie.preview(root, tokens),
                None => TREE_BYTES + self.trie.preview_root(tokens),
            }
    }

    /// Tracks a publication whose id is unknown. A refusal changes only the
    /// clocks.
    pub fn add(&mut self, new: &New) -> Result<()> {
        self.clock = self.clock.max(new.used);
        self.ledger.charge_metadata(RECORD_BYTES)?;
        let node = match new.tokens {
            Some(tokens) => self.place(&new.digest, tokens),
            None => match self.pending.remove(&new.epoch) {
                Some(entry) => {
                    self.trie.records_mut(entry.node).pending -= 1;
                    self.ledger.release_metadata(PENDING_BYTES);
                    Ok(entry.node)
                }
                None => Err(Refusal::NoMemory),
            },
        };
        let node = node.inspect_err(|_| self.ledger.release_metadata(RECORD_BYTES))?;
        let mut tokens = new.tokens.map_or(0, <[Token]>::len);
        if new.tokens.is_none() {
            tokens = self.trie.depth(node);
        }
        self.trie.records_mut(node).ids.push(new.id);
        let record = Record {
            used: new.used,
            published: new.used,
            used_at: new.used_at,
            reused_at: new.reused_at,
            lent: false,
            invalid: false,
            tokens,
            branch: 0,
            order: Order::default(),
            unique_bytes: 0,
            epoch: new.epoch,
            node,
            digest: new.digest,
            lineage: new.lineage,
            purpose: new.purpose,
            input: new.input.into(),
            buckets: Vec::new(),
            footprint: new.store_bytes + RECORD_BYTES,
            flushed: Some(self.version),
        };
        self.metadata_bytes += record.footprint;
        self.records.insert(new.id, record);
        if let Err(refusal) = self.add_references(new.id, new.payloads) {
            self.erase(new.id);
            return Err(refusal);
        }
        if !new.recovered {
            let bytes = self.records.get(&new.id).map_or(0, |record| record.unique_bytes);
            self.admitted_bytes = self.admitted_bytes.saturating_add(bytes);
            self.lend_reuse(new.id);
            // Every surviving record must carry the newest byte clock at
            // flush; otherwise retiring the newest admission could revive old
            // reuse on a clean restart.
            self.version += 1;
        }
        Ok(())
    }

    /// References the record's files. A file's bytes are unique to a record
    /// while it is the only one that references it.
    fn add_references(&mut self, id: u64, payloads: &[Payload]) -> Result<()> {
        let mut references = Vec::new();
        references.try_reserve_exact(payloads.len())?;
        let result = payloads.iter().try_for_each(|payload| {
            if let Some(bucket) = self.add_reference(id, payload)? {
                references.push(bucket);
            }
            Ok(())
        });
        if let Some(record) = self.records.get_mut(&id) {
            record.buckets = references;
        }
        result
    }
    fn add_reference(&mut self, id: u64, payload: &Payload) -> Result<Option<u32>> {
        let Some(&at) = self.files.get(&payload.file) else {
            let mut ids = Vec::new();
            ids.try_reserve_exact(1)?;
            self.files.try_reserve(1)?;
            self.buckets.try_reserve(1)?;
            self.ledger.charge_metadata(bucket_bytes(1))?;
            ids.push(id);
            self.metadata_bytes += bucket_bytes(1);
            let bucket = Bucket { file: payload.file, ids, bytes: payload.bytes };
            let at = match self.free_buckets.pop() {
                Some(at) => {
                    self.buckets[at as usize] = bucket;
                    at
                }
                None => {
                    self.buckets.push(bucket);
                    (self.buckets.len() - 1) as u32
                }
            };
            self.files.insert(payload.file, at);
            self.credit(id, payload.bytes);
            return Ok(Some(at));
        };
        let bucket = &mut self.buckets[at as usize];
        let Err(position) = bucket.ids.binary_search(&id) else { return Ok(None) };
        let capacity = bucket.ids.capacity();
        if bucket.ids.len() == capacity {
            let more = grown(capacity) - capacity;
            self.ledger.grow_metadata(more * REFERENCE_BYTES)?;
            if bucket.ids.try_reserve_exact(more).is_err() {
                self.ledger.release_metadata(more * REFERENCE_BYTES);
                return Err(Refusal::NoMemory);
            }
            self.metadata_bytes += more * REFERENCE_BYTES;
        }
        bucket.ids.insert(position, id);
        if let [first, second] = bucket.ids[..] {
            let (other, bytes) = (if first == id { second } else { first }, bucket.bytes);
            if let Some(other) = self.records.get_mut(&other) {
                other.unique_bytes -= bytes;
            }
        }
        Ok(Some(at))
    }
    fn credit(&mut self, id: u64, bytes: u64) {
        if let Some(record) = self.records.get_mut(&id) {
            record.unique_bytes += bytes;
        }
    }

    fn remove_reference(&mut self, id: u64, at: u32) {
        let bucket = &mut self.buckets[at as usize];
        bucket.ids.retain(|&other| other != id);
        let capacity = bucket.ids.capacity();
        if let [sole] = bucket.ids[..] {
            let bytes = bucket.bytes;
            self.credit(sole, bytes);
        }
        let bucket = &mut self.buckets[at as usize];
        if bucket.ids.is_empty() {
            self.files.remove(&bucket.file);
            bucket.ids = Vec::new();
            self.free_buckets.push(at);
            self.metadata_bytes -= bucket_bytes(capacity);
            self.ledger.release_metadata(bucket_bytes(capacity));
        } else if bucket.ids.len() * 2 < capacity {
            // An array less than half full gives its free slots back.
            bucket.ids.shrink_to_fit();
            let freed = (capacity - bucket.ids.capacity()) * REFERENCE_BYTES;
            self.metadata_bytes -= freed;
            self.ledger.release_metadata(freed);
        }
    }

    /// Forgets a record; false when it is unknown.
    pub fn erase(&mut self, id: u64) -> bool {
        let Some(record) = self.records.remove(&id) else { return false };
        for bucket in record.buckets {
            self.remove_reference(id, bucket);
        }
        self.metadata_bytes -= record.footprint;
        self.trie.records_mut(record.node).ids.retain(|&other| other != id);
        self.vacate(&record.digest, record.node);
        self.ledger.release_metadata(RECORD_BYTES);
        true
    }

    /// The records that reference a file.
    pub fn references(&self, file: &File) -> &[u64] {
        self.files.get(file).map_or(&[], |&at| &self.buckets[at as usize].ids)
    }

    pub fn invalidate(&mut self, id: u64) {
        if let Some(record) = self.records.get_mut(&id) {
            record.invalid = true;
        }
    }

    /// Records a restore; false for an unknown or invalid checkpoint, `None`
    /// once the clock is exhausted.
    pub fn touch(&mut self, id: u64, used_at: i64) -> Option<bool> {
        let (used, now) = (self.clock.checked_add(1), self.admitted_bytes);
        let Some(record) = self.records.get_mut(&id).filter(|record| !record.invalid) else {
            return Some(false);
        };
        let used = used?;
        record.used = used;
        record.used_at = used_at;
        record.reused_at = Some(now);
        record.lent = false;
        record.flushed = None;
        self.clock = used;
        Some(true)
    }
    /// Whether the record's use history changed since it was last written.
    pub fn use_dirty(&self, id: u64) -> bool {
        self.get(id).is_some_and(|record| record.flushed != Some(self.version))
    }
    pub fn use_flushed(&mut self, id: u64) {
        if let Some(record) = self.records.get_mut(&id) {
            record.flushed = Some(self.version);
        }
    }

    pub fn is_prefix_of(&self, id: u64, epoch: u64, tokens: &[Token]) -> bool {
        self.get(id).is_some_and(|record| {
            record.epoch == epoch && self.trie.path_is_prefix(record.node, record.tokens, tokens)
        })
    }
    pub fn copy_tokens(&self, id: u64, out: &mut [Token]) -> bool {
        self.get(id).is_some_and(|record| self.trie.copy_path(record.node, out))
    }

    /// A publication extending a restored checkpoint continues the
    /// conversation that restore resumed (#1599): a disk restore starts a new
    /// execution, so its frontier is never read before the conversation's next
    /// turn, while the restore point is. Without this, the conversation's
    /// newest checkpoint ranks as an unreused conversation and leaves before
    /// the covered restore point, and the next turn falls back to it. The
    /// record takes the reuse of its nearest tracked prefix, which expires
    /// when that restore's does. A record published before the restore takes
    /// nothing: a touch does not reach descendants, so a client that resumed
    /// at a prefix keeps no leaf it did not match. A prefix another
    /// conversation continues lends nothing: its restore may have resumed any
    /// branch, and a shared system prompt would otherwise lend every one-shot
    /// request the reuse of resumed conversations. Generated frontiers leaving
    /// the record's path are turns the client dropped, not other
    /// conversations.
    fn lend_reuse(&mut self, id: u64) {
        let Some(record) = self.records.get(&id) else { return };
        let mut path = record.node;
        while let Some(node) = self.trie.parent(path) {
            // Whatever is below this node beside the path left it there.
            let mut beside: Vec<_> = self.trie.children(node).filter(|&c| c != path).collect();
            while let Some(at) = beside.pop() {
                let continues = |id: &u64| {
                    self.records
                        .get(id)
                        .is_some_and(|r| !r.invalid && r.purpose != Purpose::Generated)
                };
                if self.trie.records(at).ids.iter().any(continues) {
                    return;
                }
                beside.extend(self.trie.children(at));
            }
            let ends = self.trie.records(node);
            if !ends.is_empty() {
                let peers = ends.ids.iter().filter_map(|id| self.records.get(id));
                let lent = peers
                    .filter(|peer| !peer.invalid)
                    .filter(|p| p.input == record.input || p.lineage == record.lineage)
                    .filter_map(|peer| peer.reused_at)
                    .max();
                if lent > record.reused_at
                    && let Some(record) = self.records.get_mut(&id)
                {
                    record.reused_at = lent;
                    record.lent = true;
                }
                return;
            }
            path = node;
        }
    }

    /// Numbers every node depth first with one clock, so a node is above
    /// another exactly when its interval contains the other's, and nodes of
    /// different digests never are. Returns the records in that order.
    fn number(&mut self) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.records.len());
        let mut clock = 0;
        let mut pending: Vec<(NodeId, bool)> = Vec::new();
        for &root in self.trees.values() {
            pending.push((root, false));
            while let Some((node, done)) = pending.pop() {
                if done {
                    self.trie.records_mut(node).exit = clock;
                    continue;
                }
                clock += 1;
                let ends = self.trie.records_mut(node);
                ends.enter = clock;
                ends.ids.sort_unstable();
                ids.extend_from_slice(&ends.ids);
                pending.push((node, true));
                pending.extend(self.trie.children(node).rev().map(|child| (child, false)));
            }
        }
        ids
    }

    /// Orders every record for `next_victim`.
    pub fn rank(&mut self) {
        let ids = self.number();
        let mut standings: Vec<Standing> = ids
            .iter()
            .filter_map(|&id| {
                let record = self.records.get(&id)?;
                let ends = self.trie.records(record.node);
                Some(Standing {
                    id,
                    record,
                    enter: ends.enter,
                    exit: ends.exit,
                    branch: 0,
                    recency: record.used,
                    newer: 0,
                    child: None,
                    reused: self.fresh(record),
                    rooted: false,
                    fork: record.purpose == Purpose::Learned,
                })
            })
            .collect();
        // Each valid pair on one branch counts for both. The same tokens end
        // at the same node.
        for_each_nested(&mut standings, |a, b| {
            let nested = a.record.node == b.record.node || a.below(b);
            if nested && !a.record.invalid && !b.record.invalid {
                a.branch += 1;
                b.branch += 1;
            }
        });
        for_each_nested(&mut standings, |a, b| {
            if !a.below(b) {
                return;
            }
            let (prefix, record) = (a.record, b.record);
            if !prefix.invalid {
                b.rooted = true;
                // Every checkpoint on this record's branch is also on its
                // prefix's branch. Equal counts mean no other branch shares
                // the prefix, so it belongs to this conversation, and the
                // record takes its admission: a prefix published after its
                // leaf (spacing and write order decide that) then cannot
                // outlive the leaf, and the role order retires the covered
                // prefix first. A restore lends nothing: a client that resumed
                // at the prefix did not match the leaf. Shared prefixes and
                // learned branch points lend nothing either, so one
                // conversation never keeps another's leaves.
                if prefix.purpose != Purpose::Learned && a.branch == b.branch {
                    b.recency = b.recency.max(prefix.published);
                }
            }
            if record.invalid {
                return;
            }
            let (enter, exit) = *a.child.get_or_insert_with(|| {
                // Children are in numbering order.
                let intervals = self.trie.children(prefix.node).map(|child| {
                    let ends = self.trie.records(child);
                    (ends.enter, ends.exit)
                });
                intervals.take_while(|&(enter, _)| enter <= b.enter).last().unwrap_or_default()
            });
            a.fork |= b.enter < enter || exit < b.enter;
            a.recency = a.recency.max(record.used);
            a.reused |= self.fresh(record);
            a.newer += usize::from(
                record.lineage == prefix.lineage && record.purpose == Purpose::Generated,
            );
        });
        let ranks: Vec<_> = standings.iter().map(|s| (s.id, s.branch, s.order())).collect();
        self.ranked = ranks.iter().map(|&(id, _, order)| Reverse((order, id))).collect();
        for (id, branch, order) in ranks {
            if let Some(record) = self.records.get_mut(&id) {
                (record.branch, record.order) = (branch, order);
            }
        }
    }

    /// The best ranked record not tried since `rank`, and its tier: 0 is
    /// superseded, 2 reused. Retirements leave the ranking slightly stale. A
    /// checkpoint that the incoming one just extended stays.
    pub fn next_victim(&mut self, incoming: Option<&Incoming>) -> Option<(u64, u64)> {
        while let Some(Reverse((order, id))) = self.ranked.pop() {
            let Some(record) = self.records.get_mut(&id) else { continue };
            record.order = TRIED;
            let extended = incoming.is_some_and(|incoming| {
                !record.invalid
                    && (record.reused_at.is_none() || record.lent)
                    && order[0] != 0
                    && self.clock - record.published <= 1
                    && record.digest == *incoming.digest
                    && self.trie.path_is_prefix(record.node, record.tokens, incoming.tokens)
            });
            if !extended {
                return Some((id, order[0]));
            }
        }
        None
    }

    /// Whether every total equals its recomputation, for tests.
    pub fn is_consistent(&self) -> bool {
        let live = |bucket: &&Bucket| !bucket.ids.is_empty();
        let buckets = self.buckets.iter().filter(live);
        let bytes: usize = buckets.clone().map(|b| bucket_bytes(b.ids.capacity())).sum();
        let footprints: usize = self.records.values().map(|record| record.footprint).sum();
        let unique = |record: &Record| -> u64 {
            let own = record.buckets.iter().map(|&at| &self.buckets[at as usize]);
            own.filter(|bucket| bucket.ids.len() == 1).map(|bucket| bucket.bytes).sum()
        };
        bytes + footprints == self.metadata_bytes
            && buckets.clone().count() == self.files.len()
            && buckets.into_iter().all(|bucket| bucket.ids.is_sorted_by(|a, b| a < b))
            && self.records.values().all(|record| record.unique_bytes == unique(record))
    }
}

impl Drop for Catalog {
    fn drop(&mut self) {
        let records = self.records.len() * RECORD_BYTES;
        let buckets = self.buckets.iter().filter(|bucket| !bucket.ids.is_empty());
        let buckets: usize = buckets.map(|bucket| bucket_bytes(bucket.ids.capacity())).sum();
        let others = self.trees.len() * TREE_BYTES + self.pending.len() * PENDING_BYTES;
        self.ledger.release_metadata(records + buckets + others);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{Limits, Step};

    fn catalog() -> (Arc<Ledger>, Catalog) {
        let limits = Limits { total_bytes: 1 << 24, ram_bytes: 1 << 24, ..Limits::default() };
        let ledger = Arc::new(Ledger::new(limits, false));
        let mut catalog = Catalog::new(Arc::clone(&ledger));
        catalog.set_turnover(1 << 20);
        (ledger, catalog)
    }
    fn payloads(files: &[u8]) -> Vec<Payload> {
        let payload = |&id| Payload { file: File { private: false, id: [id; 16] }, bytes: 100 };
        files.iter().map(payload).collect()
    }
    fn publish(catalog: &mut Catalog, id: u64, tokens: &[Token], files: &[u8]) -> Result<()> {
        let used = catalog.tick().unwrap();
        let payloads = payloads(files);
        let new = New {
            id,
            epoch: id,
            digest: [7; 32],
            lineage: tokens.last().copied().unwrap_or_default().into(),
            purpose: Purpose::Prompt,
            input: b"",
            tokens: Some(tokens),
            payloads: &payloads,
            store_bytes: 50,
            used,
            used_at: 0,
            reused_at: None,
            recovered: false,
        };
        let expected = catalog.metadata_bytes() + catalog.preview(&new);
        catalog.add(&new)?;
        // A file named twice counts twice in the preview.
        let twice = files.len() - files.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert_eq!(catalog.metadata_bytes() + twice * bucket_bytes(1), expected);
        assert!(catalog.is_consistent());
        Ok(())
    }
    fn victims(catalog: &mut Catalog) -> Vec<u64> {
        catalog.rank();
        std::iter::from_fn(|| catalog.next_victim(None).map(|(id, _)| id)).collect()
    }

    #[test]
    fn totals_follow_shared_files_and_refusals() {
        let (ledger, mut catalog) = catalog();
        publish(&mut catalog, 1, &[1, 2], &[1, 2, 2]).unwrap();
        publish(&mut catalog, 2, &[1, 2, 3], &[1, 2, 3]).unwrap();
        publish(&mut catalog, 3, &[1, 2, 4], &[1, 4]).unwrap();
        let unique = |catalog: &Catalog, id| catalog.get(id).unwrap().unique_bytes;
        assert_eq!([1, 2, 3].map(|id| unique(&catalog, id)), [0, 100, 100]);
        let before = (ledger.snapshot().total_bytes, catalog.metadata_bytes());
        for step in [Step::Reserve, Step::Convert] {
            for attempts in 0..4 {
                ledger.fail_after(step, attempts);
                assert!(publish(&mut catalog, 4, &[1, 9], &[1, 7, 8]).is_err());
                assert_eq!((ledger.snapshot().total_bytes, catalog.metadata_bytes()), before);
                assert!(catalog.is_consistent());
            }
        }
        ledger.clear_faults();
        assert!(catalog.erase(2) && !catalog.erase(2) && catalog.is_consistent());
        assert_eq!(unique(&catalog, 1), 100);
        assert_eq!(catalog.references(&File { private: false, id: [1; 16] }), [1, 3]);
        assert!(catalog.erase(1) && catalog.erase(3) && catalog.is_consistent());
        assert_eq!((catalog.metadata_bytes(), ledger.snapshot().total_bytes), (0, 0));
    }

    #[test]
    fn covered_prefixes_leave_before_leaves_and_forks_last() {
        let (_ledger, mut catalog) = catalog();
        publish(&mut catalog, 1, &[1], &[1]).unwrap();
        publish(&mut catalog, 2, &[1, 2], &[2]).unwrap();
        assert_eq!(victims(&mut catalog), [2, 1]);
        publish(&mut catalog, 3, &[1, 2, 3], &[3]).unwrap();
        assert_eq!(victims(&mut catalog), [2, 3, 1]);
        catalog.touch(2, 5);
        assert!(catalog.use_dirty(2));
        assert_eq!(victims(&mut catalog), [3, 2, 1]);
        catalog.erase(3);
        publish(&mut catalog, 4, &[1, 2, 4], &[4]).unwrap();
        // It continues the restore of its nearest prefix.
        assert!(catalog.get(4).unwrap().lent);
        publish(&mut catalog, 5, &[1, 9], &[5]).unwrap();
        assert!(!catalog.get(5).unwrap().lent);
    }

    #[test]
    fn recovered_tokens_wait_for_their_record() {
        let (ledger, mut catalog) = catalog();
        catalog.add_pending(5, &[7; 32], 1, &[1, 2, 3]).unwrap();
        catalog.add_pending(6, &[8; 32], 2, &[4]).unwrap();
        assert_eq!(catalog.pending(5, &[7; 32], 1, 3), Some(true));
        assert_eq!(catalog.pending(5, &[8; 32], 1, 3), Some(false));
        assert_eq!(catalog.pending(9, &[7; 32], 1, 3), None);
        let new = New {
            id: 1,
            epoch: 5,
            digest: [7; 32],
            lineage: 1,
            purpose: Purpose::Generated,
            input: b"",
            tokens: None,
            payloads: &[],
            store_bytes: 0,
            used: 3,
            used_at: 0,
            reused_at: None,
            recovered: true,
        };
        catalog.add(&new).unwrap();
        catalog.release_pending();
        assert_eq!(catalog.get(1).unwrap().tokens, 3);
        assert!(catalog.is_prefix_of(1, 5, &[1, 2, 3, 4]) && !catalog.use_dirty(1));
        assert_eq!(ledger.snapshot().total_bytes, catalog.metadata_bytes());
        drop(catalog);
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }
}
