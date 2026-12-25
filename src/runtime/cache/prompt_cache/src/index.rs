//! Which entry ends where in the token tries: the prompt cache's directory.
//! Entries are the caller's records, known here only by a pointer that is
//! handed back and never read.

use crate::ledger::{Ledger, Refusal};
use crate::trie::{NodeId, Records, Token, Trie};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

pub type Owner = *mut c_void;

type Result<T> = std::result::Result<T, Refusal>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub id: u64,
    pub owner: Owner,
}

impl Records for Vec<Entry> {
    fn is_empty(&self) -> bool {
        self.is_empty()
    }
}

struct Place {
    node: NodeId,
    owner: Owner,
    /// What the ledger holds for the record itself, nodes aside.
    bytes: usize,
}

pub struct Index {
    ledger: Arc<Ledger>,
    trie: Trie<Vec<Entry>>,
    directory: BTreeMap<u64, Place>,
    next: u64,
    record_bytes: usize,
}

impl Index {
    pub fn new(ledger: Arc<Ledger>, node_bytes: usize) -> Self {
        let trie = Trie::new(Arc::clone(&ledger), node_bytes);
        Self { ledger, trie, directory: BTreeMap::new(), next: 1, record_bytes: 0 }
    }

    pub fn add_tree(&mut self) -> Result<NodeId> {
        self.trie.add_root()
    }

    /// Removes a tree without entries; false when it has some.
    pub fn remove_tree(&mut self, root: NodeId) -> bool {
        let bare = self.trie.is_bare(root);
        if bare {
            self.trie.remove_root(root);
        }
        bare
    }

    /// Adds an entry at `tokens` and charges `bytes` for its record.
    pub fn insert(
        &mut self,
        root: NodeId,
        tokens: &[Token],
        owner: Owner,
        bytes: usize,
    ) -> Result<u64> {
        self.ledger.charge_metadata(bytes)?;
        let placed = self.trie.place(root, tokens).and_then(|node| {
            let records = self.trie.records_mut(node);
            match records.try_reserve(1) {
                Ok(()) => Ok(node),
                Err(_) => {
                    self.trie.prune(node);
                    Err(Refusal::NoMemory)
                }
            }
        });
        let node = placed.inspect_err(|_| self.ledger.release_metadata(bytes))?;
        let id = self.next;
        self.next += 1;
        self.trie.records_mut(node).push(Entry { id, owner });
        self.directory.insert(id, Place { node, owner, bytes });
        self.record_bytes += bytes;
        Ok(id)
    }

    pub fn owner(&self, id: u64) -> Option<Owner> {
        self.directory.get(&id).map(|place| place.owner)
    }

    /// The first entry after `id`, in insertion order.
    pub fn next(&self, id: u64) -> Option<Entry> {
        let after = (std::ops::Bound::Excluded(id), std::ops::Bound::Unbounded);
        self.directory.range(after).next().map(|(&id, place)| Entry { id, owner: place.owner })
    }

    /// Removes the entry, if known. Its bytes are released before its path is
    /// compacted, which can need the room.
    pub fn erase(&mut self, id: u64) {
        let Some(place) = self.directory.remove(&id) else { return };
        self.ledger.release_metadata(place.bytes);
        self.record_bytes -= place.bytes;
        self.trie.records_mut(place.node).retain(|entry| entry.id != id);
        self.trie.prune(place.node);
    }

    /// Visits the entries whose tokens are a prefix of `tokens`, shortest
    /// first, then in insertion order.
    pub fn for_each_prefix(&self, root: NodeId, tokens: &[Token], mut visit: impl FnMut(Entry)) {
        self.trie.for_each_prefix(root, tokens, |node| {
            self.trie.records(node).iter().copied().for_each(&mut visit);
        });
    }

    /// The most tokens any accepted entry shares with `tokens`.
    pub fn longest_agreement(
        &self,
        root: NodeId,
        tokens: &[Token],
        mut accepts: impl FnMut(Owner) -> bool,
    ) -> Result<usize> {
        self.trie.longest_agreement(root, tokens, |entries| {
            entries.iter().any(|entry| accepts(entry.owner))
        })
    }

    /// Writes the entry's tokens; false when unknown or of another length.
    pub fn copy_tokens(&self, id: u64, out: &mut [Token]) -> bool {
        self.directory.get(&id).is_some_and(|place| self.trie.copy_path(place.node, out))
    }

    /// The ledger bytes of nodes and records.
    pub fn charged(&self) -> usize {
        self.trie.charged() + self.record_bytes
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        self.ledger.release_metadata(self.record_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{Limits, Step};

    fn owner(value: usize) -> Owner {
        std::ptr::without_provenance_mut(value)
    }

    #[test]
    fn entries_come_back_in_order_and_release_their_bytes() {
        let limits = Limits { total_bytes: 1 << 20, ram_bytes: 1 << 20, ..Limits::default() };
        let ledger = Arc::new(Ledger::new(limits, false));
        let mut index = Index::new(Arc::clone(&ledger), 100);
        let (a, b) = (index.add_tree().unwrap(), index.add_tree().unwrap());
        let long = index.insert(a, &[1, 2, 3], owner(30), 10).unwrap();
        let short = index.insert(a, &[1], owner(10), 10).unwrap();
        let twin = index.insert(a, &[1, 2, 3], owner(31), 10).unwrap();
        let other = index.insert(b, &[1], owner(99), 10).unwrap();
        ledger.fail_after(Step::Reserve, 1);
        assert_eq!(index.insert(a, &[7], owner(1), 10), Err(Refusal::NoMemory));
        assert_eq!(ledger.snapshot().total_bytes, index.charged());
        let mut found = Vec::new();
        index.for_each_prefix(a, &[1, 2, 3, 4], |entry| found.push(entry.id));
        assert_eq!(found, [short, long, twin]);
        let mut tokens = [0; 3];
        assert!(index.copy_tokens(twin, &mut tokens) && tokens == [1, 2, 3]);
        assert!(!index.copy_tokens(short, &mut tokens));
        assert_eq!(index.next(long), Some(Entry { id: short, owner: owner(10) }));
        assert!(!index.remove_tree(b));
        assert_eq!(index.owner(other), Some(owner(99)));
        index.erase(other);
        index.erase(other);
        assert_eq!(index.owner(other), None);
        assert!(index.remove_tree(b));
        drop(index);
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }
}
