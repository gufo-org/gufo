//! A forest of compressed token tries whose nodes, edges and splits are
//! charged to the ledger as metadata.
//!
//! Invariants callers rely on:
//! - Every edge but a root's is non-empty, and children are sorted by the
//!   first token of their edge.
//! - `place` returns the node where the path ends exactly. A split inserts a
//!   new node above the existing one, so a node id stays with its path.
//! - `prune` erases only record-less leaves and merges a record-less unary
//!   node into its child, which keeps its id. It leaves the unary node when a
//!   full ledger refuses the merge; a later erasure can retry.

use crate::ledger::{Ledger, Refusal};
use std::collections::TryReserveError;
use std::sync::Arc;

pub type Token = u32;
pub type NodeId = u32;
type Result<T> = std::result::Result<T, Refusal>;

impl From<TryReserveError> for Refusal {
    fn from(_: TryReserveError) -> Self {
        Self::NoMemory
    }
}

/// What a node holds for its owner. A node with records is never pruned.
pub trait Records: Default {
    fn is_empty(&self) -> bool;
}

struct Node<R> {
    parent: Option<NodeId>,
    edge: Vec<Token>,
    children: Vec<(Token, NodeId)>,
    records: R,
}

pub struct Trie<R> {
    ledger: Arc<Ledger>,
    /// The charge of a node before its edge. It decides what a budget holds,
    /// so it is a constant of the cache, not the size of `Node`.
    node_bytes: usize,
    nodes: Vec<Node<R>>,
    free: Vec<NodeId>,
    charged: usize,
}

/// How many leading tokens agree. Whole blocks compare much faster than
/// single tokens, and long histories agree almost everywhere.
fn agreement(a: &[Token], b: &[Token]) -> usize {
    const BLOCK: usize = 64;
    let blocks = a.as_chunks::<BLOCK>().0.iter().zip(b.as_chunks::<BLOCK>().0);
    let equal = blocks.take_while(|(x, y)| x == y).count() * BLOCK;
    equal + a[equal..].iter().zip(&b[equal..]).take_while(|(x, y)| x == y).count()
}

fn copy(tokens: &[Token]) -> Result<Vec<Token>> {
    let mut edge = Vec::new();
    edge.try_reserve_exact(tokens.len())?;
    edge.extend_from_slice(tokens);
    Ok(edge)
}

impl<R: Records> Trie<R> {
    pub fn new(ledger: Arc<Ledger>, node_bytes: usize) -> Self {
        Self { ledger, node_bytes, nodes: Vec::new(), free: Vec::new(), charged: 0 }
    }

    /// The ledger bytes of all nodes.
    pub fn charged(&self) -> usize {
        self.charged
    }

    fn bytes(&self, tokens: usize) -> usize {
        self.node_bytes + tokens * size_of::<Token>()
    }

    fn node(&self, id: NodeId) -> &Node<R> {
        &self.nodes[id as usize]
    }
    fn node_mut(&mut self, id: NodeId) -> &mut Node<R> {
        &mut self.nodes[id as usize]
    }
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.node(id).parent
    }
    pub fn records(&self, id: NodeId) -> &R {
        &self.node(id).records
    }
    pub fn records_mut(&mut self, id: NodeId) -> &mut R {
        &mut self.node_mut(id).records
    }
    pub fn children(&self, id: NodeId) -> impl DoubleEndedIterator<Item = NodeId> + '_ {
        self.node(id).children.iter().map(|&(_, child)| child)
    }
    pub fn is_bare(&self, id: NodeId) -> bool {
        self.node(id).children.is_empty() && self.node(id).records.is_empty()
    }

    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.ledger.charge_metadata(bytes)?;
        self.charged += bytes;
        Ok(())
    }
    fn release(&mut self, bytes: usize) {
        self.ledger.release_metadata(bytes);
        self.charged -= bytes;
    }

    /// Room for the nodes one `place` or `add_root` adds.
    fn reserve_nodes(&mut self) -> Result<()> {
        // `free` can then hold every node, so releasing one never allocates.
        self.nodes.try_reserve(2)?;
        self.free.try_reserve(self.nodes.len() + 2 - self.free.len())?;
        Ok(())
    }
    fn store(&mut self, node: Node<R>) -> NodeId {
        if let Some(id) = self.free.pop() {
            *self.node_mut(id) = node;
            return id;
        }
        self.nodes.push(node);
        (self.nodes.len() - 1) as NodeId
    }
    fn discard(&mut self, id: NodeId) -> Node<R> {
        self.free.push(id);
        let empty =
            Node { parent: None, edge: Vec::new(), children: Vec::new(), records: R::default() };
        std::mem::replace(self.node_mut(id), empty)
    }

    fn slot(&self, parent: NodeId, first: Token) -> std::result::Result<usize, usize> {
        self.node(parent).children.binary_search_by_key(&first, |&(token, _)| token)
    }

    pub fn add_root(&mut self) -> Result<NodeId> {
        self.reserve_nodes()?;
        self.charge(self.bytes(0))?;
        let root =
            Node { parent: None, edge: Vec::new(), children: Vec::new(), records: R::default() };
        Ok(self.store(root))
    }

    /// Removes a root that is bare.
    pub fn remove_root(&mut self, root: NodeId) {
        debug_assert!(self.is_bare(root) && self.parent(root).is_none());
        self.discard(root);
        self.release(self.bytes(0));
    }

    /// The node where `tokens` ends below `root`, creating and splitting nodes
    /// as needed. A refusal changes nothing.
    pub fn place(&mut self, root: NodeId, mut tokens: &[Token]) -> Result<NodeId> {
        self.reserve_nodes()?;
        let mut at = root;
        while let Some(&first) = tokens.first() {
            let slot = match self.slot(at, first) {
                Ok(slot) => slot,
                Err(slot) => return self.add_leaf(at, slot, first, tokens),
            };
            let old = self.node(at).children[slot].1;
            let common = agreement(&self.node(old).edge, tokens);
            tokens = &tokens[common..];
            if common < self.node(old).edge.len() {
                return self.split(at, slot, old, common, tokens);
            }
            at = old;
        }
        Ok(at)
    }

    fn add_leaf(
        &mut self,
        parent: NodeId,
        slot: usize,
        first: Token,
        tokens: &[Token],
    ) -> Result<NodeId> {
        self.charge(self.bytes(tokens.len()))?;
        let edge = copy(tokens).and_then(|edge| {
            self.node_mut(parent).children.try_reserve(1)?;
            Ok(edge)
        });
        let edge = edge.inspect_err(|_| self.release(self.bytes(tokens.len())))?;
        let leaf = Node { parent: Some(parent), edge, children: Vec::new(), records: R::default() };
        let leaf = self.store(leaf);
        self.node_mut(parent).children.insert(slot, (first, leaf));
        Ok(leaf)
    }

    /// Splits `old`, the child of `parent` at `slot`, after `common` tokens and
    /// returns the node where `rest`, the tokens after those, ends.
    fn split(
        &mut self,
        parent: NodeId,
        slot: usize,
        old: NodeId,
        common: usize,
        rest: &[Token],
    ) -> Result<NodeId> {
        // Everything that can fail happens before the first change. The parts
        // are admitted one by one, before the edge they replace is released.
        let whole = self.node(old).edge.len();
        let mut parts = [common, whole - common, rest.len()].map(|tokens| self.bytes(tokens));
        if rest.is_empty() {
            parts[2] = 0;
        }
        let before = self.charged;
        let copies = parts
            .into_iter()
            .filter(|&bytes| bytes != 0)
            .try_for_each(|bytes| self.charge(bytes))
            .and_then(|()| {
                let edge = &self.node(old).edge;
                let mut children = Vec::new();
                children.try_reserve_exact(2)?;
                Ok((copy(&edge[..common])?, copy(&edge[common..])?, copy(rest)?, children))
            });
        let (head, tail, rest, mut children) = match copies {
            Ok(copies) => copies,
            Err(refusal) => {
                self.release(self.charged - before);
                return Err(refusal);
            }
        };
        children.push((tail[0], old));
        let split =
            self.store(Node { parent: Some(parent), edge: head, children, records: R::default() });
        self.node_mut(parent).children[slot].1 = split;
        self.node_mut(old).edge = tail;
        self.node_mut(old).parent = Some(split);
        self.release(self.bytes(whole));
        let Some(&first) = rest.first() else { return Ok(split) };
        let leaf =
            Node { parent: Some(split), edge: rest, children: Vec::new(), records: R::default() };
        let leaf = self.store(leaf);
        let children = &mut self.node_mut(split).children;
        let slot = usize::from(children[0].0 < first);
        children.insert(slot, (first, leaf));
        Ok(leaf)
    }

    /// Removes the nodes from `at` toward the root that nothing needs.
    pub fn prune(&mut self, mut at: NodeId) {
        while let Some(parent) = self.parent(at) {
            let node = self.node(at);
            if !node.records.is_empty() || node.children.len() > 1 {
                return;
            }
            let Ok(slot) = self.slot(parent, node.edge[0]) else { return };
            let length = node.edge.len();
            if let Some(&(_, child)) = node.children.first() {
                let suffix = self.node(child).edge.len();
                let Ok(()) = self.charge(self.bytes(length + suffix)) else { return };
                let mut merged = Vec::new();
                if merged.try_reserve_exact(length + suffix).is_err() {
                    self.release(self.bytes(length + suffix));
                    return;
                }
                merged.extend_from_slice(&self.node(at).edge);
                merged.extend_from_slice(&self.node(child).edge);
                self.node_mut(child).edge = merged;
                self.node_mut(child).parent = Some(parent);
                self.node_mut(parent).children[slot].1 = child;
                self.release(self.bytes(suffix));
            } else {
                self.node_mut(parent).children.remove(slot);
            }
            self.discard(at);
            self.release(self.bytes(length));
            at = parent;
        }
    }

    /// The node bytes `place(root, tokens)` would add, changing nothing.
    pub fn preview(&self, root: NodeId, mut tokens: &[Token]) -> usize {
        let mut at = root;
        while let Some(&first) = tokens.first() {
            let Ok(slot) = self.slot(at, first) else { return self.bytes(tokens.len()) };
            at = self.node(at).children[slot].1;
            let edge = &self.node(at).edge;
            let common = agreement(edge, tokens);
            tokens = &tokens[common..];
            if common < edge.len() {
                // The split node; both parts of the edge cost what it did.
                let rest = if tokens.is_empty() { 0 } else { self.bytes(tokens.len()) };
                return self.node_bytes + rest;
            }
        }
        0
    }

    /// The node bytes of a new root with `tokens` below it.
    pub fn preview_root(&self, tokens: &[Token]) -> usize {
        let leaf = if tokens.is_empty() { 0 } else { self.bytes(tokens.len()) };
        self.bytes(0) + leaf
    }

    /// Visits each node whose path is a prefix of `tokens`, shortest first.
    pub fn for_each_prefix(
        &self,
        root: NodeId,
        mut tokens: &[Token],
        mut visit: impl FnMut(NodeId),
    ) {
        let mut at = root;
        visit(at);
        while let Some(&first) = tokens.first() {
            let Ok(slot) = self.slot(at, first) else { return };
            at = self.node(at).children[slot].1;
            let edge = &self.node(at).edge;
            let Some(rest) = tokens.strip_prefix(&edge[..]) else { return };
            tokens = rest;
            visit(at);
        }
    }

    /// The most tokens a path to an accepted node shares with `tokens`.
    pub fn longest_agreement(
        &self,
        root: NodeId,
        mut tokens: &[Token],
        mut accepts: impl FnMut(&R) -> bool,
    ) -> Result<usize> {
        // Everything below a node on the path agrees at least as far as the
        // node, so the deepest subtree with an accepted node decides.
        let mut path = Vec::new();
        let (mut at, mut depth) = (root, 0);
        loop {
            path.try_reserve(1)?;
            path.push((at, depth));
            let Some(&first) = tokens.first() else { break };
            let Ok(slot) = self.slot(at, first) else { break };
            at = self.node(at).children[slot].1;
            let common = agreement(&self.node(at).edge, tokens);
            depth += common;
            tokens = &tokens[common..];
            if common < self.node(at).edge.len() {
                path.try_reserve(1)?;
                path.push((at, depth));
                break;
            }
        }
        let mut pending = Vec::new();
        let mut visited = None;
        for (top, depth) in path.into_iter().rev() {
            pending.push(top);
            while let Some(at) = pending.pop() {
                if accepts(&self.node(at).records) {
                    return Ok(depth);
                }
                pending.try_reserve(self.node(at).children.len())?;
                pending.extend(self.children(at).filter(|&child| Some(child) != visited));
            }
            visited = Some(top);
        }
        Ok(0)
    }

    /// The path from the root to `at`, its edges in reverse order.
    fn edges_up(&self, at: NodeId) -> impl Iterator<Item = &[Token]> {
        std::iter::successors(Some(at), |&id| self.parent(id)).map(|id| &self.node(id).edge[..])
    }

    /// The tokens on the path to `at`.
    pub fn depth(&self, at: NodeId) -> usize {
        self.edges_up(at).map(<[Token]>::len).sum()
    }

    /// Whether the path to `at`, `depth` tokens long, is a prefix of `tokens`.
    pub fn path_is_prefix(&self, at: NodeId, depth: usize, tokens: &[Token]) -> bool {
        let Some(mut left) = tokens.get(..depth) else { return false };
        for edge in self.edges_up(at) {
            let Some(rest) = left.strip_suffix(edge) else { return false };
            left = rest;
        }
        left.is_empty()
    }

    /// Writes the path to `at` into `out`; false when their lengths differ.
    pub fn copy_path(&self, at: NodeId, out: &mut [Token]) -> bool {
        let mut end = out.len();
        for edge in self.edges_up(at) {
            let Some(start) = end.checked_sub(edge.len()) else { return false };
            out[start..end].copy_from_slice(edge);
            end = start;
        }
        end == 0
    }

    /// The tokens held in edges.
    pub fn tokens(&self) -> usize {
        self.nodes.iter().map(|node| node.edge.len()).sum()
    }
}

impl<R> Drop for Trie<R> {
    fn drop(&mut self) {
        self.nodes.clear();
        self.ledger.release_metadata(self.charged);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{Limits, Step};

    #[derive(Default)]
    struct Count(usize);
    impl Records for Count {
        fn is_empty(&self) -> bool {
            self.0 == 0
        }
    }

    fn setup(budget: usize) -> (Arc<Ledger>, Trie<Count>, NodeId) {
        let limits = Limits { total_bytes: budget, ram_bytes: budget, ..Limits::default() };
        let ledger = Arc::new(Ledger::new(limits, false));
        let mut trie = Trie::new(Arc::clone(&ledger), 100);
        let root = trie.add_root().unwrap();
        (ledger, trie, root)
    }

    /// Token lists that share, extend, split and repeat prefixes.
    fn lists() -> Vec<Vec<Token>> {
        let mut seed = 7u32;
        let mut next = |below: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % below
        };
        let mut lists: Vec<Vec<Token>> = vec![vec![]];
        for _ in 0..200 {
            let mut tokens = lists[next(lists.len() as u32) as usize].clone();
            tokens.truncate(next(tokens.len() as u32 + 1) as usize);
            tokens.extend((0..next(150)).map(|i| if i % 70 == 0 { next(3) } else { i }));
            lists.push(tokens);
        }
        lists
    }

    #[test]
    fn matches_a_plain_list_of_token_lists() {
        let (ledger, mut trie, root) = setup(1 << 30);
        let lists = lists();
        let mut nodes = Vec::new();
        for tokens in &lists {
            let (before, expected) = (trie.charged(), trie.preview(root, tokens));
            let node = trie.place(root, tokens).unwrap();
            assert_eq!(trie.charged(), before + expected);
            trie.records_mut(node).0 += 1;
            nodes.push(node);
        }
        assert_eq!(ledger.snapshot().total_bytes, trie.charged());
        for (tokens, &node) in lists.iter().zip(&nodes) {
            let mut path = vec![0; tokens.len()];
            assert!(trie.copy_path(node, &mut path) && path == *tokens);
            let mut found = 0;
            trie.for_each_prefix(root, tokens, |at| found += trie.records(at).0);
            assert_eq!(found, lists.iter().filter(|l| tokens.starts_with(l)).count());
            for (other, &at) in lists.iter().zip(&nodes) {
                assert_eq!(trie.path_is_prefix(at, other.len(), tokens), tokens.starts_with(other));
            }
            let longest = trie.longest_agreement(root, &tokens[..tokens.len() / 2], |r| r.0 > 0);
            assert_eq!(longest, Ok(tokens.len() / 2));
        }
        for &node in nodes.iter().rev() {
            trie.records_mut(node).0 -= 1;
            trie.prune(node);
        }
        assert!(trie.is_bare(root));
        assert_eq!((trie.charged(), trie.tokens()), (100, 0));
        drop(trie);
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }

    #[test]
    fn agreement_counts_only_accepted_nodes() {
        let (_ledger, mut trie, root) = setup(1 << 20);
        for (records, tokens) in [(1, &[1, 2, 3, 4][..]), (2, &[1, 2, 9]), (3, &[5])] {
            let node = trie.place(root, tokens).unwrap();
            trie.records_mut(node).0 = records;
        }
        let longest = |accepted| {
            trie.longest_agreement(root, &[1, 2, 3, 7], |records| records.0 == accepted).unwrap()
        };
        assert_eq!([longest(1), longest(2), longest(3), longest(4)], [3, 2, 0, 0]);
    }

    #[test]
    fn a_refused_split_changes_nothing() {
        let (ledger, mut trie, root) = setup(1 << 20);
        let long = trie.place(root, &[1, 2, 3, 4]).unwrap();
        trie.records_mut(long).0 = 1;
        let before = ledger.snapshot().total_bytes;
        for step in [Step::Reserve, Step::Convert] {
            for attempts in 0..3 {
                ledger.fail_after(step, attempts);
                assert_eq!(trie.place(root, &[1, 2, 7]), Err(Refusal::NoMemory));
                assert_eq!((ledger.snapshot().total_bytes, trie.charged()), (before, before));
                assert!(trie.path_is_prefix(long, 4, &[1, 2, 3, 4]));
            }
        }
        let short = trie.place(root, &[1, 2]).unwrap();
        // Without room for the merged edge the unary node stays usable.
        ledger.fail_after(Step::Reserve, 0);
        trie.prune(short);
        assert_eq!(trie.parent(long), Some(short));
        trie.prune(short);
        assert_eq!(trie.parent(long), Some(root));
        assert_eq!(trie.charged(), before);
    }
}
