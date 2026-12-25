//! Bounded caches of compiled grammars. Compiling happens outside the locks,
//! so that unrelated requests proceed.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockWriteGuard};

use crate::error::Result;
use crate::grammar::Grammar;
use crate::work::MAX_CACHED;

const CAPACITY: usize = 16;

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The last grammars that were built, in the order they were.
pub struct Recent<Key>(Mutex<Vec<(Key, Arc<Grammar>)>>);

impl<Key: PartialEq> Recent<Key> {
    pub const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn find(&self, key: &Key) -> Option<Arc<Grammar>> {
        locked(&self.0).iter().find(|(known, _)| known == key).map(|(_, found)| Arc::clone(found))
    }

    pub fn get_or(
        &self,
        key: Key,
        build: impl FnOnce(&Key) -> Result<Grammar>,
    ) -> Result<Arc<Grammar>> {
        if let Some(found) = self.find(&key) {
            return Ok(found);
        }
        let built = Arc::new(build(&key)?);
        let mut entries = locked(&self.0);
        if let Some((_, found)) = entries.iter().find(|(known, _)| *known == key) {
            return Ok(Arc::clone(found));
        }
        // The cache keeps its tools' grammars alive too: bound their total
        // size.
        let mut kept: u64 = built.work + entries.iter().map(|(_, kept)| kept.work).sum::<u64>();
        while !entries.is_empty() && (entries.len() >= CAPACITY || kept > MAX_CACHED) {
            kept -= entries.remove(0).1.work;
        }
        entries.push((key, Arc::clone(&built)));
        Ok(built)
    }
}

/// Grammars by schema and options. Protects schemas used twice within one
/// cache-sized window, and evicts one-offs by their key, not their age, so
/// that rotating through 17 tools does not evict the tool needed next on every
/// request.
pub struct Schemas<Options>(RwLock<Entries<Options>>);

struct Entries<Options> {
    /// In the order of their schemas, so that rotating through one tool more
    /// than fits does not evict the one needed next on every request.
    entries: Vec<Entry<Options>>,
    /// What the grammars took to compile.
    work: u64,
    clock: u64,
    last_insert: u64,
    /// The keys' hashes of recent misses: an entry may be evicted before its
    /// second lookup. A collision can affect eviction, never a lookup.
    misses: [Option<u64>; CAPACITY],
}

/// A compiled schema and the work it took: a request is charged the same
/// whether or not the grammar was cached.
#[derive(Debug, Clone)]
pub struct Compiled {
    pub grammar: Arc<Grammar>,
    pub work: u64,
}

struct Entry<Options> {
    hash: u64,
    schema: String,
    options: Options,
    compiled: Compiled,
    last: u64,
    reused: bool,
}

impl<Options: Ord + Hash> Entries<Options> {
    /// Where the entry is, or belongs in the order of schemas.
    fn at(&self, schema: &str, options: &Options) -> std::result::Result<usize, usize> {
        self.entries.binary_search_by(|entry| {
            (entry.schema.as_str(), &entry.options).cmp(&(schema, options))
        })
    }

    fn find(&self, schema: &str, options: &Options) -> Option<usize> {
        self.at(schema, options).ok()
    }

    /// Once a schema has proved reusable since the last insertion, a hit
    /// changes nothing: a stable working set needs only the read lock.
    fn is_counted(&self, entry: &Entry<Options>) -> bool {
        entry.reused && entry.last >= self.last_insert
    }

    fn hit(&mut self, index: usize) -> Compiled {
        if !self.is_counted(&self.entries[index]) {
            self.misses[self.clock as usize % CAPACITY] = None;
            self.clock += 1;
            let entry = &mut self.entries[index];
            entry.reused = self.clock - entry.last <= CAPACITY as u64;
            entry.last = self.clock;
        }
        self.entries[index].compiled.clone()
    }

    fn insert(&mut self, mut entry: Entry<Options>) {
        entry.reused = self.misses.contains(&Some(entry.hash));
        self.misses[self.clock as usize % CAPACITY] = Some(entry.hash);
        self.clock += 1;
        entry.last = self.clock;
        self.last_insert = self.clock;
        let (Ok(at) | Err(at)) = self.at(&entry.schema, &entry.options);
        self.work += entry.compiled.work;
        self.entries.insert(at, entry);
        // Large grammars leave before the cache is full: their work bounds the
        // memory it holds.
        while self.entries.len() > 1 && (self.entries.len() > CAPACITY || self.work > MAX_CACHED) {
            // Of more than 16 entries one is always eligible: at most 15 older
            // ones were touched in the last 16 recorded accesses.
            let clock = self.clock;
            let eligible = self.entries.iter().position(|entry| {
                entry.last != clock && (!entry.reused || clock - entry.last >= CAPACITY as u64)
            });
            let oldest = || (0..self.entries.len()).min_by_key(|&at| self.entries[at].last);
            let Some(victim) = eligible.or_else(oldest) else { break };
            self.work -= self.entries.remove(victim).compiled.work;
        }
    }
}

impl<Options: Ord + Hash> Schemas<Options> {
    pub const fn new() -> Self {
        Self(RwLock::new(Entries {
            entries: Vec::new(),
            work: 0,
            clock: 0,
            last_insert: 0,
            misses: [None; CAPACITY],
        }))
    }

    fn hash(schema: &str, options: &Options) -> u64 {
        let mut hasher = DefaultHasher::new();
        (schema, options).hash(&mut hasher);
        hasher.finish()
    }

    fn write(&self) -> RwLockWriteGuard<'_, Entries<Options>> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn find(&self, schema: &str, options: &Options) -> Option<Compiled> {
        {
            let entries = self.0.read().unwrap_or_else(PoisonError::into_inner);
            let entry = &entries.entries[entries.find(schema, options)?];
            if entries.is_counted(entry) {
                return Some(entry.compiled.clone());
            }
        }
        // The entry can disappear while switching to the write lock.
        let mut entries = self.write();
        entries.find(schema, options).map(|index| entries.hit(index))
    }

    /// Keeps `compiled`, unless another request was faster; returns the kept
    /// grammar.
    pub fn insert(&self, schema: &str, options: Options, compiled: Compiled) -> Arc<Grammar> {
        let hash = Self::hash(schema, &options);
        let mut entries = self.write();
        if let Some(index) = entries.find(schema, &options) {
            return entries.hit(index).grammar;
        }
        let grammar = Arc::clone(&compiled.grammar);
        let schema = schema.to_owned();
        entries.insert(Entry { hash, schema, options, compiled, last: 0, reused: false });
        grammar
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grammar of `schema`, which takes `work` to build.
    fn get<Options: Ord + Hash>(
        cache: &Schemas<Options>,
        schema: &str,
        options: Options,
        work: u64,
        built: &mut u32,
    ) -> Arc<Grammar> {
        cache.find(schema, &options).map_or_else(
            || {
                *built += 1;
                cache.insert(schema, options, Compiled { grammar: Arc::default(), work })
            },
            |compiled| {
                assert_eq!(compiled.work, work);
                compiled.grammar
            },
        )
    }

    #[test]
    fn reuses_and_bounds_schemas() {
        let cache = Schemas::<bool>::new();
        let mut built = 0;
        let first = get(&cache, "{}", true, 1, &mut built);
        let again = get(&cache, "{}", true, 1, &mut built);
        assert!(Arc::ptr_eq(&first, &again));
        let other = get(&cache, "{}", false, 1, &mut built);
        assert!(!Arc::ptr_eq(&first, &other) && built == 2);
        // A schema in use outlasts any number of others.
        for i in 0..200 {
            get(&cache, &format!("{{{i}}}"), true, 1, &mut built);
            let kept = get(&cache, "{}", true, 1, &mut built);
            assert!(Arc::ptr_eq(&first, &kept));
        }
        assert_eq!(built, 202);
        assert!(cache.0.read().unwrap().entries.len() <= CAPACITY);
    }

    #[test]
    fn rotating_one_more_schema_than_fit_keeps_most() {
        let cache = Schemas::<()>::new();
        let mut built = 0;
        for i in 0..170 {
            get(&cache, &format!("{{{}}}", i % 17), (), 1, &mut built);
        }
        assert!(built < 60, "{built}");
    }

    #[test]
    fn large_grammars_leave_early() {
        let cache = Schemas::<()>::new();
        let mut built = 0;
        for i in 0..8 {
            get(&cache, &format!("{{{i}}}"), (), MAX_CACHED / 4, &mut built);
            let entries = cache.0.read().unwrap();
            assert!(entries.work <= MAX_CACHED && entries.entries.len() <= 4);
        }
        // One grammar stays even when it is larger than all may be.
        let large = get(&cache, "{}", (), MAX_CACHED + 1, &mut built);
        assert_eq!(cache.0.read().unwrap().entries.len(), 1);
        assert!(Arc::ptr_eq(&large, &get(&cache, "{}", (), MAX_CACHED + 1, &mut built)));

        let recent = Recent::<u8>::new();
        for i in 0..8 {
            let grammar = Grammar { work: MAX_CACHED / 4, ..Grammar::default() };
            recent.get_or(i, |_| Ok(grammar)).unwrap();
        }
        assert_eq!(recent.0.lock().unwrap().len(), 4);
    }

    #[test]
    fn failures_are_not_kept() {
        let recent = Recent::<u8>::new();
        assert!(recent.get_or(1, |_| crate::error::invalid("no")).is_err());
        let built = recent.get_or(1, |_| Ok(Grammar::default())).unwrap();
        assert!(Arc::ptr_eq(&built, &recent.get_or(1, |_| Ok(Grammar::default())).unwrap()));
    }
}
