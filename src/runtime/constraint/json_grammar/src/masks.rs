//! Which masks are kept. The caller stores each in the slot named here.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::matcher::{Stack, Stacks};

/// Each entry holds a byte and a bit mask of the whole vocabulary (about
/// 280 KiB for 248K tokens). Long tool calls revisit at most a few dozen
/// canonical states, so this many keep them without unbounded memory.
pub const SLOTS: usize = 128;

/// A cheap hash. A request that made its states collide would only slow down
/// its own search through at most `SLOTS` entries.
#[derive(Default)]
struct Fold(u64);

impl Fold {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

impl Hasher for Fold {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        words.iter().for_each(|word| self.add(u64::from_le_bytes(*word)));
        if !rest.is_empty() {
            let mut last = [0; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last));
        }
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    fn finish(&self) -> u64 {
        // The map takes its bucket from the low bits; the high ones are mixed
        // best.
        self.0.rotate_left(26)
    }
}

/// The least recently used masks give way.
pub struct Masks {
    /// Every request needs the mask of the initial state, even after many
    /// completed calls: it is only evicted as the last one.
    initial: Stacks,
    slots: HashMap<Stacks, usize, BuildHasherDefault<Fold>>,
    /// Slots by their last use, the oldest first.
    order: Vec<usize>,
}

impl Masks {
    pub fn new(initial: Stacks) -> Self {
        Self { initial, slots: HashMap::default(), order: Vec::new() }
    }

    /// The slot of a canonical state's mask.
    pub fn find(&mut self, state: &[Stack]) -> Option<usize> {
        let slot = *self.slots.get(state)?;
        if self.order.last() != Some(&slot) {
            let at = self.order.iter().position(|&other| other == slot)?;
            self.order[at..].rotate_left(1);
        }
        Some(slot)
    }

    /// The slot for the mask of a state that has none yet.
    pub fn insert(&mut self, state: Stacks) -> usize {
        let mut slot = self.order.len();
        if slot >= SLOTS {
            let initial = self.slots.get(&self.initial).copied();
            let victim = usize::from(initial == self.order.first().copied());
            slot = self.order.remove(victim);
            self.slots.retain(|_, other| *other != slot);
        }
        self.order.push(slot);
        self.slots.insert(state, slot);
        slot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(symbol: u32) -> Stacks {
        vec![Stack { symbols: vec![symbol], ..Stack::default() }]
    }

    #[test]
    fn keeps_the_initial_and_the_recent() {
        let mut masks = Masks::new(state(0));
        for i in 0..SLOTS as u32 {
            assert_eq!(masks.insert(state(i)), i as usize);
        }
        assert_eq!(masks.find(&state(1)), Some(1));
        // 0 is the oldest but the initial state; 1 was just used.
        assert_eq!(masks.insert(state(1000)), 2);
        assert_eq!(masks.find(&state(2)), None);
        assert_eq!(masks.find(&state(0)), Some(0));
        assert_eq!(masks.find(&state(1000)), Some(2));
        for i in 0..1000 {
            masks.insert(state(2000 + i));
        }
        assert_eq!(masks.find(&state(0)), Some(0));
        assert_eq!(masks.slots.len(), SLOTS);
    }
}
