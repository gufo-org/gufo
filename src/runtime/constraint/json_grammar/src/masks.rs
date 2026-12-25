//! Which masks are kept. The caller stores each in the slot named here.

use std::collections::HashMap;

use crate::matcher::{Stack, Stacks};

/// Each entry holds a byte and a bit mask of the whole vocabulary (about
/// 280 KiB for 248K tokens). Long tool calls revisit at most a few dozen
/// canonical states, so this many keep them without unbounded memory.
pub const SLOTS: usize = 128;

/// The least recently used masks give way.
pub struct Masks {
    /// Every request needs the mask of the initial state, even after many
    /// completed calls: it is only evicted as the last one.
    initial: Stacks,
    slots: HashMap<Stacks, usize>,
    /// Slots by their last use, the oldest first.
    order: Vec<usize>,
}

impl Masks {
    pub fn new(initial: Stacks) -> Self {
        Self { initial, slots: HashMap::new(), order: Vec::new() }
    }

    /// The slot of a canonical state's mask.
    pub fn find(&mut self, state: &[Stack]) -> Option<usize> {
        let slot = *self.slots.get(state)?;
        self.order.retain(|&other| other != slot);
        self.order.push(slot);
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
