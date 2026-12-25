//! Schemas derived while compiling. They keep their address, by which the
//! compiler recognizes a schema it has compiled, until the grammar is done.

use std::cell::{Cell, OnceCell};

use gufo_json::Value;

use crate::error::{Result, invalid};
use crate::grammar::MAX_RULES;

#[derive(Default)]
pub struct Arena {
    first: OnceCell<Box<Node>>,
}

struct Node {
    value: Value,
    next: OnceCell<Box<Node>>,
}

impl Drop for Arena {
    fn drop(&mut self) {
        // One at a time: dropping the first node would recurse.
        let mut next = self.first.take();
        while let Some(mut node) = next {
            next = node.next.take();
        }
    }
}

/// Appends to an arena.
pub struct Store<'a> {
    end: Cell<&'a OnceCell<Box<Node>>>,
    count: Cell<usize>,
}

impl<'a> Store<'a> {
    pub fn new(arena: &'a Arena) -> Self {
        Self { end: Cell::new(&arena.first), count: Cell::new(0) }
    }

    /// Another store in the same arena, with a budget of its own.
    pub fn sibling(&self) -> Self {
        Self { end: Cell::new(self.end.get()), count: Cell::new(0) }
    }

    pub fn keep(&self, value: Value) -> Result<&'a Value> {
        if self.count.get() >= MAX_RULES {
            return invalid("schema expansion exceeds its resource budget");
        }
        self.count.set(self.count.get() + 1);
        let mut end = self.end.get();
        while let Some(node) = end.get() {
            end = &node.next;
        }
        let node = end.get_or_init(|| Box::new(Node { value, next: OnceCell::new() }));
        self.end.set(&node.next);
        Ok(&node.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_every_value() {
        let arena = Arena::default();
        let store = Store::new(&arena);
        let kept: Vec<&Value> =
            (0..MAX_RULES).map(|i| store.keep(Value::Bool(i % 2 == 0)).unwrap()).collect();
        assert!(kept.iter().enumerate().all(|(i, v)| v.as_bool() == Some(i % 2 == 0)));
        assert!(store.keep(Value::Null).is_err());
    }
}
