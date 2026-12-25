//! The work budget of one schema. A schema is untrusted input: whatever loops
//! over or copies a part of it takes the cost here first, so that references,
//! which name the same part many times, cannot multiply it. The cost depends on
//! the schema alone, never on time, addresses or caches: all ranks of a model
//! must agree on which schemas they accept.

use std::cell::Cell;

use gufo_json::Value;

use crate::error::{Result, invalid};
use crate::json;

/// Work units for compiling one schema: everything the compiler does for it
/// shares them. A unit is one to three nanoseconds; the weights below keep the
/// memory of a compile near 100 MiB.
pub const MAX_SCHEMA: u64 = 1 << 27;
/// Shared by the schemas a request compiles together, in their order.
pub const MAX_REQUEST: u64 = 2 * MAX_SCHEMA;
/// What the grammars of one cache may have taken to compile together. It
/// bounds their memory, which the number of entries does not.
pub const MAX_CACHED: u64 = MAX_SCHEMA;

pub const SEARCH: u64 = 128;
pub const MEMBER: u64 = 16;
pub const COPY: u64 = 128;
pub const RULE: u64 = 256;
pub const SEQUENCE: u64 = 32;
pub const SYMBOL: u64 = 2;
pub const CLASS: u64 = 64;
pub const LEXEME: u64 = 1024;
pub const NUMBER: u64 = 4096;
pub const EXPAND: u64 = 32;
/// The JSON rules every compiler starts with, in place of the weights above.
pub const PRELUDE: u64 = 8192;
pub const CONJUNCTION: u64 = 1024;

pub const REFUSAL: &str = "schema exceeds its work budget";
const INTERSECTION_REFUSAL: &str = "schema intersection exceeds its resource budget";

#[derive(Debug)]
pub struct Work {
    budget: u64,
    left: Cell<u64>,
    refusal: Cell<&'static str>,
}

impl Default for Work {
    fn default() -> Self {
        Self::new(MAX_SCHEMA)
    }
}

impl Work {
    pub const fn new(budget: u64) -> Self {
        Self { budget, left: Cell::new(budget), refusal: Cell::new(REFUSAL) }
    }

    pub fn used(&self) -> u64 {
        self.budget - self.left.get()
    }

    pub fn charge(&self, units: u64) -> Result<()> {
        let left = self.left.get().checked_sub(units);
        self.left.set(left.unwrap_or(0));
        if left.is_none() { invalid(self.refusal.get()) } else { Ok(()) }
    }

    /// Lets `spend` count down the budget itself.
    pub fn lend<T>(&self, spend: impl FnOnce(&mut u64) -> T) -> T {
        let mut left = self.left.get();
        let result = spend(&mut left);
        self.left.set(left);
        result
    }

    /// `build` for the fixed price `units`. It spends a budget of its own: a
    /// build that takes more than its price must not need more than that. The
    /// price comes first, so that an exhausted budget does not build anything.
    pub fn at_price<T>(&self, units: u64, build: impl FnOnce() -> Result<T>) -> Result<T> {
        self.charge(units)?;
        let left = self.left.replace(MAX_SCHEMA);
        let built = build();
        self.left.set(left);
        built
    }

    /// Runs `intersect` with a refusal that tells the author what to change:
    /// references and unions that name one another several times expand
    /// exponentially.
    pub fn intersecting<T>(&self, intersect: impl FnOnce() -> Result<T>) -> Result<T> {
        self.refusal.set(INTERSECTION_REFUSAL);
        let result = intersect();
        self.refusal.set(REFUSAL);
        result
    }

    /// For looking up keywords in, or going once over the members of, an
    /// object or the items of an array.
    pub fn search(&self, value: &Value) -> Result<()> {
        self.search_size(json::size(value))
    }

    pub fn search_size(&self, size: usize) -> Result<()> {
        self.charge(SEARCH + MEMBER * size as u64)
    }

    /// For copying `value`, or for reading all of it.
    pub fn copy(&self, value: &Value) -> Result<()> {
        self.charge(COPY + json::text(value).len() as u64)?;
        json::items(value).iter().try_for_each(|item| self.copy(item))?;
        json::members(value).iter().try_for_each(|(key, item)| self.copy_member(key, item))
    }

    fn copy_member(&self, key: &str, value: &Value) -> Result<()> {
        self.charge(key.len() as u64)?;
        self.copy(value)
    }

    /// For looking up the names listed in `used` among the members of
    /// `object`.
    pub fn names(&self, object: &Value, used: &Value) -> Result<()> {
        self.search(object)?;
        self.copy(used)
    }

    /// The members of `schema` that `keep` admits, as a new object.
    pub fn filtered(&self, schema: &Value, keep: impl Fn(&str) -> bool) -> Result<Value> {
        self.search(schema)?;
        for (key, value) in json::members(schema) {
            if keep(key) {
                self.copy_member(key, value)?;
            }
        }
        json::filtered(schema, keep)
    }

    pub fn without(&self, schema: &Value, keys: &[&str]) -> Result<Value> {
        self.filtered(schema, |key| !keys.contains(&key))
    }

    /// JSON equality: numbers by value, objects in any member order.
    pub fn equal(&self, a: &Value, b: &Value) -> Result<bool> {
        self.charge(4 * SYMBOL + json::text(a).len() as u64)?;
        match (a, b) {
            (Value::Null, Value::Null) => Ok(true),
            (Value::Bool(a), Value::Bool(b)) => Ok(a == b),
            (Value::Number(a), Value::Number(b)) => Ok(a.value() == b.value()),
            (Value::String(a), Value::String(b)) => Ok(a == b),
            (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
                for (a, b) in a.iter().zip(b) {
                    if !self.equal(a, b)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Value::Object(a), Value::Object(b)) if a.len() == b.len() => {
                for (key, value) in a.members() {
                    self.charge(MEMBER + SYMBOL * b.len() as u64)?;
                    let Some(other) = b.get(key) else { return Ok(false) };
                    if !self.equal(value, other)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Whether one of `items` equals `value`, asking `equal(item, value)`.
    pub fn any_equal(&self, items: &[Value], value: &Value) -> Result<bool> {
        for item in items {
            if self.equal(item, value)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether `value` equals one of `items`, asking `equal(value, item)`.
    pub fn equals_any(&self, value: &Value, items: &[Value]) -> Result<bool> {
        for item in items {
            if self.equal(value, item)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Failure;
    use gufo_json::{Limits, parse_value};

    fn parse(text: &str) -> Value {
        parse_value(text.as_bytes(), Limits::NONE).unwrap()
    }

    #[test]
    fn equality_ignores_member_order_and_spelling() {
        let equal = |a, b| Work::default().equal(&parse(a), &parse(b)).unwrap();
        assert!(equal(r#"{"a":1,"b":[1e2]}"#, r#"{"b":[100],"a":1.0}"#));
        assert!(!equal(r#"{"a":1}"#, r#"{"a":1,"b":2}"#));
        assert!(!equal("[1]", r#"["1"]"#));
        assert!(!equal("null", "false"));
    }

    #[test]
    fn nothing_is_left_after_a_refusal() {
        let work = Work::new(10);
        work.charge(4).unwrap();
        assert_eq!(work.used(), 4);
        let refused = work.intersecting(|| work.charge(7));
        assert_eq!(refused, invalid(INTERSECTION_REFUSAL));
        assert_eq!(work.used(), 10);
        assert_eq!(work.charge(1), invalid(REFUSAL));
    }

    #[test]
    fn a_fixed_price_is_all_a_build_takes() {
        let work = Work::new(10);
        work.at_price(4, || work.charge(1000)).unwrap();
        assert_eq!(work.used(), 4);
        // Nor does a build that fails leave its own budget behind.
        let failed = work.at_price(4, || work.charge(1000).and(Err::<(), _>(Failure::Stopped)));
        assert_eq!((failed, work.used()), (Err(Failure::Stopped), 8));
        let refused = work.at_price(3, || -> Result<()> { panic!("built without its price") });
        assert_eq!((refused, work.used()), (invalid(REFUSAL), 10));
    }
}
