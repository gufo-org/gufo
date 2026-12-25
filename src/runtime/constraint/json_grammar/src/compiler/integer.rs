//! Integers between two bounds, as rules over their digits.

use gufo_json::Value;

use super::{Compiler, byte};
use crate::error::{Result, empty, invalid};
use crate::json;
use crate::lexeme::MAX_NUMBER_DIGITS;

#[derive(Debug, Clone, PartialEq)]
struct Bound {
    negative: bool,
    digits: Vec<u8>,
}

fn increment(digits: &mut Vec<u8>) {
    for digit in digits.iter_mut().rev() {
        if *digit != b'9' {
            *digit += 1;
            return;
        }
        *digit = b'0';
    }
    digits.insert(0, b'1');
}

/// Of a positive number.
fn decrement(digits: &mut Vec<u8>) {
    for digit in digits.iter_mut().rev() {
        if *digit != b'0' {
            *digit -= 1;
            break;
        }
        *digit = b'9';
    }
    if digits.len() > 1 && digits[0] == b'0' {
        digits.remove(0);
    }
}

impl Bound {
    /// The integer `value`, or the next one inwards where it is `excluded`.
    fn new(value: f64, excluded: bool, lower: bool) -> Self {
        // JSON stores finite doubles. Fixed notation gives the exact integer
        // even outside of the integer types.
        let mut bound =
            Self { negative: value < 0.0, digits: format!("{:.0}", value.abs()).into_bytes() };
        if !excluded {
            return bound;
        }
        if bound.digits == b"0" {
            return Self { negative: !lower, digits: b"1".to_vec() };
        }
        if lower == bound.negative {
            decrement(&mut bound.digits);
            bound.negative = bound.digits != b"0" && bound.negative;
        } else {
            increment(&mut bound.digits);
        }
        bound
    }

    fn exceeds(&self, other: &Self) -> bool {
        let magnitude = |bound: &Self| (bound.digits.len(), bound.digits.clone());
        match (self.negative, other.negative) {
            (false, true) => true,
            (true, false) => false,
            (false, false) => magnitude(self) > magnitude(other),
            (true, true) => magnitude(self) < magnitude(other),
        }
    }
}

impl Compiler<'_> {
    pub(super) fn integer(&self, schema: &Value) -> Result<u32> {
        let (mut minimum, mut maximum) = (None::<f64>, None::<f64>);
        for key in ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"] {
            let Some(value) = schema.get(key) else { continue };
            let number = json::double(value);
            if !json::is_number(value) || !number.is_finite() {
                return invalid(format!("{key} must be finite"));
            }
            if key.ends_with("inimum") {
                let number = number.ceil();
                minimum = Some(minimum.map_or(number, |known| known.max(number)));
            } else {
                let number = number.floor();
                maximum = Some(maximum.map_or(number, |known| known.min(number)));
            }
        }
        if minimum.is_none() && maximum.is_none() {
            return Ok(self.base.integer);
        }
        let bound = |value: Option<f64>, exclusive: &str, lower: bool| {
            value.map(|value| {
                let excluded =
                    schema.get(exclusive).is_some_and(|known| json::double(known) == value);
                Bound::new(value, excluded, lower)
            })
        };
        let low = bound(minimum, "exclusiveMinimum", true);
        let high = bound(maximum, "exclusiveMaximum", false);
        if let (Some(low), Some(high)) = (&low, &high)
            && low.exceeds(high)
        {
            return empty("numeric bounds describe an empty interval");
        }
        let negative = |bound: &Option<Bound>| bound.as_ref().is_some_and(|b| b.negative);
        let digits = |bound: &Option<Bound>| bound.as_ref().map(|b| b.digits.clone());
        let mut choices = Vec::new();
        if !negative(&high) {
            let first = if negative(&low) { None } else { digits(&low) };
            let first = first.unwrap_or_else(|| b"0".to_vec());
            choices.push(self.unsigned_interval(&first, digits(&high))?);
        }
        if low.is_none() || negative(&low) {
            let first = if negative(&high) { digits(&high) } else { None };
            let first = first.unwrap_or_else(|| b"1".to_vec());
            let interval = self.unsigned_interval(&first, digits(&low))?;
            choices.push(self.rules.seq(vec![byte(b'-'), interval])?);
        }
        if low.as_ref().is_none_or(|low| low.negative || low.digits == b"0") && !negative(&high) {
            choices.push(self.rules.literal("-0")?);
        }
        self.rules.alt(&choices)
    }

    fn unsigned_interval(&self, low: &[u8], high: Option<Vec<u8>>) -> Result<u32> {
        // An open end stops at llama.cpp's 16 digits, or at the bound's length.
        let high = high.unwrap_or_else(|| vec![b'9'; low.len().max(MAX_NUMBER_DIGITS)]);
        let mut choices = Vec::new();
        for length in low.len()..=high.len() {
            let first = if length == low.len() {
                low.to_vec()
            } else {
                let mut first = vec![b'0'; length];
                first[0] = b'1';
                first
            };
            let last = if length == high.len() { high.clone() } else { vec![b'9'; length] };
            if first <= last {
                choices.push(self.digits_between(&first, &last)?);
            }
        }
        if choices.is_empty() {
            return empty("numeric bounds describe an empty interval");
        }
        self.rules.alt(&choices)
    }

    /// Numbers of one length, by shared digit prefixes: the rules grow with
    /// the digits, not with the integers between the bounds.
    fn digits_between(&self, low: &[u8], high: &[u8]) -> Result<u32> {
        let r = &self.rules;
        let ([first, low_rest @ ..], [last, high_rest @ ..]) = (low, high) else {
            return r.seq(vec![]);
        };
        if low.iter().all(|&digit| digit == b'0') && high.iter().all(|&digit| digit == b'9') {
            return r.seq(vec![r.range(b'0', b'9')?; low.len()]);
        }
        if first == last {
            return r.seq(vec![byte(*first), self.digits_between(low_rest, high_rest)?]);
        }
        let zeros = vec![b'0'; low_rest.len()];
        let nines = vec![b'9'; low_rest.len()];
        let mut choices = vec![r.seq(vec![byte(*first), self.digits_between(low_rest, &nines)?])?];
        if first + 1 < *last {
            let mut middle = vec![r.range(first + 1, last - 1)?];
            middle.resize(low.len(), r.range(b'0', b'9')?);
            choices.push(r.seq(middle)?);
        }
        choices.push(r.seq(vec![byte(*last), self.digits_between(&zeros, high_rest)?])?);
        r.alt(&choices)
    }
}
