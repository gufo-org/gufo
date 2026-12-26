//! Reading a `float` option as the C++ command lines did: `std::stof` for
//! most options, `std::from_chars` for the scale of `--lora-default`. Both
//! must read the whole text.

use std::cmp::Ordering;

/// `std::stof` over the whole text: leading white space, a sign, decimal or
/// hexadecimal digits, `inf` and `nan`. `None` for anything else and where
/// `strtof` reports a range error: overflow, or a tiny value that is not
/// exact. A NaN's payload is not kept.
pub(crate) fn stof(text: &[u8]) -> Option<f32> {
    let start = text
        .iter()
        .position(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r'))
        .unwrap_or(text.len());
    let (negative, digits) = match &text[start..] {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        rest => (false, rest),
    };
    let value = match digits {
        [b'0', b'x' | b'X', rest @ ..] => hexadecimal(rest)?,
        _ => match special(digits) {
            Some(value) => value,
            None => {
                let decimal = Decimal::read(digits)?;
                let value = decimal.value?;
                if value.is_infinite() || decimal.underflows(value) {
                    return None;
                }
                value
            }
        },
    };
    Some(if negative { -value } else { value })
}

/// `std::from_chars` over the whole text: no white space, no `+`, no
/// hexadecimal digits. `None` where it reports a range error: overflow, or a
/// value other than zero that rounds to zero.
pub(crate) fn from_chars(text: &[u8]) -> Option<f32> {
    let (negative, digits) = match text {
        [b'-', rest @ ..] => (true, rest),
        rest => (false, rest),
    };
    let value = match special(digits) {
        Some(value) => value,
        None => {
            let decimal = Decimal::read(digits)?;
            let value = decimal.value?;
            if value.is_infinite() || (value == 0.0 && !decimal.digits.is_empty()) {
                return None;
            }
            value
        }
    };
    Some(if negative { -value } else { value })
}

/// `inf`, `infinity`, `nan` and `nan(...)` in any case.
fn special(text: &[u8]) -> Option<f32> {
    if text.eq_ignore_ascii_case(b"inf") || text.eq_ignore_ascii_case(b"infinity") {
        return Some(f32::INFINITY);
    }
    let (name, payload) = text.split_at_checked(3)?;
    if !name.eq_ignore_ascii_case(b"nan") {
        return None;
    }
    let plain = |byte: &u8| byte.is_ascii_alphanumeric() || *byte == b'_';
    match payload {
        [] => Some(f32::NAN),
        [b'(', inner @ .., b')'] if inner.iter().all(plain) => Some(f32::NAN),
        _ => None,
    }
}

/// An unsigned decimal number: `0.d1d2d3... * 10^exponent`.
struct Decimal {
    /// Without leading and trailing zeros; empty for zero.
    digits: Vec<u8>,
    exponent: i64,
    /// The nearest `float`, ties to even.
    value: Option<f32>,
}

impl Decimal {
    fn read(text: &[u8]) -> Option<Self> {
        let (mantissa, exponent) = match text.iter().position(|byte| matches!(byte, b'e' | b'E')) {
            Some(at) => (&text[..at], exponent(&text[at + 1..])?),
            None => (text, 0),
        };
        let (whole, fraction) = split_point(mantissa);
        if whole.len() + fraction.len() == 0
            || !whole.iter().chain(fraction).all(u8::is_ascii_digit)
        {
            return None;
        }
        let all: Vec<u8> = whole.iter().chain(fraction).copied().collect();
        let first = all.iter().position(|&digit| digit != b'0').unwrap_or(all.len());
        let end = all.iter().rposition(|&digit| digit != b'0').map_or(first, |last| last + 1);
        Some(Self {
            digits: all[first..end].to_vec(),
            exponent: exponent.saturating_add(whole.len() as i64 - first as i64),
            value: std::str::from_utf8(text).ok()?.parse().ok(),
        })
    }

    /// Whether `strtof` reports that the number, read as `value`, is too
    /// small: tiny after rounding to 24 bits with any exponent, and not exact.
    fn underflows(&self, value: f32) -> bool {
        if self.digits.is_empty() || value > f32::MIN_POSITIVE {
            return false;
        }
        if value == f32::MIN_POSITIVE {
            // Halfway between the smallest normal value and the 24-bit value
            // below it; the tie rounds to even, up.
            let halfway = f64::from(f32::MIN_POSITIVE) - 2f64.powi(-151);
            return self.compare(halfway) == Ordering::Less;
        }
        self.compare(f64::from(value)) != Ordering::Equal
    }

    /// Compares the exact values.
    fn compare(&self, other: f64) -> Ordering {
        if other == 0.0 {
            return if self.digits.is_empty() { Ordering::Equal } else { Ordering::Greater };
        }
        // More digits than a multiple of 2^-151 has, so this is exact.
        let text = format!("{other:.200e}");
        let other = Self::read(text.as_bytes()).expect("a formatted number");
        self.exponent.cmp(&other.exponent).then_with(|| self.digits.cmp(&other.digits))
    }
}

/// The digits before and after the first point.
fn split_point(text: &[u8]) -> (&[u8], &[u8]) {
    match text.iter().position(|&byte| byte == b'.') {
        Some(at) => (&text[..at], &text[at + 1..]),
        None => (text, &[]),
    }
}

/// A signed decimal exponent, which stops growing far beyond any `float`.
fn exponent(text: &[u8]) -> Option<i64> {
    const LIMIT: i64 = 1 << 40;
    let (negative, digits) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        rest => (false, rest),
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let value =
        digits.iter().fold(0i64, |value, digit| (value * 10 + i64::from(digit - b'0')).min(LIMIT));
    Some(if negative { -value } else { value })
}

/// The number after `0x`; `None` also for a range error.
fn hexadecimal(text: &[u8]) -> Option<f32> {
    let (mantissa, mut power) = match text.iter().position(|byte| matches!(byte, b'p' | b'P')) {
        Some(at) => (&text[..at], exponent(&text[at + 1..])?),
        None => (text, 0),
    };
    let (whole, fraction) = split_point(mantissa);
    if whole.len() + fraction.len() == 0 {
        return None;
    }
    // The first 60 bits or so, and whether anything other than zero follows.
    let (mut bits, mut rest) = (0u64, false);
    for (index, &digit) in whole.iter().chain(fraction).enumerate() {
        let digit = u64::from(char::from(digit).to_digit(16)?);
        let after_point = index >= whole.len();
        if bits >> 59 == 0 {
            bits = bits << 4 | digit;
            power -= if after_point { 4 } else { 0 };
        } else {
            rest |= digit != 0;
            power += if after_point { 0 } else { 4 };
        }
    }
    if bits == 0 {
        return Some(0.0);
    }
    // value = bits * 2^power; the highest bit has the weight 2^top.
    let top = power + 63 - i64::from(bits.leading_zeros());
    if top > 127 {
        return None;
    }
    // `bits` in units of 2^unit, ties to even, and whether it was exact.
    let round = |unit: i64| {
        let shift = unit - power;
        if shift <= 0 {
            // At most 24 bits remain in use.
            return (bits << -shift, !rest);
        }
        if shift > 64 {
            return (0, false);
        }
        let wide = u128::from(bits);
        let (kept, lost) = ((wide >> shift) as u64, wide & ((1u128 << shift) - 1));
        let half = 1u128 << (shift - 1);
        let up = lost > half || (lost == half && (rest || kept & 1 == 1));
        (kept + u64::from(up), lost == 0 && !rest)
    };
    let (rounded, exact) = round((top - 23).max(-149));
    if top < -126 && !exact {
        // Tiny, unless 24 bits with any exponent round up to 2^-126.
        let (free, _) = round(top - 23);
        if top < -127 || free < 1 << 24 {
            return None;
        }
    }
    let value = rounded as f64 * 2f64.powi((top - 23).max(-149) as i32);
    let value = value as f32;
    value.is_finite().then_some(value)
}

#[cfg(test)]
#[path = "float_tests.rs"]
mod tests;
