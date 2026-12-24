//! `std::stod`, which reads the numbers that forms send as text.

/// Why `std::stod` throws, or its callers refuse what it read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotANumber;

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

fn digits(text: &[u8], is_digit: fn(&u8) -> bool) -> usize {
    text.iter().take_while(|byte| is_digit(byte)).count()
}

/// The length of an exponent at the start of `text`, or 0 without one.
fn exponent(text: &[u8], mark: u8) -> usize {
    if !text.first().is_some_and(|byte| byte.eq_ignore_ascii_case(&mark)) {
        return 0;
    }
    let sign = usize::from(matches!(text.get(1), Some(b'+' | b'-')));
    match digits(&text[1 + sign..], u8::is_ascii_digit) {
        0 => 0,
        count => 1 + sign + count,
    }
}

/// The length of the mantissa at the start of `text`, or 0 without a digit.
fn mantissa(text: &[u8], is_digit: fn(&u8) -> bool) -> usize {
    let whole = digits(text, is_digit);
    let part = match text.get(whole) {
        Some(b'.') => 1 + digits(&text[whole + 1..], is_digit),
        _ => 0,
    };
    if whole + part.saturating_sub(1) == 0 { 0 } else { whole + part }
}

/// A finite decimal or hexadecimal value that lost no range.
fn in_range(value: f64, zero: bool) -> Result<f64, NotANumber> {
    let fits = value.is_finite() && (zero || value.abs() >= f64::MIN_POSITIVE);
    if fits { Ok(value) } else { Err(NotANumber) }
}

fn decimal(text: &[u8]) -> Result<f64, NotANumber> {
    let len = mantissa(text, u8::is_ascii_digit);
    if len == 0 || len + exponent(&text[len..], b'e') != text.len() {
        return Err(NotANumber);
    }
    let value = std::str::from_utf8(text).ok().and_then(|text| text.parse().ok());
    let zero = !text[..len].iter().any(|byte| matches!(byte, b'1'..=b'9'));
    in_range(value.ok_or(NotANumber)?, zero)
}

/// What follows `0x`.
fn hexadecimal(text: &[u8]) -> Result<f64, NotANumber> {
    let len = mantissa(text, u8::is_ascii_hexdigit);
    let tail = exponent(&text[len..], b'p');
    if len == 0 || len + tail != text.len() {
        return Err(NotANumber);
    }
    // 60 bits and whether any bit after them is set round as the whole does.
    let (mut bits, mut lost, mut shift, mut point) = (0u64, false, 0i64, false);
    for &byte in &text[..len] {
        let Some(digit) = char::from(byte).to_digit(16) else {
            point = true;
            continue;
        };
        if bits >> 56 == 0 {
            bits = bits << 4 | u64::from(digit);
            shift -= if point { 4 } else { 0 };
        } else {
            lost |= digit != 0;
            shift += if point { 0 } else { 4 };
        }
    }
    if tail > 0 {
        let text = std::str::from_utf8(&text[len + 1..]).map_err(|_| NotANumber)?;
        // Too long for an integer is out of any range.
        let limit = if text.starts_with('-') { -1 << 40 } else { 1 << 40 };
        shift = shift.saturating_add(text.parse().unwrap_or(limit));
    }
    #[allow(clippy::cast_precision_loss)]
    let mut value = (bits | u64::from(lost)) as f64;
    if bits == 0 {
        return Ok(0.0);
    }
    // Every step is exact until the value leaves the range.
    let mut shift = i32::try_from(shift.clamp(-5000, 5000)).unwrap_or(0);
    while shift != 0 && value.is_finite() && value >= f64::MIN_POSITIVE {
        let step = shift.clamp(-1000, 1000);
        value *= 2f64.powi(step);
        shift -= step;
    }
    in_range(value, false)
}

/// The number that is all of `text`: optional white space, a sign, and a
/// decimal or hexadecimal number, `inf` or `nan` as C writes them.
pub fn stod(text: &[u8]) -> Result<f64, NotANumber> {
    let text = &text[text.iter().take_while(|&&byte| is_space(byte)).count()..];
    let (negative, text) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, text),
    };
    let value = if text.eq_ignore_ascii_case(b"inf") || text.eq_ignore_ascii_case(b"infinity") {
        f64::INFINITY
    } else if text.eq_ignore_ascii_case(b"nan") || is_nan_with_text(text) {
        f64::NAN
    } else if let [b'0', b'x' | b'X', rest @ ..] = text {
        hexadecimal(rest)?
    } else {
        decimal(text)?
    };
    Ok(if negative { -value } else { value })
}

/// `nan(...)` with letters, digits and underscores.
fn is_nan_with_text(text: &[u8]) -> bool {
    let Some((name, rest)) = text.split_at_checked(4) else { return false };
    let inner = rest.strip_suffix(b")");
    name.eq_ignore_ascii_case(b"nan(")
        && inner.is_some_and(|inner| {
            inner.iter().all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::ffi::{CString, c_char, c_int};

    #[allow(unsafe_code)]
    unsafe extern "C" {
        fn strtod(text: *const c_char, end: *mut *mut c_char) -> f64;
        fn __errno_location() -> *mut c_int;
    }

    /// As `std::stod` followed by the check that it read everything.
    #[allow(unsafe_code)]
    fn reference(text: &str) -> Result<f64, NotANumber> {
        const ERANGE: c_int = 34;
        let owned = CString::new(text).unwrap();
        let mut end = std::ptr::null_mut();
        // SAFETY: `owned` ends with NUL, and `end` stays within it.
        let (value, read, error) = unsafe {
            *__errno_location() = 0;
            let value = strtod(owned.as_ptr(), &raw mut end);
            (value, end.offset_from(owned.as_ptr()), *__errno_location())
        };
        let whole = read > 0 && read.unsigned_abs() == text.len();
        if whole && error != ERANGE { Ok(value) } else { Err(NotANumber) }
    }

    fn check(text: &str) {
        let (ours, theirs) = (stod(text.as_bytes()), reference(text));
        assert_eq!(ours.map(f64::to_bits).is_ok(), theirs.is_ok(), "{text:?}");
        if let (Ok(ours), Ok(theirs)) = (ours, theirs) {
            let same = ours.to_bits() == theirs.to_bits() || ours.is_nan() && theirs.is_nan();
            assert!(same, "{text:?}: {ours:e} {theirs:e}");
        }
    }

    #[test]
    fn reads_what_the_c_library_reads() {
        for text in [
            "",
            " ",
            "1",
            " \t\n\x0b\x0c\r1",
            "1 ",
            "+1",
            "-1",
            "+-1",
            "--1",
            "1.5",
            ".5",
            "5.",
            ".",
            "-.",
            "1e5",
            "1E+5",
            "1e-5",
            "1e",
            "1e+",
            "e5",
            ".e5",
            "1.e5",
            "1_0",
            "1,5",
            "12x",
            "inf",
            "-INF",
            "infinity",
            "Infinit",
            "nan",
            "NaN",
            "nan()",
            "nan(1_a)",
            "nan(-)",
            "nan(",
            "1e308",
            "1e309",
            "-1e309",
            "1e-307",
            "1e-309",
            "1e-400",
            "0e-999999999999",
            "0.0",
            "-0",
            "0x",
            "0x.",
            "0x10",
            "0X1F",
            "0x1.8",
            "0x.8p1",
            "0x1p",
            "0x1p+",
            "0x1p-3",
            "0x1P1023",
            "0x1p1024",
            "0x1p-1022",
            "0x1p-1080",
            "0x0p99999999999999999999",
            "0x1p99999999999999999999",
            "0x1p-99999999999999999999",
            "0xg",
            "x10",
            "00012",
            "0x1fffffffffffff8",
            "0x1fffffffffffff81",
            "0x20000000000001000000000",
            "0x20000000000001000000001",
            "0x0.00000000000000000000001p90",
            "0x1.fffffffffffff8p1023",
            "0x1.fffffffffffff7p1023",
            "9007199254740993",
            "é",
        ] {
            check(text);
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let alphabet = b"0123456789.eE+-xXpPaAfF 0011..";
        for _ in 0..400_000 {
            let mut text = String::new();
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut pick = seed;
            if pick & 1 == 0 {
                text.push_str("0x");
            }
            pick >>= 1;
            for _ in 0..pick % 10 {
                pick /= 11;
                text.push(char::from(alphabet[(pick % 30) as usize]));
            }
            check(&text);
        }
    }
}
