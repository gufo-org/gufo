//! Numbers as `printf` writes them, which FFmpeg arguments and messages use.

/// `%.6g`.
pub fn general(value: f64) -> String {
    const DIGITS: i32 = 6;
    if value == 0.0 || !value.is_finite() {
        return value.to_string();
    }
    let scientific = format!("{:.*e}", DIGITS as usize - 1, value);
    // Always "<digits>e<exponent>" for a finite number.
    let (digits, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trimmed = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => text.to_owned(),
    };
    if (-4..DIGITS).contains(&exponent) {
        // At least 0: the exponent is below DIGITS.
        let decimals = usize::try_from(DIGITS - 1 - exponent).unwrap_or(0);
        return trimmed(&format!("{value:.decimals$}"));
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{}e{sign}{:02}", trimmed(digits), exponent.unsigned_abs())
}

/// `%f`, as `std::to_string` writes a double.
pub fn fixed(value: f64) -> String {
    format!("{value:.6}")
}

/// `std::from_chars` of a whole text, or 0 for a text that is no number or is
/// out of range.
pub fn parse(text: &str) -> f64 {
    // Rust reads a plus sign, and an overflow as infinity.
    let digits = text.strip_prefix('-').unwrap_or(text);
    match text.parse::<f64>() {
        Ok(_) if text.starts_with('+') => 0.0,
        Ok(value) if value.is_infinite() && digits.starts_with(|c: char| c != 'i' && c != 'I') => {
            0.0
        }
        Ok(value) => value,
        Err(_) => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::{fixed, general, parse};

    #[test]
    fn writes_as_printf() {
        for (value, text) in [
            (0.0, "0"),
            (25.0, "25"),
            (30000.0 / 1001.0, "29.97"),
            (59.94005994, "59.9401"),
            (1.0 / 3.0, "0.333333"),
            (0.1, "0.1"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (100_000.0, "100000"),
            (999_999.5, "1e+06"),
            (999_999.4, "999999"),
            (1_234_567.0, "1.23457e+06"),
            (-2.5, "-2.5"),
            (1e100, "1e+100"),
        ] {
            assert_eq!(general(value), text);
        }
        assert_eq!(fixed(30000.0 / 1001.0), "29.970030");
        assert_eq!(fixed(1e6), "1000000.000000");
    }

    #[test]
    fn reads_whole_numbers_only() {
        for (text, value) in [
            ("25", 25.0),
            ("-5", -5.0),
            ("1e1", 10.0),
            ("0.5", 0.5),
            (".5", 0.5),
            ("5.", 5.0),
            ("inf", f64::INFINITY),
            ("-inf", f64::NEG_INFINITY),
        ] {
            assert_eq!(parse(text), value, "{text}");
        }
        for text in ["", "x", "25x", " 25", "25 ", "+25", "0x10", "1e999", "-1e999", "1_0", "-"] {
            assert_eq!(parse(text), 0.0, "{text}");
        }
        assert!(parse("nan").is_nan());
    }
}
