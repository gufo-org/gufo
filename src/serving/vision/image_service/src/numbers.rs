//! Numbers as the log has always shown them.

/// As C's `%g`: six significant digits, trailing zeros dropped.
pub fn general(value: f64) -> String {
    if !value.is_finite() {
        let name = if value.is_nan() { "nan" } else { "inf" };
        return format!("{}{name}", if value.is_sign_negative() { "-" } else { "" });
    }
    let rounded = format!("{value:.5e}");
    let Some((digits, exponent)) = scientific(&rounded) else { return rounded };
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        return trim(&format!("{value:.decimals$}")).to_owned();
    }
    format!("{}e{exponent:+03}", trim(digits))
}

/// The shortest text that reads back as `value`, as C++'s `std::to_chars`
/// writes it: the shorter of the fixed and the scientific form, and the fixed
/// one when both are as long.
pub fn shortest(value: f32) -> String {
    let short = format!("{value:e}");
    let Some((digits, exponent)) = scientific(&short) else { return general(f64::from(value)) };
    let scientific = format!("{digits}e{exponent:+03}");
    // An integer shows all its digits, not only the ones that identify it.
    let fixed = if value.fract() == 0.0 { format!("{value:.0}") } else { value.to_string() };
    if fixed.len() <= scientific.len() { fixed } else { scientific }
}

/// The digits and the exponent of Rust's scientific form; `None` for a value
/// that is not finite.
fn scientific(text: &str) -> Option<(&str, i32)> {
    let (digits, exponent) = text.split_once('e')?;
    Some((digits, exponent.parse().ok()?))
}

fn trim(decimal: &str) -> &str {
    if decimal.contains('.') {
        decimal.trim_end_matches('0').trim_end_matches('.')
    } else {
        decimal
    }
}

#[cfg(test)]
mod tests {
    use super::{general, shortest};

    // Expected texts from glibc's printf and libstdc++'s to_chars.
    #[test]
    fn general_matches_printf() {
        for (value, text) in [
            (0.0, "0"),
            (-0.0, "-0"),
            (0.1 + 0.2, "0.3"),
            (0.0001, "0.0001"),
            (0.000_099_999_99, "0.0001"),
            (0.000_01, "1e-05"),
            (999_999.4, "999999"),
            (999_999.5, "1e+06"),
            (123_456.7, "123457"),
            (1_234_567.0, "1.23457e+06"),
            (100_000.0, "100000"),
            (-3.25, "-3.25"),
            (1e100, "1e+100"),
            (5e-324, "4.94066e-324"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
        ] {
            assert_eq!(general(value), text);
        }
    }

    #[test]
    fn shortest_matches_to_chars() {
        for (value, text) in [
            (0.0, "0"),
            (1.0, "1"),
            (100.0, "100"),
            (4.5, "4.5"),
            (1.0 / 3.0, "0.33333334"),
            (0.001, "0.001"),
            (0.0001, "1e-04"),
            (0.00012, "0.00012"),
            (0.000_012, "1.2e-05"),
            (100_000.0, "1e+05"),
            (120_000.0, "120000"),
            (16_777_216.0, "16777216"),
            (17_179_869_184.0, "17179869184"),
            (-2.5, "-2.5"),
            (f32::INFINITY, "inf"),
        ] {
            assert_eq!(shortest(value), text);
        }
    }
}
