//! What the C and C++ runtimes did to text: the number format of their
//! streams, and text mode, which reads and writes CRLF line ends on Windows.

use std::borrow::Cow;

use crate::dispatch::{error, print};

fn crlf_to_lf(input: Vec<u8>) -> Vec<u8> {
    let mut output = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if input[index] == b'\r' && input.get(index + 1) == Some(&b'\n') {
            index += 1;
        }
        output.push(input[index]);
        index += 1;
    }
    output
}

/// What a text-mode `ifstream` reads from `input` on Windows: Ctrl-Z ends it.
pub(crate) fn crt_text_input(input: Vec<u8>) -> Vec<u8> {
    let end = input.iter().position(|&byte| byte == 0x1A).unwrap_or(input.len());
    crlf_to_lf(input[..end].to_vec())
}

/// Strips `getline`'s newline and, in CRT text mode, handles CRLF and Ctrl-Z.
/// The return value is false when Ctrl-Z ends the input after this line.
pub(crate) fn normalize_line(line: &mut Vec<u8>, crt: bool) -> bool {
    if crt && let Some(end) = line.iter().position(|&byte| byte == 0x1A) {
        line.truncate(end);
        return false;
    }
    if line.last() == Some(&b'\n') {
        line.pop();
        if crt && line.last() == Some(&b'\r') {
            line.pop();
        }
    }
    true
}

/// `value` as `std::cout` and `printf("%g")` write it: six significant digits.
pub(crate) fn general(value: f64) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "nan"
        } else if value < 0.0 {
            "-inf"
        } else {
            "inf"
        }
        .into();
    }
    if value == 0.0 {
        return "0".to_owned();
    }
    let scientific = format!("{:.5e}", value);
    let (mantissa, exponent) = scientific.split_once('e').expect("scientific float");
    let exponent: i32 = exponent.parse().expect("float exponent");
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut output = String::new();
    if negative {
        output.push('-');
    }
    if !(-4..6).contains(&exponent) {
        output.push(digits.as_bytes()[0] as char);
        let fraction = digits[1..].trim_end_matches('0');
        if !fraction.is_empty() {
            output.push('.');
            output.push_str(fraction);
        }
        output.push('e');
        output.push(if exponent < 0 { '-' } else { '+' });
        output.push_str(&format!("{:02}", exponent.abs()));
        return output;
    }
    let decimal = exponent + 1;
    if decimal <= 0 {
        output.push_str("0.");
        output.push_str(&"0".repeat((-decimal) as usize));
        output.push_str(&digits);
    } else if decimal as usize >= digits.len() {
        output.push_str(&digits);
        output.push_str(&"0".repeat(decimal as usize - digits.len()));
    } else {
        let split = decimal as usize;
        output.push_str(&digits[..split]);
        output.push('.');
        output.push_str(&digits[split..]);
    }
    if output.contains('.') {
        while output.ends_with('0') {
            output.pop();
        }
        if output.ends_with('.') {
            output.pop();
        }
    }
    output
}

fn crt_text_output(text: &[u8]) -> Vec<u8> {
    // Text-mode writes expand LF to CRLF; only reads stop at Ctrl-Z.
    let mut output = Vec::with_capacity(text.len() + text.len() / 8);
    for &byte in text {
        if byte == b'\n' {
            output.push(b'\r');
        }
        output.push(byte);
    }
    output
}

/// `text` as `std::cout` and `std::cerr` write it: with CRLF on Windows.
pub(crate) fn text_output(text: &[u8]) -> Cow<'_, [u8]> {
    if cfg!(windows) && text.contains(&b'\n') {
        Cow::Owned(crt_text_output(text))
    } else {
        Cow::Borrowed(text)
    }
}

/// `std::cout << text << std::flush`.
pub(crate) fn print_text(text: &[u8]) {
    print(&text_output(text));
}

/// `std::cerr` with the `parts`, written at once.
pub(crate) fn error_text(parts: &[&[u8]]) {
    error(&[&text_output(&parts.concat())]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_mode_translates_newlines_and_keeps_ctrl_z() {
        assert_eq!(crt_text_output(b"one\ntwo\x1akept"), b"one\r\ntwo\x1akept");
        assert_eq!(crt_text_output(b"one\r\n"), b"one\r\r\n");
        let expected: &[u8] = if cfg!(windows) { b"a\r\nb" } else { b"a\nb" };
        assert_eq!(*text_output(b"a\nb"), *expected);
    }

    #[test]
    fn numbers_have_six_significant_digits() {
        for (value, expected) in [
            (0.0, "0"),
            (30.0, "30"),
            (3_333.333_333, "3333.33"),
            (26_666.666_7, "26666.7"),
            (999_999.5, "1e+06"),
            (123_456_789.0, "1.23457e+08"),
            (1e-4, "0.0001"),
            (1.234_567e-5, "1.23457e-05"),
            (1.000_005, "1.00001"),
            (2.5, "2.5"),
            (-0.5, "-0.5"),
            (f64::INFINITY, "inf"),
            (f64::NAN, "nan"),
        ] {
            assert_eq!(general(value), expected);
        }
    }
}
