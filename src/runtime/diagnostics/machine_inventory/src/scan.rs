//! Reading the kernel's text files: lines, fields and numbers. A number that
//! does not parse is absent or 0, as each caller says, and never an error.

const BLANK: &[u8] = b" \t\r\n";

/// `text` without spaces, tabs and line ends around it.
pub(crate) fn trim(text: &[u8]) -> &[u8] {
    let Some(start) = text.iter().position(|byte| !BLANK.contains(byte)) else {
        return b"";
    };
    let end = text.iter().rposition(|byte| !BLANK.contains(byte)).unwrap_or(start);
    &text[start..=end]
}

pub(crate) fn lines(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    text.split(|&byte| byte == b'\n')
}

/// The trimmed key and value of a `key : value` line.
pub(crate) fn key_value(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let colon = line.iter().position(|&byte| byte == b':')?;
    Some((trim(&line[..colon]), trim(&line[colon + 1..])))
}

fn decimal(digits: &[u8]) -> Option<u64> {
    if digits.is_empty() {
        return None;
    }
    digits
        .iter()
        .try_fold(0u64, |value, digit| value.checked_mul(10)?.checked_add(u64::from(digit - b'0')))
}

fn leading_digits(text: &[u8]) -> &[u8] {
    let end = text.iter().position(|byte| !byte.is_ascii_digit()).unwrap_or(text.len());
    &text[..end]
}

/// The number `text` starts with; 0 without one or when it does not fit.
pub(crate) fn leading_u32(text: &[u8]) -> u32 {
    decimal(leading_digits(text)).and_then(|value| u32::try_from(value).ok()).unwrap_or(0)
}

/// `text` when all of it is a number.
pub(crate) fn whole_u64(text: &[u8]) -> Option<u64> {
    if leading_digits(text).len() == text.len() { decimal(text) } else { None }
}

/// Blank-separated fields, read one after another.
pub(crate) struct Fields<'a>(pub &'a [u8]);

impl<'a> Fields<'a> {
    fn skip_blank(&mut self) {
        // As C's isspace, which has a vertical tab beside ASCII whitespace.
        let blank = |byte: &u8| byte.is_ascii_whitespace() || *byte == 0x0b;
        let start = self.0.iter().position(|byte| !blank(byte)).unwrap_or(self.0.len());
        self.0 = &self.0[start..];
    }

    pub(crate) fn word(&mut self) -> Option<&'a [u8]> {
        self.skip_blank();
        let blank = |byte: &u8| byte.is_ascii_whitespace() || *byte == 0x0b;
        let end = self.0.iter().position(blank).unwrap_or(self.0.len());
        let (word, rest) = self.0.split_at(end);
        self.0 = rest;
        (!word.is_empty()).then_some(word)
    }

    /// The number at the start of the next field; what follows its digits is
    /// the next field. A minus sign wraps, as in C.
    pub(crate) fn number(&mut self) -> Option<u64> {
        self.skip_blank();
        let negative = self.0.first() == Some(&b'-');
        if negative || self.0.first() == Some(&b'+') {
            self.0 = &self.0[1..];
        }
        let digits = leading_digits(self.0);
        self.0 = &self.0[digits.len()..];
        let value = decimal(digits)?;
        Some(if negative { value.wrapping_neg() } else { value })
    }
}

/// A PCI address: domain, bus, device and function.
pub(crate) fn pci_slot(slot: &[u8]) -> Option<(u32, u32, u32, u32)> {
    let mut rest = slot;
    let mut part = |after: &[u8]| {
        rest = rest.strip_prefix(after)?;
        let end = rest.iter().position(|byte| !byte.is_ascii_hexdigit()).unwrap_or(rest.len());
        let (digits, tail) = rest.split_at(end);
        rest = tail;
        u32::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
    };
    Some((part(b"")?, part(b":")?, part(b":")?, part(b".")?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_end_where_their_digits_do() {
        assert_eq!(leading_u32(b"12abc"), 12);
        assert_eq!(leading_u32(b"4294967295"), u32::MAX);
        for text in [&b""[..], b"x", b" 1", b"+1", b"-1", b"4294967296"] {
            assert_eq!(leading_u32(text), 0);
        }
        assert_eq!(whole_u64(b"18446744073709551615"), Some(u64::MAX));
        for text in [&b""[..], b"max", b"1 ", b"1x", b"-1", b"18446744073709551616"] {
            assert_eq!(whole_u64(text), None);
        }
    }

    #[test]
    fn fields_are_read_in_turn() {
        let mut fields = Fields(b" key 12abc\x0b+5 -1 99999999999999999999 x");
        assert_eq!(fields.word(), Some(&b"key"[..]));
        assert_eq!(fields.number(), Some(12));
        assert_eq!(fields.word(), Some(&b"abc"[..]));
        assert_eq!(fields.number(), Some(5));
        assert_eq!(fields.number(), Some(u64::MAX));
        assert_eq!(fields.number(), None);
        assert_eq!(fields.number(), None);
        assert_eq!(Fields(b" \n").word(), None);
    }

    #[test]
    fn a_pci_slot_has_four_hexadecimal_parts() {
        assert_eq!(pci_slot(b"0000:c5:00.1"), Some((0, 0xc5, 0, 1)));
        assert_eq!(pci_slot(b"1:A:1f.0 "), Some((1, 10, 31, 0)));
        for slot in [&b""[..], b"c5", b"0000:c5:00", b"0000:c5:.0", b"0000-c5:00.0"] {
            assert_eq!(pci_slot(slot), None);
        }
    }
}
