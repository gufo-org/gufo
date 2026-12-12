//! Redacts the endpoint, the credential, home directories and private IPv4
//! addresses from text that goes into the shareable report.

/// Redacted text and how many redactions it took: one per literal
/// occurrence, and one per pattern that changed the text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedText {
    pub text: String,
    pub redactions: usize,
}

/// The secrets and paths one run redacts.
#[derive(Debug, Clone)]
pub struct Redactor {
    pub base_url: String,
    pub bearer_token: String,
    pub home: String,
}

fn replace_all(text: &mut String, needle: &str, replacement: &str, count: &mut usize) {
    if needle.is_empty() {
        return;
    }
    let mut position = 0;
    while let Some(found) = text[position..].find(needle) {
        let at = position + found;
        text.replace_range(at..at + needle.len(), replacement);
        position = at + replacement.len();
        *count += 1;
    }
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// C `isspace`.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// The end of `.d{1,3}` repeated `groups` times from `at`, where the
/// last group ends at a word boundary. Each group takes its whole run of
/// digits, as the regex must for the next `.` or the boundary to follow.
fn octets(text: &[u8], mut at: usize, groups: usize) -> Option<usize> {
    for _ in 0..groups {
        if text.get(at) != Some(&b'.') {
            return None;
        }
        at += 1;
        let digits = text[at..].iter().take_while(|byte| byte.is_ascii_digit()).count();
        if !(1..=3).contains(&digits) {
            return None;
        }
        at += digits;
    }
    // The last group ends in a digit, so the boundary needs a non-word byte.
    (!text.get(at).copied().is_some_and(is_word)).then_some(at)
}

/// The length of a private IPv4 address starting at `at` (after a word
/// boundary), as the patterns `\b127(\.\d{1,3}){3}\b`,
/// `\b10(\.\d{1,3}){3}\b`, `\b192\.168(\.\d{1,3}){2}\b` and
/// `\b172\.(1[6-9]|2\d|3[01])(\.\d{1,3}){2}\b` match.
fn private_address(text: &[u8], at: usize, pattern: usize) -> Option<usize> {
    let rest = &text[at..];
    let end = match pattern {
        0 => rest.starts_with(b"127").then(|| octets(text, at + 3, 3))?,
        1 => rest.starts_with(b"10").then(|| octets(text, at + 2, 3))?,
        2 => rest.starts_with(b"192.168").then(|| octets(text, at + 7, 2))?,
        _ => {
            let second = rest.strip_prefix(b"172.")?;
            let valid = matches!(
                second,
                [b'1', b'6'..=b'9', ..] | [b'2', b'0'..=b'9', ..] | [b'3', b'0' | b'1', ..]
            );
            valid.then(|| octets(text, at + 6, 2))?
        }
    }?;
    Some(end - at)
}

/// The length of `/home/<user>/` (or `/Users/<user>/`) at `at`.
fn home_path(text: &[u8], at: usize, prefix: &[u8]) -> Option<usize> {
    let user = text.get(at..)?.strip_prefix(prefix)?;
    let length = user.iter().take_while(|&&byte| byte != b'/' && !is_space(byte)).count();
    (length > 0 && user.get(length) == Some(&b'/')).then_some(prefix.len() + length + 1)
}

/// Replaces every leftmost, non-overlapping match of `matcher` and reports
/// whether anything changed.
fn replace_matches(
    text: &mut String,
    replacement: &str,
    matcher: impl Fn(&[u8], usize) -> Option<usize>,
) -> bool {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut position = 0;
    let mut changed = false;
    while position < bytes.len() {
        if let Some(length) = matcher(bytes, position) {
            out.extend_from_slice(replacement.as_bytes());
            changed |= &bytes[position..position + length] != replacement.as_bytes();
            position += length;
        } else {
            out.push(bytes[position]);
            position += 1;
        }
    }
    if changed {
        // Matches start and end at ASCII bytes, so the text stays UTF-8.
        *text = String::from_utf8(out)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());
    }
    changed
}

impl Redactor {
    /// `text` with the run's secrets, home paths and private addresses
    /// redacted.
    pub fn sanitize(&self, text: &str) -> SanitizedText {
        let mut result = SanitizedText { text: text.to_owned(), redactions: 0 };
        replace_all(&mut result.text, &self.base_url, "<endpoint>", &mut result.redactions);
        replace_all(&mut result.text, &self.bearer_token, "<credential>", &mut result.redactions);
        replace_all(&mut result.text, &self.home, "<home>", &mut result.redactions);

        for pattern in 0..4 {
            let matched = replace_matches(&mut result.text, "<private-address>", |text, at| {
                let boundary = at == 0 || !is_word(text[at - 1]);
                if boundary { private_address(text, at, pattern) } else { None }
            });
            result.redactions += usize::from(matched);
        }
        for (prefix, replacement) in
            [(&b"/home/"[..], "/home/<user>/"), (b"/Users/", "/Users/<user>/")]
        {
            let matched = replace_matches(&mut result.text, replacement, |text, at| {
                home_path(text, at, prefix)
            });
            result.redactions += usize::from(matched);
        }
        result
    }

    /// An identity for the report: at most 512 bytes, then redacted.
    pub fn safe_identity(&self, value: &str) -> String {
        self.sanitize(truncate(value, 512)).text
    }
}

/// The first `limit` bytes of `value`, cut back to a character boundary.
fn truncate(value: &str, limit: usize) -> &str {
    if value.len() <= limit {
        return value;
    }
    let mut end = limit;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

#[cfg(test)]
#[path = "sanitize_tests.rs"]
mod tests;
