//! The `std::regex` patterns of the C++ command, as character classes: a
//! first character from one class, then any run from another.

const LOWER: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
const DIGIT: &[u8] = b"0123456789";
const UPPER: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";

fn class(text: &[u8], first: &[&[u8]], rest: &[&[u8]], extra: &[u8]) -> bool {
    let within = |c: &u8, sets: &[&[u8]]| sets.iter().any(|set| set.contains(c));
    text.split_first().is_some_and(|(head, tail)| {
        within(head, first) && tail.iter().all(|c| within(c, rest) || extra.contains(c))
    })
}

/// `^[a-z0-9][a-z0-9._-]*$`
pub fn id(text: &[u8]) -> bool {
    class(text, &[LOWER, DIGIT], &[LOWER, DIGIT], b"._-")
}

/// `^[a-z][a-z0-9_-]*$`
pub fn role(text: &[u8]) -> bool {
    class(text, &[LOWER], &[LOWER, DIGIT], b"_-")
}

/// `^--[a-z][a-z0-9-]*$`
pub fn option(text: &[u8]) -> bool {
    text.strip_prefix(b"--")
        .is_some_and(|rest| class(rest, &[LOWER], &[LOWER, DIGIT], b"-"))
}

/// `^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$`
pub fn repo(text: &[u8]) -> bool {
    let part = |part: &[u8]| class(part, &[LOWER, UPPER, DIGIT], &[LOWER, UPPER, DIGIT], b"._-");
    let mut parts = text.splitn(2, |&c| c == b'/');
    matches!((parts.next(), parts.next()), (Some(owner), Some(name)) if part(owner) && part(name))
}

/// `^[0-9a-f]{<len>}$`
pub fn hex(text: &[u8], len: usize) -> bool {
    text.len() == len
        && text
            .iter()
            .all(|c| DIGIT.contains(c) || b"abcdef".contains(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_match_the_regexes() {
        for (text, expected) in [
            ("a", true),
            ("0a._-", true),
            ("", false),
            ("A", false),
            ("-a", false),
            ("a/b", false),
            ("a b", false),
            ("é", false),
        ] {
            assert_eq!(id(text.as_bytes()), expected, "id {text}");
        }
        assert!(role(b"text_encoder-2") && !role(b"2x") && !role(b"a.b") && !role(b""));
        assert!(option(b"--model") && option(b"--a-1") && !option(b"--") && !option(b"-model"));
        assert!(!option(b"--Model") && !option(b"--_a") && !option(b"model"));
        for (text, expected) in [
            ("Qwen/Qwen3-ASR-1.7B", true),
            ("a/b", true),
            ("a", false),
            ("/b", false),
            ("a/", false),
            ("a/b/c", false),
            (".a/b", false),
            ("a/_b", false),
            ("a/b c", false),
        ] {
            assert_eq!(repo(text.as_bytes()), expected, "repo {text}");
        }
        let revision = "0123456789abcdef0123456789abcdef01234567";
        assert!(hex(revision.as_bytes(), 40));
        assert!(!hex(&revision.as_bytes()[1..], 40));
        assert!(!hex(revision.to_uppercase().as_bytes(), 40));
        assert!(!hex(format!("{revision}0").as_bytes(), 40));
        assert!(hex(&[b'f'; 64], 64) && !hex(&[b'g'; 64], 64) && hex(b"", 0));
    }
}
