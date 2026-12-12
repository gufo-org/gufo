//! MAJOR.MINOR.PATCH versions and the API requirement of registry releases
//! (registry.cpp `ParseVersion`, `Newer`, `Compatible`).

/// A parsed version; every part is -1 when malformed, so malformed versions
/// order first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    major: i32,
    minor: i32,
    revision: i32,
}

const MALFORMED: Version = Version { major: -1, minor: -1, revision: -1 };

/// Three dot-separated decimal parts. A part above `i32::MAX` is malformed;
/// C++ overflowed its `int`.
pub fn parse(text: &[u8]) -> Version {
    let mut parts = [-1i32; 3];
    let mut index = 0;
    let mut value: i32 = -1;
    for &c in text {
        if c.is_ascii_digit() {
            let digit = i32::from(c - b'0');
            let Some(next) = value.max(0).checked_mul(10).and_then(|v| v.checked_add(digit)) else {
                return MALFORMED;
            };
            value = next;
        } else if c == b'.' && value >= 0 && index < 2 {
            parts[index] = value;
            index += 1;
            value = -1;
        } else {
            return MALFORMED;
        }
    }
    if index != 2 || value < 0 {
        return MALFORMED;
    }
    parts[2] = value;
    Version { major: parts[0], minor: parts[1], revision: parts[2] }
}

/// Whether `candidate` orders after `installed`.
pub fn newer(candidate: &[u8], installed: &[u8]) -> bool {
    parse(candidate) > parse(installed)
}

/// `">= MAJOR.MINOR.REVISION"`, optionally followed by
/// `", < MAJOR.MINOR.REVISION"`, against the host's API version: the same
/// series, at most the host's revision and, when bounded, above it. A bound
/// outside the floor's series, or not above the floor, never matches.
pub fn compatible(requirement: &[u8], host: &[u8]) -> bool {
    let Some(requested) = requirement.strip_prefix(b">= ") else {
        return false;
    };
    const BOUND: &[u8] = b", < ";
    let (floor, bound) = match requested.windows(BOUND.len()).position(|w| w == BOUND) {
        Some(at) => (&requested[..at], Some(parse(&requested[at + BOUND.len()..]))),
        None => (requested, None),
    };
    let floor = parse(floor);
    let host = parse(host);
    let same_series = |v: Version| v.major >= 0 && v.major == floor.major && v.minor == floor.minor;
    same_series(floor)
        && same_series(host)
        && floor.revision <= host.revision
        && bound.is_none_or(|bound| same_series(bound) && host.revision < bound.revision)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(major: i32, minor: i32, revision: i32) -> Version {
        Version { major, minor, revision }
    }

    #[test]
    fn parses_three_parts() {
        assert_eq!(parse(b"1.2.3"), v(1, 2, 3));
        assert_eq!(parse(b"01.002.0"), v(1, 2, 0));
        for malformed in [
            &b""[..],
            b"1",
            b"1.2",
            b"1.2.",
            b".1.2",
            b"1..2",
            b"1.2.3.4",
            b"1.2.3 ",
            b" 1.2.3",
            b"1.2.x",
            b"-1.2.3",
            b"1.2.3\n",
        ] {
            assert_eq!(parse(malformed), MALFORMED, "{malformed:?}");
        }
    }

    #[test]
    fn overflow_is_malformed() {
        assert_eq!(parse(b"2147483647.0.0"), v(i32::MAX, 0, 0));
        assert_eq!(parse(b"2147483648.0.0"), MALFORMED);
        assert_eq!(parse(b"0.0.99999999999"), MALFORMED);
    }

    #[test]
    fn orders_malformed_first() {
        let grid: [&[u8]; 6] = [b"x", b"0.0.0", b"0.0.1", b"0.1.0", b"0.10.0", b"1.0.0"];
        for (i, a) in grid.iter().enumerate() {
            for (j, b) in grid.iter().enumerate() {
                assert_eq!(newer(a, b), i > j, "{a:?} {b:?}");
            }
        }
        assert!(!newer(b"x", b"y"));
    }

    #[test]
    fn compatible_within_the_series() {
        let host = b"0.3.2";
        assert!(compatible(b">= 0.3.0", host));
        assert!(compatible(b">= 0.3.2", host));
        assert!(!compatible(b">= 0.3.3", host));
        assert!(!compatible(b">= 0.4.0", host));
        assert!(!compatible(b">= 0.2.0", host));
        assert!(!compatible(b">= 1.3.0", host));
        assert!(!compatible(b">=0.3.0", host));
        assert!(!compatible(b"0.3.0", host));
        assert!(!compatible(b">= 0.3", host));
        assert!(compatible(b">= 00.03.00", host));
        assert!(!compatible(b">= x", b"x"), "a malformed requirement never matches");
    }

    #[test]
    fn compatible_below_an_upper_bound() {
        let host = b"0.3.2";
        assert!(compatible(b">= 0.3.0, < 0.3.3", host));
        assert!(compatible(b">= 0.3.2, < 0.3.9", host));
        assert!(!compatible(b">= 0.3.0, < 0.3.2", host), "the bound is exclusive");
        assert!(!compatible(b">= 0.3.0, < 0.3.1", host));
        assert!(!compatible(b">= 0.3.3, < 0.3.9", host));
        assert!(!compatible(b">= 0.3.0, < 0.4.0", host), "a bound outside the series");
        assert!(!compatible(b">= 0.3.0, < 1.3.9", host));
        assert!(!compatible(b">= 0.3.2, < 0.3.2", b"0.3.2"));
        for malformed in [
            &b">= 0.3.0, <0.3.9"[..],
            b">= 0.3.0,< 0.3.9",
            b">= 0.3.0, <= 0.3.9",
            b">= 0.3.0, < 0.3",
            b">= 0.3.0, < 0.3.9, < 0.3.9",
            b">= 0.3.0, < ",
            b">= 0.3.0 < 0.3.9",
        ] {
            assert!(!compatible(malformed, host), "{malformed:?}");
        }
    }
}
