//! The languages of patterns and lexemes, with a stand-in for ICU; the C++ test
//! `json_schema_test` covers ICU's sets and schemas as a caller sees them.

use gufo_json::{Limits, Value, parse_value};

use crate::chars::Chars;
use crate::error::{Failure, Result};
use crate::lexeme::{Lexeme, QuotedString, RawString, StringKeywords, common_multiple};
use crate::pattern::Pattern;
use crate::regex::{self, UnicodeSets};
use crate::string;
use crate::syntax::{TaggedArguments, ToolSyntax};
use crate::tools;
use crate::work::MAX_REQUEST;

const MAX: u32 = u32::MAX;
const WORK: u64 = 1 << 24;
const ALL: u32 = 0x10ffff;
const LAST: char = char::MAX;

/// `\s`'s set, `\p{L}` as ASCII letters, `\p{Flags}` as one string and
/// `\p{Fail}` as a failure of the caller; every other set is rejected.
pub struct Sets;

impl UnicodeSets for Sets {
    fn resolve(&self, pattern: &str) -> Result<Option<Chars>> {
        let ranges: &[(u32, u32)] = match pattern {
            "[\\p{Zs}\\u0009-\\u000d\\u2028\\u2029\\ufeff]" => {
                &[(0x09, 0x0d), (0x20, 0x20), (0xa0, 0xa0), (0x2028, 0x2029), (0xfeff, 0xfeff)]
            }
            "[\\p{L}]" => &[(0x41, 0x5a), (0x61, 0x7a)],
            "[\\p{Flags}]" => &[],
            "[\\p{Fail}]" => return Err(Failure::Stopped),
            _ => return Ok(None),
        };
        let mut chars = Chars::new();
        for &(first, last) in ranges {
            chars.add(first, last);
        }
        if ranges.is_empty() {
            chars.add_string(&[0x1f1e6, 0x1f1e8]);
        }
        Ok(Some(chars))
    }
}

fn compile(patterns: &[&str], maximum: u32) -> Result<Pattern> {
    let patterns: Vec<&[u8]> = patterns.iter().map(|pattern| pattern.as_bytes()).collect();
    Pattern::compile(&patterns, maximum, &Sets, &mut WORK.clone())
}

fn matches(pattern: &Pattern, text: &str) -> bool {
    found(pattern, text) == 'y'
}

/// 'y' if the pattern accepts `text`, 'p' if it is a live prefix, else 'd'.
fn found(pattern: &Pattern, text: &str) -> char {
    let state = text.chars().fold(0, |state, c| match state {
        regex::DEAD => state,
        _ => pattern.advance(state, u32::from(c)),
    });
    match state {
        regex::DEAD => 'd',
        _ if pattern.accepting(state) => 'y',
        _ => 'p',
    }
}

fn rejected(pattern: &str) -> String {
    match compile(&[pattern], MAX) {
        Err(Failure::Rejected(reason)) => reason,
        other => panic!("{pattern}: {other:?}"),
    }
}

fn parse(text: &str) -> Value {
    parse_value(text.as_bytes(), Limits::NONE).unwrap()
}

#[test]
fn languages() {
    let digits = compile(&["^[0-9]{2,3}$"], MAX).unwrap();
    assert!(matches(&digits, "12") && matches(&digits, "123"));
    assert!(!matches(&digits, "1") && !matches(&digits, "1234") && !matches(&digits, "1a"));
    // Unanchored patterns match anywhere; the intersection must hold.
    let both = compile(&["a", "b"], MAX).unwrap();
    assert!(matches(&both, "xaxbx") && !matches(&both, "aaa"));
    let words = compile(&["^\\p{L}+\\s\\w$"], MAX).unwrap();
    assert!(matches(&words, "ab\u{a0}_") && !matches(&words, "a1 _"));
    let lookahead = compile(&["^(?=.*1)(?!.*2)[0-9]+$"], MAX).unwrap();
    assert!(matches(&lookahead, "31") && !matches(&lookahead, "312") && !matches(&lookahead, "3"));
    let boundary = compile(&["^a\\b"], MAX).unwrap();
    assert!(matches(&boundary, "a b") && !matches(&boundary, "ab"));
    let astral = compile(&["^\\u{1F600}\\ud83d\\ude00$"], MAX).unwrap();
    assert!(matches(&astral, "\u{1f600}\u{1f600}"));
    // The bound caps repetitions; the lexeme counts the rest.
    let bounded = compile(&["^a{0,5}$"], 3).unwrap();
    assert!(matches(&bounded, "aaa") && !matches(&bounded, "aaaa"));
    assert_eq!(compile(&["^a{3}$"], 3).unwrap().maximum_suffix(), 3);
    // States first reached at the bound have no transitions.
    assert!(!matches(&compile(&["^(?:ab|ba)*$"], 1).unwrap(), "ab"));
    // A set of strings matches no codepoint but is not empty: the class
    // stays distinct from `[^]`, as in ICU.
    let flags = compile(&["^[^\\p{Flags}]$"], MAX).unwrap();
    assert!(matches(&flags, "a") && !matches(&flags, ""));
    let strings = compile(&["^\\p{Flags}?$"], MAX).unwrap();
    assert!(matches(&strings, "") && !matches(&strings, "\u{1f1e6}"));
    assert_eq!(rejected("[\\p{Flags}-z]"), "invalid regex character range");
    let any = compile(&[], MAX).unwrap();
    assert!(matches(&any, "") && matches(&any, "\u{10ffff}"));
}

#[test]
fn longer_suffix_flags_match_exact_lengths() {
    for pattern in ["^$", "^(?:abc|xyz)$", "^(?:x|a(?:b|cde))$", "^(?:a|bb)*c$", "^a{5}$"] {
        for maximum in [2, MAX] {
            let dfa =
                regex::compile(&[pattern.as_bytes()], maximum, &Sets, &mut WORK.clone()).unwrap();
            let states = dfa.accepting.len();
            let classes = dfa.next.len() / states;
            let mut accepts = dfa.accepting.clone();
            let mut first = vec![None; states];
            let mut longer = vec![0; states];
            // A witness can reach one detour edge on a simple path and
            // finish along a shortest path, in fewer than 3 * states steps.
            for length in 0..=3 * states {
                for (state, &accept) in accepts.iter().enumerate() {
                    if accept != 0 && *first[state].get_or_insert(length) < length {
                        longer[state] = 1;
                    }
                }
                accepts = dfa
                    .next
                    .chunks_exact(classes)
                    .map(|row| {
                        u8::from(row.iter().any(|&s| s != regex::DEAD && accepts[s as usize] != 0))
                    })
                    .collect();
            }
            assert_eq!(longer, dfa.longer, "{pattern} at {maximum}");
        }
    }
}

#[test]
fn rejections() {
    assert_eq!(rejected("(a"), "truncated regex");
    assert_eq!(rejected("a)"), "unbalanced regex parentheses");
    assert_eq!(rejected("*"), "regex repetition has no preceding atom");
    assert_eq!(rejected("a{2,1}"), "invalid regex repetition");
    assert_eq!(rejected("a{4294967295}"), "regex repetition is too large");
    assert_eq!(rejected("\\1"), "unsupported regex escape or backreference");
    assert_eq!(rejected("(?<=a)"), "unsupported regex group, lookbehind or inline flag");
    assert_eq!(rejected("\\p{Nope}"), "invalid regex Unicode property");
    assert_eq!(rejected("\\pL"), "Unicode property escape requires braces");
    assert_eq!(rejected("[b-a]"), "invalid regex character range");
    assert_eq!(rejected("\\ud800"), "truncated regex");
    assert_eq!(rejected("\\ud800x"), "unpaired surrogate in regex");
    assert_eq!(rejected("\\ud800\\u0041"), "unpaired surrogate in regex");
    assert_eq!(rejected("\\u{110000}"), "invalid regex Unicode code point");
    assert_eq!(rejected("\\u{}"), "empty regex Unicode code point");
    assert_eq!(rejected("\\01"), "legacy octal regex escapes are unsupported");
    assert_eq!(rejected("\\c1"), "regex control escape requires an ASCII letter");
    assert_eq!(rejected("\\xg0"), "invalid regex Unicode escape");
    assert_eq!(
        rejected("(^)*"),
        "regex assertions in unbounded or large repetitions are unsupported"
    );
    assert_eq!(rejected(&"(".repeat(40)), "regex nesting exceeds 32 levels");
    assert_eq!(rejected(&"a".repeat(16385)), "regex exceeds 16384 bytes");
    assert_eq!(rejected("^[ab]*a[ab]{12}$"), "compiled regex exceeds the state budget");
    for pattern in [
        // Each derivative of these holds one suffix per atom.
        format!("^{}$", "a?".repeat(3000)),
        format!("^{}$", "a*".repeat(3000)),
        format!("^{}$", "a".repeat(16000)),
    ] {
        assert_eq!(rejected(&pattern), "regex work budget exceeded");
    }
    assert_eq!(compile(&["\\p{Fail}"], MAX).unwrap_err(), Failure::Stopped);
}

/// Work that runs out leaves nothing, wherever it does: what is left tells a
/// refusal for the budget from one for the pattern.
#[test]
fn a_regex_that_exceeds_its_work_takes_all_of_it() {
    let compile = |work: &mut u64| Pattern::compile(&[b"^x_[a-c]{2}$"], MAX, &Sets, work);
    let mut left = WORK;
    compile(&mut left).unwrap();
    let cost = WORK - left;
    for budget in 0..cost {
        let mut left = budget;
        let refused = compile(&mut left).err();
        assert_eq!(refused, Some(Failure::Rejected("regex work budget exceeded".into())));
        assert_eq!(left, 0, "{budget} of {cost}");
    }
    let mut left = cost;
    assert!(compile(&mut left).is_ok() && left == 0);
}

/// Whether a value can end within a range of lengths, from the start and after
/// "a", and after one more codepoint of a range; also for lengths far beyond the
/// states.
#[test]
#[rustfmt::skip]
fn lengths() {
    type Finish = (u32, u32, bool);
    type Step = (char, char, u32, u32, bool);
    type Case = (&'static str, &'static [Finish], &'static [Finish], &'static [Step]);
    let cases: &[Case] = &[
        ("^(?:abc)*$", &[(0, 0, true), (2, 2, false), (1, 40, true), (1000003, MAX, true), (1000003, 1000003, false), (4294967290, MAX, true), (MAX, MAX, true), (999999937, 999999942, true), (999999937, 999999938, false)], &[(0, 0, false), (2, 2, true), (1000001, MAX, true)], &[('\0', LAST, 1, 1, false), ('\0', LAST, 2, 2, true), ('a', 'a', 2, 2, true), ('b', 'c', 2, 2, false), ('\0', LAST, 1000003, MAX, true), ('\0', LAST, 1000002, 1000002, false), ('\u{5}', '\u{4}', 2, 2, false)]),
        ("^(?:ab|ba)*$", &[(2, 2, true), (1000003, 1000003, false), (4294967290, MAX, true), (MAX, MAX, false), (999999937, 999999938, true)], &[(0, 0, false), (2, 2, false), (1000001, MAX, true)], &[('b', 'c', 1, 1, true), ('\0', LAST, 2, 2, false), ('\0', LAST, 1000002, 1000002, false)]),
        ("^(?:abc)*d$", &[(63, 63, false), (64, 64, true), (65, 65, false), (65, 67, true), (1000000, 1000000, true)], &[(63, 63, true), (64, 64, false), (65, 66, true)], &[('a', 'd', 63, 63, true), ('d', 'd', 64, 64, false)]),
        ("^(?:a|b{5}|c{13})$", &[(5, 5, true), (9, 9, false), (9, 13, true), (14, MAX, false)], &[(0, 0, true), (1, MAX, false)], &[]),
        ("^(?:aa|bbb)*$", &[(1, 1, false), (2, 2, true), (5, 5, true), (MAX, MAX, true)], &[(0, 0, false), (1, 1, true)], &[]),
        ("^(?:a*|x(?:ab){65})$", &[(MAX, MAX, true)], &[(1000, 1000, true)], &[('x', 'x', 129, 129, false), ('x', 'x', 130, 130, true), ('x', 'x', 131, MAX, false)]),
        ("^[a-c]{2,5}$", &[(0, 0, false), (0, 3, true), (7, 1000, false), (1000003, MAX, false)], &[(0, 0, false), (2, 2, true), (1000001, MAX, false)], &[('\0', LAST, 0, 0, false), ('\0', LAST, 3, 3, true), ('0', '9', 1, 1, false), ('\0', LAST, 1000003, MAX, false)]),
        ("^[0-246-8]{5}$", &[], &[], &[('0', '0', 0, 3, false), ('2', '3', 0, 4, true), ('3', '3', 0, 4, false), ('5', '6', 4, 4, true), ('8', '9', 5, MAX, false), ('9', LAST, 0, MAX, false)]),
        ("^(?:a|bc)+$", &[(0, 0, false), (1000003, 1000003, true)], &[(0, 0, true)], &[('b', 'c', 0, 0, false), ('b', 'c', 1, 1, true)]),
    ];
    assert_eq!(u32::from(LAST), ALL);
    for &(text, start, after_a, steps) in cases {
        let pattern = compile(&[text], MAX).unwrap();
        for &(low, high, expected) in start {
            assert_eq!(pattern.can_finish(0, low, high), expected, "{text} {low} {high}");
        }
        for &(low, high, expected) in after_a {
            let state = pattern.advance(0, u32::from('a'));
            assert_eq!(pattern.can_finish(state, low, high), expected, "{text} a {low} {high}");
        }
        for &(first, last, low, high, expected) in steps {
            let can = pattern.can_advance(0, u32::from(first), u32::from(last), low, high);
            assert_eq!(can, expected, "{text} {first:?}-{last:?} {low} {high}");
        }
    }
}

/// Surrogates and codepoints past U+10FFFF are dead.
#[test]
fn codepoints() {
    let any = compile(&["^[^]*$"], MAX).unwrap();
    for (cp, dead) in [(0xd800, true), (0xdfff, true), (0x110000, true), (ALL, false)] {
        assert_eq!(any.advance(0, cp) == regex::DEAD, dead, "{cp:x}");
    }
}

/// The canonical mask state forgets counts that cannot change a token's mask.
#[test]
fn mask_states() {
    type State = (&'static [u8], usize);
    let cases: &[(&str, State, State, bool)] = &[
        // Without a pattern or bounds every count is the same, and completed
        // characters forget their spelling.
        ("{}", (b"\"", 1), (b"\"ab", 1), true),
        ("{}", (b"\"\\u00e9", 1), (b"\"\xc3\xa9", 1), true),
        ("{}", (b"\"a", 1), (b"\"\xc3", 1), false),
        ("{}", (b"\"\\u00", 1), (b"\"\\u0", 1), false),
        // Far below minLength the count resets; within a token's reach it
        // stays.
        (r#"{"minLength":10}"#, (b"\"a", 2), (b"\"ab", 2), true),
        (r#"{"minLength":10}"#, (b"\"ab", 9), (b"\"abc", 9), false),
        (r#"{"minLength":10}"#, (b"\"abcdefghijk", 1), (b"\"abcdefghijkl", 1), true),
        // Far below maxLength it reaches the minimum.
        (r#"{"maxLength":10}"#, (b"\"a", 2), (b"\"abcdefgh", 2), true),
        (r#"{"maxLength":10}"#, (b"\"a", 2), (b"\"abcdefghi", 2), false),
        (r#"{"pattern":"^a+$","minLength":3}"#, (b"\"aaa", 5), (b"\"aaaa", 5), true),
        (r#"{"pattern":"^a+$","minLength":3}"#, (b"\"aa", 5), (b"\"aaa", 5), false),
    ];
    for &(schema, a, b, same) in cases {
        let value = parse(schema);
        let keywords = StringKeywords::of(&value);
        let lexeme = Lexeme::String(QuotedString::new(&keywords, None, &Sets).unwrap());
        let state = |(text, token_bytes): (&[u8], usize)| {
            let mut state = Vec::new();
            for &byte in text {
                assert!(lexeme.advance(&mut state, byte).prefix, "{schema}");
            }
            lexeme.canonicalize(&mut state, token_bytes);
            state
        };
        assert_eq!(state(a) == state(b), same, "{schema} {a:?} {b:?}");
    }
}

#[test]
fn multiples() {
    let invalid = "multipleOf must be a positive finite number";
    let exact = "combined multipleOf exceeds the exact schema-number range";
    for (a, b, expected) in [
        ("0.4", "0.6", Ok("12e-1")),
        ("3", "5", Ok("15e0")),
        ("3", "3", Ok("3e0")),
        ("0.1", "0.25", Ok("5e-1")),
        ("0.25", "0.1", Ok("5e-1")),
        ("0.1", "0.3", Ok("3e-1")),
        ("1e-3", "7.5", Ok("75e-1")),
        ("123456789.125", "0.3", Ok("14814814695e-1")),
        ("1e300", "7", Ok("7e300")),
        ("1e300", "1e-300", Ok("1e300")),
        ("1e-300", "1e-300", Ok("1e-300")),
        ("0", "3", Err(Failure::Rejected(invalid.into()))),
        ("-2", "3", Err(Failure::Rejected(invalid.into()))),
        ("\"1\"", "3", Err(Failure::Rejected(invalid.into()))),
        // The common multiple is read back as JSON, which has no infinity.
        ("1e308", "3", Err(Failure::Unreadable("JSON parse error: bad number".into()))),
        ("9007199254740991", "3", Err(Failure::Rejected(exact.into()))),
    ] {
        let got = common_multiple(&parse(a), &parse(b));
        assert_eq!(got, expected.map(parse), "{a} and {b}");
    }
}

#[test]
fn formats() {
    for (name, expected, maximum) in [
        ("uuid", "^[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$", MAX),
        (
            "ipv4",
            "^(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.){3}\
             (?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])$",
            MAX,
        ),
        ("email", "^[^@\\s]+@[^@\\s]+$", MAX),
        (
            "time",
            "^(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\\.[0-9]+)?\
             (?:[zZ]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$",
            MAX,
        ),
        (
            "hostname",
            "^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\
             (?:\\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*\\.?$",
            253,
        ),
    ] {
        assert_eq!(string::format(name.as_bytes()), Ok((expected.to_owned(), maximum)), "{name}");
    }
    for name in ["uri", "", "Date"] {
        let reason = "unsupported string format".to_owned();
        assert_eq!(string::format(name.as_bytes()), Err(Failure::Rejected(reason)));
    }
}

#[test]
fn raw_strings_stop_at_their_complete_delimiter() {
    let schema = parse("{}");
    for length in [255, 256, 257, 513] {
        let delimiter = vec![b'x'; length];
        let keywords = StringKeywords::of(&schema);
        let raw = RawString::new(&keywords, &delimiter, None, &Sets).unwrap();
        let lexeme = Lexeme::RawString(raw);
        assert!(lexeme.check(&delimiter[1..]).prefix, "{length}");
        assert!(!lexeme.check(&delimiter).prefix, "{length}");
    }
}

/// A bound on the length caps repetitions and drops the states beyond it.
#[test]
#[rustfmt::skip]
fn bounds() {
    type Texts = [(&'static str, char)];
    let cases: &[(&str, u32, u32, &Texts)] = &[
        ("^a*$", 0, 0, &[("", 'y'), ("a", 'd')]),
        ("^a*$", MAX, 0, &[("aaa", 'y')]),
        ("^a*?$", MAX, 0, &[("aaa", 'y')]),
        ("^a+$", 0, 0, &[("a", 'd')]),
        ("^a+$", 2, 1, &[("aaa", 'y')]),
        ("^a?$", 0, 0, &[("", 'y'), ("a", 'd')]),
        ("^a{0}$", MAX, 0, &[("", 'y'), ("a", 'd')]),
        ("^a{2}$", 2, 2, &[("a", 'p'), ("aa", 'y')]),
        ("^a{1,3}$", 2, 1, &[("aa", 'y'), ("aaa", 'd')]),
        ("^a{1,3}$", MAX, 1, &[("aaa", 'y')]),
        ("^a{2,}$", 2, 2, &[("aa", 'y'), ("aaa", 'd')]),
        ("^a{2,}$", MAX, 2, &[("aaa", 'y')]),
        ("^a{3}$", 3, 3, &[("aaa", 'y')]),
        ("^a{0,5}$", 3, 0, &[("aaa", 'y'), ("aaaa", 'd')]),
        ("^a{33}$", 2, 0, &[("a", 'd')]),
        ("^a{33}$", MAX, 33, &[("a", 'p')]),
        ("^(?:ab|ba)*$", 1, 0, &[("", 'y'), ("ab", 'd')]),
        ("^[ab]*a[ab]{8}$", MAX, 9, &[("ab", 'p')]),
        ("^[ab]*a[ab]{12}$", 12, 0, &[]),
        ("(?:(?:(?:a|b|c|d){1,20}x){1,20}y){1,20}", 12, 4, &[]),
        ("(?:(?:(?:a|b|c|d){1,20}x){1,20}y){1,20}", MAX, 3, &[]),
    ];
    for &(text, maximum, suffix, texts) in cases {
        let pattern = compile(&[text], maximum).unwrap();
        assert_eq!(pattern.maximum_suffix(), suffix, "{text} {maximum}");
        for &(value, expected) in texts {
            assert_eq!(found(&pattern, value), expected, "{text} {maximum} {value}");
        }
    }
}

/// Why a string or number has no value.
#[test]
fn empty_values() {
    let lengths = "string predicates and lengths have no matching value";
    let interval = "numeric constraints describe an empty interval";
    let multiple = "numeric constraints contain no multipleOf value";
    let empty = |reason: &str| Some(Failure::Empty(reason.to_owned()));
    for (schema, reason) in [
        (r#"{"minLength":4,"maxLength":2}"#, "minLength exceeds maxLength"),
        (r#"{"format":"hostname","minLength":254}"#, lengths),
        (r#"{"minLength":300,"format":"ipv4"}"#, lengths),
        (r#"{"pattern":"^[0-9]{3}$","format":"ipv4"}"#, lengths),
        (r#"{"pattern":"^a{3}$","maxLength":2}"#, lengths),
    ] {
        let schema = parse(schema);
        let string = QuotedString::new(&StringKeywords::of(&schema), None, &Sets);
        assert_eq!(string.err(), empty(reason), "{schema:?}");
    }
    for (schema, integer, reason) in [
        (r#"{"minimum":2,"maximum":1}"#, false, interval),
        (r#"{"minimum":1,"exclusiveMaximum":1}"#, false, interval),
        (r#"{"minimum":0.5,"maximum":0.5}"#, true, interval),
        (r#"{"minimum":1.1,"maximum":1.9}"#, true, multiple),
        (r#"{"exclusiveMinimum":0,"exclusiveMaximum":0.1,"multipleOf":0.1}"#, false, multiple),
    ] {
        assert_eq!(Lexeme::number(&parse(schema), integer).err(), empty(reason), "{schema}");
    }
}

#[test]
fn a_high_surrogate_needs_a_low_one() {
    let any = Lexeme::String(QuotedString::new(&StringKeywords::ANY, None, &Sets).unwrap());
    assert!(any.check(b"\"\\ud83d\\udc00\"").complete);
    for text in ["\"\\ud83d\\udb", "\"\\ud83d\\ue", "\"\\ud83dx", "\"\\udc"] {
        assert!(!any.check(text.as_bytes()).prefix, "{text}");
    }
}

/// A schema costs a request the same whether or not its grammar is cached, and
/// a request that has just more than that left gets it either way.
#[test]
fn cold_compile_with_exactly_cost_plus_one_left_succeeds() {
    let native = ToolSyntax {
        open: b"<call>".to_vec(),
        close: b"</call>".to_vec(),
        tagged: Some(TaggedArguments {
            parameter_open: b"<".to_vec(),
            raw_value_open: b">".to_vec(),
            typed_value_open: b">".to_vec(),
            value_close: b"</>".to_vec(),
            ..TaggedArguments::default()
        }),
        ..ToolSyntax::default()
    };
    let compile = |kind, schema: &str, left: &mut u64| match kind {
        0 => tools::response(schema, true, false, Some(left), &Sets),
        1 => tools::arguments(schema, true, None, Some(left), &Sets),
        _ => tools::arguments(schema, true, Some(&native), Some(left), &Sets),
    };
    let properties = [
        "",
        r#""a":{"type":"boolean"}"#,
        r#""a":{"type":"string"},"b":{"type":"array","items":{"type":"number"}}"#,
    ];
    for kind in 0..3 {
        for (at, properties) in properties.iter().enumerate() {
            // Only the name differs, so no variant is cached before its turn.
            let schema = |variant| {
                let required = ["", r#""a""#, r#""a","b""#][at];
                format!(
                    r#"{{"title":"cost {variant}","type":"object","properties":{{{properties}}},"required":[{required}],"additionalProperties":false}}"#
                )
            };
            let mut left = MAX_REQUEST;
            compile(kind, &schema('a'), &mut left).unwrap();
            let cost = MAX_REQUEST - left;
            for (variant, spare) in [('b', 1), ('b', 1), ('c', 0), ('a', 0)] {
                let mut left = cost + spare;
                let compiled = compile(kind, &schema(variant), &mut left);
                let name = format!("{kind} {at} {variant} {cost}");
                assert_eq!((compiled.is_ok(), left), (spare == 1, spare), "{name}: {compiled:?}");
            }
        }
    }
}
