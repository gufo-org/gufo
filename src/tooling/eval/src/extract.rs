//! Finds a case's answer in a model reply and grades it. Text is handled as
//! bytes with C-locale character classes, so any reply gives the same result
//! as the C++ extractor it replaces.

use crate::dataset::{AnswerKind, EvalCase};
use std::collections::BTreeSet;

/// Whether an answer was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionStatus {
    Found,
    NoAnswer,
    Ambiguous,
}

impl ExtractionStatus {
    /// The name the report uses.
    pub fn name(self) -> &'static str {
        match self {
            Self::Found => "found",
            Self::NoAnswer => "no_answer",
            Self::Ambiguous => "ambiguous",
        }
    }
}

/// The extracted answer; empty unless `status` is `Found`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractionResult {
    pub status: ExtractionStatus,
    pub answer: String,
}

impl ExtractionResult {
    fn none() -> Self {
        Self { status: ExtractionStatus::NoAnswer, answer: String::new() }
    }

    fn ambiguous() -> Self {
        Self { status: ExtractionStatus::Ambiguous, answer: String::new() }
    }

    fn found(answer: String) -> Self {
        Self { status: ExtractionStatus::Found, answer }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradeResult {
    pub extraction: ExtractionResult,
    pub passed: bool,
}

/// C `isspace`: space, `\t`, `\n`, `\v`, `\f` and `\r`.
fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|position| position + from)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    find(haystack, needle, 0).is_some()
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).rposition(|window| window == needle)
}

/// The text after the last `</think>`, or all of it.
fn visible_text(text: &[u8]) -> &[u8] {
    match rfind(text, b"</think>") {
        Some(marker) => &text[marker + 8..],
        None => text,
    }
}

/// The last standalone word "answer" followed by a colon on its line, else
/// the last standalone "answer".
fn last_answer_marker(text: &[u8]) -> Option<usize> {
    let lower = text.to_ascii_lowercase();
    let mut fallback = None;
    let mut with_colon = None;
    let mut position = 0;
    while let Some(found) = find(&lower, b"answer", position) {
        let left = found == 0 || !is_word(lower[found - 1]);
        let after = found + 6;
        let right = after == lower.len() || !is_word(lower[after]);
        if left && right {
            fallback = Some(found);
            let mut cursor = after;
            while cursor < lower.len() && is_space(lower[cursor]) && lower[cursor] != b'\n' {
                cursor += 1;
            }
            if lower.get(cursor) == Some(&b':') {
                with_colon = Some(found);
            }
        }
        position = after;
    }
    with_colon.or(fallback)
}

/// From the last answer marker to the end of its line, at most `limit`
/// bytes; the visible text when there is no marker.
fn answer_window(text: &[u8], limit: usize) -> &[u8] {
    let visible = visible_text(text);
    let Some(marker) = last_answer_marker(visible) else {
        return visible;
    };
    let mut window = &visible[marker..];
    if let Some(newline) = window.iter().position(|&byte| byte == b'\n') {
        window = &window[..newline];
    }
    &window[..window.len().min(limit)]
}

fn is_letter_boundary(byte: u8) -> bool {
    byte == 0 || !byte.is_ascii_alphanumeric()
}

/// Whether the word before `letter` negates it ("not B", "rule out C").
fn has_negation_cue(text: &[u8], letter: usize) -> bool {
    let mut end = letter;
    while end > 0 && matches!(text[end - 1], b' ' | b'\t' | b',' | b';') {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && (text[start - 1].is_ascii_alphabetic() || text[start - 1] == b'\'') {
        start -= 1;
    }
    let word = text[start..end].to_ascii_lowercase();
    if word.ends_with(b"n't") {
        return true;
    }
    const CUES: [&[u8]; 12] = [
        b"not",
        b"except",
        b"excluding",
        b"exclude",
        b"excludes",
        b"eliminate",
        b"eliminates",
        b"eliminated",
        b"reject",
        b"rejects",
        b"rejected",
        b"rejecting",
    ];
    if CUES.contains(&word.as_slice()) {
        return true;
    }
    if word != b"out" {
        return false;
    }
    end = start;
    while end > 0 && matches!(text[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    start = end;
    while start > 0 && text[start - 1].is_ascii_alphabetic() {
        start -= 1;
    }
    let rule = text[start..end].to_ascii_lowercase();
    matches!(rule.as_slice(), b"rule" | b"rules" | b"ruled")
}

/// Whether `A` or `I` starts prose ("A large...", "I think") rather than
/// naming a choice.
fn looks_like_leading_prose(text: &[u8], position: usize, candidate: u8) -> bool {
    if candidate != b'A' && candidate != b'I' {
        return false;
    }
    if position + 1 >= text.len() {
        return false;
    }
    if text[position + 1] == b'\'' {
        return true;
    }
    let mut cursor = position + 1;
    if text[cursor] != b' ' && text[cursor] != b'\t' {
        return false;
    }
    while cursor < text.len() && matches!(text[cursor], b' ' | b'\t') {
        cursor += 1;
    }
    cursor < text.len() && text[cursor].is_ascii_lowercase()
}

fn extract_multiple_choice(case: &EvalCase, text: &[u8]) -> ExtractionResult {
    let visible = visible_text(text);
    let marker = last_answer_marker(visible);
    let window = if marker.is_some() { answer_window(visible, 160) } else { visible };
    // Letters compare as C++ signed chars: 'A' + choices - 1 wraps, and bytes
    // from 0x80 are negative, so they are never candidates.
    let maximum = (65usize.wrapping_add(case.choices.len()).wrapping_sub(1)) as u8 as i8;
    let mut candidates: Vec<(u8, usize)> = Vec::new();
    for index in 0..window.len() {
        let upper = window[index].to_ascii_uppercase();
        let candidate = upper as i8;
        if candidate < b'A' as i8 || candidate > maximum {
            continue;
        }
        let before = if index == 0 { 0 } else { window[index - 1] };
        let after = window.get(index + 1).copied().unwrap_or(0);
        if !is_letter_boundary(before)
            || !is_letter_boundary(after)
            || looks_like_leading_prose(window, index, upper)
            || has_negation_cue(window, index)
        {
            continue;
        }
        candidates.push((upper, index));
    }
    let (Some(&first), Some(&last)) = (candidates.first(), candidates.last()) else {
        return ExtractionResult::none();
    };
    let selected = if marker.is_some() { first.0 } else { last.0 };
    for &(candidate, position) in &candidates {
        if candidate == selected {
            continue;
        }
        let selected_position = if marker.is_some() { first.1 } else { position };
        let begin = selected_position.min(position);
        let end = selected_position.max(position);
        let between = window[begin..end].to_ascii_lowercase();
        if contains(&between, b" or ") || contains(&between, b"/") || contains(&between, b" and ") {
            return ExtractionResult::ambiguous();
        }
    }
    ExtractionResult::found(char::from(selected).to_string())
}

/// Drops `,` and `$`, a `+`, leading zeros and the sign of zero.
fn normalize_integer(value: &[u8]) -> Vec<u8> {
    let value: Vec<u8> =
        value.iter().copied().filter(|&byte| byte != b',' && byte != b'$').collect();
    let mut negative = false;
    let mut start = 0;
    if let Some(&sign @ (b'-' | b'+')) = value.first() {
        negative = sign == b'-';
        start = 1;
    }
    while start + 1 < value.len() && value[start] == b'0' {
        start += 1;
    }
    let mut normalized = value.get(start..).unwrap_or_default().to_vec();
    if negative && normalized != b"0" {
        normalized.insert(0, b'-');
    }
    normalized
}

/// Every signed integer (digits and commas) with its position.
fn integers(text: &[u8]) -> Vec<(Vec<u8>, usize)> {
    let mut values = Vec::new();
    let mut index = 0;
    while index < text.len() {
        let start = index;
        if matches!(text[index], b'-' | b'+') && text.get(index + 1).is_some_and(u8::is_ascii_digit)
        {
            index += 1;
        }
        if !text[index].is_ascii_digit() {
            index += 1;
            continue;
        }
        while index < text.len() && (text[index].is_ascii_digit() || text[index] == b',') {
            index += 1;
        }
        values.push((normalize_integer(&text[start..index]), start));
    }
    values
}

fn extract_integer(text: &[u8]) -> ExtractionResult {
    let visible = visible_text(text);
    let marker = last_answer_marker(visible);
    let mut window = if marker.is_some() { answer_window(visible, 200) } else { visible };
    let equals = window.iter().rposition(|&byte| byte == b'=');
    if let Some(equals) = equals {
        window = &window[equals + 1..];
    }
    let values = integers(window);
    let (Some(first), Some(last)) = (values.first(), values.last()) else {
        return ExtractionResult::none();
    };
    if values.len() > 1 {
        let lower = window.to_ascii_lowercase();
        if contains(&lower, b" or ") || contains(&lower, b"/") {
            return ExtractionResult::ambiguous();
        }
    }
    let answer = if marker.is_some() || equals.is_some() { &first.0 } else { &last.0 };
    ExtractionResult::found(String::from_utf8_lossy(answer).into_owned())
}

/// C++ `std::from_chars` into an `int`: an optional `-` (only when `signed`)
/// and digits. Returns the value, or `None` when no digits follow or the
/// value does not fit, and the end of the matched digits.
fn parse_int(text: &[u8], start: usize, signed: bool) -> (Option<i32>, usize) {
    let mut cursor = start;
    let negative = signed && text.get(cursor) == Some(&b'-');
    if negative {
        cursor += 1;
    }
    let digits_start = cursor;
    while cursor < text.len() && text[cursor].is_ascii_digit() {
        cursor += 1;
    }
    if cursor == digits_start {
        return (None, start);
    }
    let mut value: i64 = 0;
    for &digit in &text[digits_start..cursor] {
        value = value.saturating_mul(10).saturating_add(i64::from(digit - b'0'));
    }
    if negative {
        value = -value;
    }
    (i32::try_from(value).ok(), cursor)
}

/// The sorted set of lines named by numbers and `a-b` ranges.
fn parse_line_set(text: &[u8]) -> Vec<i32> {
    let mut lines = BTreeSet::new();
    let mut index = 0;
    while index < text.len() {
        if !text[index].is_ascii_digit() {
            index += 1;
            continue;
        }
        let (Some(mut first), end) = parse_int(text, index, false) else {
            index += 1;
            continue;
        };
        index = end;
        let mut last = first;
        let mut cursor = index;
        while cursor < text.len() && is_space(text[cursor]) {
            cursor += 1;
        }
        if text.get(cursor) == Some(&b'-') {
            cursor += 1;
            while cursor < text.len() && is_space(text[cursor]) {
                cursor += 1;
            }
            match parse_int(text, cursor, true) {
                (Some(value), end) => {
                    last = value;
                    index = end;
                }
                (None, _) => last = first,
            }
        }
        if first > last {
            std::mem::swap(&mut first, &mut last);
        }
        let mut line = i64::from(first);
        while line <= i64::from(last) && line < 100_000 {
            lines.insert(line as i32);
            line += 1;
        }
    }
    lines.into_iter().collect()
}

fn format_line_set(lines: &[i32]) -> String {
    lines.iter().map(i32::to_string).collect::<Vec<_>>().join(",")
}

fn extract_line_spec(text: &[u8]) -> ExtractionResult {
    let lines = parse_line_set(answer_window(text, 240));
    if lines.is_empty() {
        return ExtractionResult::none();
    }
    ExtractionResult::found(format_line_set(&lines))
}

/// The answer `text` gives for `case`.
pub fn extract_answer(case: &EvalCase, text: &[u8]) -> ExtractionResult {
    match case.kind {
        AnswerKind::MultipleChoice => extract_multiple_choice(case, text),
        AnswerKind::Integer => extract_integer(text),
        AnswerKind::LineSpec => extract_line_spec(text),
    }
}

/// Whether `extracted` is the expected answer; every extracted line of a
/// line spec must be an expected one.
pub fn answer_matches(case: &EvalCase, extracted: &[u8]) -> bool {
    match case.kind {
        AnswerKind::LineSpec => {
            let expected = parse_line_set(case.answer.as_bytes());
            let actual = parse_line_set(extracted);
            !actual.is_empty() && actual.iter().all(|line| expected.contains(line))
        }
        AnswerKind::Integer => {
            normalize_integer(extracted) == normalize_integer(case.answer.as_bytes())
        }
        AnswerKind::MultipleChoice => extracted == case.answer.as_bytes(),
    }
}

/// Extracts and grades the answer in `text`.
pub fn grade_answer(case: &EvalCase, text: &[u8]) -> GradeResult {
    let extraction = extract_answer(case, text);
    let passed = extraction.status == ExtractionStatus::Found
        && answer_matches(case, extraction.answer.as_bytes());
    GradeResult { extraction, passed }
}

#[cfg(test)]
#[path = "extract_tests.rs"]
mod tests;
