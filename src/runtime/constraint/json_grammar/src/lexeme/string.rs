//! JSON strings and raw text that satisfy lengths, a pattern and a format.
//! Every admitted prefix has an accepted continuation.

use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use gufo_json::Value;

use crate::error::{Result, empty};
use crate::json;
use crate::keyword::Keyword;
use crate::number::Match;
use crate::pattern::Pattern;
use crate::regex::{DEAD, UnicodeSets};
use crate::string;
use crate::work::{self, Work};

/// The string keywords of a schema, in the order of `string::KEYWORDS`.
#[derive(Debug, Clone, Copy)]
pub struct StringKeywords<'a> {
    values: [Keyword<'a>; 4],
    /// The number of members of their schema, which decides what reading it
    /// costs.
    pub members: usize,
}

impl<'a> StringKeywords<'a> {
    pub const ANY: Self = Self { values: [Keyword::Absent; 4], members: 0 };

    pub fn pattern(pattern: &'a [u8]) -> Self {
        let mut keywords = Self::ANY;
        keywords.values[2] = Keyword::String(pattern);
        keywords.members = 1;
        keywords
    }

    pub fn of(schema: &'a Value) -> Self {
        Self {
            values: string::KEYWORDS.map(|key| Keyword::read(schema.get(key), "")),
            members: json::size(schema),
        }
    }

    /// Whether they name a format this compiler does not know.
    pub fn has_unknown_format(&self) -> bool {
        matches!(self.values[3], Keyword::String(name) if string::format(name).is_err())
    }

    pub fn without_format(mut self) -> Self {
        if !matches!(self.values[3], Keyword::Absent) {
            self.values[3] = Keyword::Absent;
            self.members -= 1;
        }
        self
    }

    /// Whether `schema` has any of them.
    pub fn constrain(schema: &Value) -> bool {
        json::has_any(schema, &string::KEYWORDS)
    }
}

/// The last compiled patterns, which several grammars of one tool compile in
/// turn, and the work left for their schema.
#[derive(Debug, Default)]
pub struct PatternCache {
    last: RefCell<Option<Cached>>,
    pub work: Work,
}

#[derive(Debug)]
struct Cached {
    patterns: Vec<Vec<u8>>,
    maximum: u32,
    compiled: Arc<Pattern>,
}

impl PatternCache {
    pub fn within(work: Work) -> Self {
        Self { last: RefCell::default(), work }
    }

    fn compile(
        &self,
        patterns: Vec<Vec<u8>>,
        maximum: u32,
        sets: &dyn UnicodeSets,
    ) -> Result<Arc<Pattern>> {
        if let Some(cached) = &*self.last.borrow()
            && cached.maximum == maximum
            && cached.patterns == patterns
        {
            return Ok(Arc::clone(&cached.compiled));
        }
        let borrowed: Vec<&[u8]> = patterns.iter().map(Vec::as_slice).collect();
        let compiled = self.work.lend(|left| Pattern::compile(&borrowed, maximum, sets, left))?;
        let compiled = Arc::new(compiled);
        *self.last.borrow_mut() =
            Some(Cached { patterns, maximum, compiled: Arc::clone(&compiled) });
        Ok(compiled)
    }
}

/// What the next byte belongs to.
mod phase {
    pub const BODY: u32 = 0;
    pub const ESCAPE: u32 = 1;
    pub const HEX: u32 = 2;
    pub const LOW_SLASH: u32 = 3;
    pub const LOW_U: u32 = 4;
    pub const LOW_HEX: u32 = 5;
    pub const UTF8: u32 = 6;
}

/// Canonical progress through a string. A completed character does not retain
/// its spelling, so literal and escaped Unicode share cached transitions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Scan {
    state: u32,
    count: u32,
    value: u32,
    extra: u32,
    phase: u32,
}

const SCAN_BYTES: usize = 20;

impl Scan {
    fn load(bytes: &[u8]) -> Self {
        let mut words = bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word));
        let mut next = || words.next().unwrap_or(0);
        Self { state: next(), count: next(), value: next(), extra: next(), phase: next() }
    }

    fn bytes(&self) -> [u8; SCAN_BYTES] {
        let mut bytes = [0; SCAN_BYTES];
        let words = [self.state, self.count, self.value, self.extra, self.phase];
        for (slot, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *slot = word.to_le_bytes();
        }
        bytes
    }
}

/// The decoded strings admitted between the quotes.
#[derive(Debug)]
struct Contents {
    minimum: u32,
    maximum: u32,
    maximum_suffix: u32,
    /// No pattern: characters only count.
    scalar_only: bool,
    pattern: Arc<Pattern>,
}

const OPEN: Match = Match { prefix: true, complete: false };
const REFUSED: Match = Match { prefix: false, complete: false };

impl Contents {
    fn new(
        keywords: &StringKeywords<'_>,
        cache: Option<&PatternCache>,
        sets: &dyn UnicodeSets,
    ) -> Result<Self> {
        static ANY: OnceLock<Arc<Pattern>> = OnceLock::new();
        let plan = string::plan(&keywords.values)?;
        let patterns: Vec<Vec<u8>> =
            plan.patterns.into_iter().flatten().map(|pattern| pattern.into_owned()).collect();
        let scalar_only = patterns.is_empty();
        let pattern = if !scalar_only {
            cache.unwrap_or(&PatternCache::default()).compile(patterns, plan.maximum, sets)?
        } else if let Some(any) = ANY.get() {
            Arc::clone(any)
        } else {
            let any =
                Arc::new(Pattern::compile(&[], u32::MAX, sets, &mut work::MAX_SCHEMA.clone())?);
            Arc::clone(ANY.get_or_init(|| any))
        };
        if !pattern.can_finish(Pattern::START, plan.minimum, plan.maximum) {
            return empty("string predicates and lengths have no matching value");
        }
        Ok(Self {
            minimum: plan.minimum,
            maximum: plan.maximum,
            maximum_suffix: pattern.maximum_suffix(),
            scalar_only,
            pattern,
        })
    }

    fn can_close(&self, scan: &Scan) -> bool {
        scan.phase == phase::BODY
            && scan.count >= self.minimum
            && self.pattern.accepting(scan.state)
    }

    fn canonicalize(&self, scan: &mut Scan, token_bytes: usize) {
        // A token can complete at most one character per byte. If even its
        // longest accepting suffix fits, the upper bound cannot affect its
        // mask.
        let window = token_bytes + self.maximum_suffix as usize;
        if self.scalar_only
            && scan.count < self.minimum
            && (self.minimum - scan.count) as usize > token_bytes
        {
            // No token can reach the minimum or close this string yet, and
            // without a pattern every continuation can still finish.
            scan.count = 0;
        } else if scan.count >= self.minimum && (self.maximum - scan.count) as usize >= window {
            scan.count = self.minimum;
        }
    }

    fn advance(&self, scan: &mut Scan, byte: u8) -> Match {
        let open = match scan.phase {
            phase::BODY if byte == b'"' => {
                return Match { prefix: false, complete: self.can_close(scan) };
            }
            phase::BODY => self.body(scan, byte),
            phase::ESCAPE => self.escape(scan, byte),
            phase::LOW_SLASH => {
                scan.phase = phase::LOW_U;
                byte == b'\\'
            }
            phase::LOW_U => {
                scan.phase = phase::LOW_HEX;
                scan.extra = (scan.value << 8) | 4;
                scan.value = 0;
                byte == b'u'
            }
            phase::HEX | phase::LOW_HEX => match char::from(byte).to_digit(16) {
                Some(digit) if self.scalar_only => self.count_hex(scan, digit),
                Some(digit) => self.hex(scan, digit),
                None => false,
            },
            phase::UTF8 if self.scalar_only => self.count_utf8(scan, byte),
            phase::UTF8 => self.utf8(scan, byte),
            _ => false,
        };
        if open && (scan.phase == phase::BODY || self.pending(scan)) { OPEN } else { REFUSED }
    }

    fn body(&self, scan: &mut Scan, byte: u8) -> bool {
        let width = match byte {
            b'\\' => {
                scan.phase = phase::ESCAPE;
                return true;
            }
            0..0x20 => return false,
            0x20..0x80 => return self.character(scan, u32::from(byte)),
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => return false,
        };
        scan.phase = phase::UTF8;
        if self.scalar_only {
            // Only the range of the next byte matters.
            let low: u32 = match byte {
                0xe0 => 0xa0,
                0xf0 => 0x90,
                _ => 0x80,
            };
            let high: u32 = match byte {
                0xed => 0x9f,
                0xf4 => 0x8f,
                _ => 0xbf,
            };
            scan.value = (low << 8) | high;
            scan.extra = width - 1;
        } else {
            scan.value = u32::from(byte) & ((1 << (7 - width)) - 1);
            scan.extra = (width << 8) | (width - 1);
        }
        true
    }

    fn escape(&self, scan: &mut Scan, byte: u8) -> bool {
        let decoded = match byte {
            b'u' => {
                scan.phase = phase::HEX;
                scan.extra = 4;
                return true;
            }
            b'"' | b'\\' | b'/' => byte,
            b'b' => 0x08,
            b'f' => 0x0c,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            _ => return false,
        };
        self.character(scan, u32::from(decoded))
    }

    /// A hexadecimal digit where only surrogate pairs matter.
    fn count_hex(&self, scan: &mut Scan, digit: u32) -> bool {
        let remaining = scan.extra & 0xff;
        if scan.phase == phase::LOW_HEX {
            if (remaining == 4 && digit != 13) || (remaining == 3 && digit < 12) {
                return false;
            }
        } else if remaining == 4 {
            scan.value = u32::from(digit == 13);
        } else if remaining == 3 && scan.value == 1 {
            if digit >= 12 {
                return false;
            }
            scan.value = if digit >= 8 { 2 } else { 0 };
        }
        scan.extra -= 1;
        if scan.extra & 0xff != 0 {
            return true;
        }
        if scan.phase == phase::HEX && scan.value == 2 {
            scan.value = 0xd800;
            scan.phase = phase::LOW_SLASH;
            return true;
        }
        self.character(scan, 0)
    }

    fn hex(&self, scan: &mut Scan, digit: u32) -> bool {
        scan.value = (scan.value << 4) | digit;
        scan.extra -= 1;
        if scan.extra & 0xff != 0 {
            return true;
        }
        let mut cp = scan.value;
        if scan.phase == phase::LOW_HEX {
            if !(0xdc00..=0xdfff).contains(&cp) {
                return false;
            }
            cp = 0x10000 + ((scan.extra >> 8) - 0xd800) * 1024 + cp - 0xdc00;
        } else if (0xd800..=0xdbff).contains(&cp) {
            scan.phase = phase::LOW_SLASH;
            scan.extra = 0;
            return true;
        }
        self.character(scan, cp)
    }

    /// A UTF-8 continuation byte where only its validity matters.
    fn count_utf8(&self, scan: &mut Scan, byte: u8) -> bool {
        if u32::from(byte) < (scan.value >> 8) || u32::from(byte) > (scan.value & 0xff) {
            return false;
        }
        scan.extra -= 1;
        if scan.extra == 0 {
            return self.character(scan, 0);
        }
        scan.value = (0x80 << 8) | 0xbf;
        true
    }

    fn utf8(&self, scan: &mut Scan, byte: u8) -> bool {
        if !(0x80..=0xbf).contains(&byte) {
            return false;
        }
        scan.value = (scan.value << 6) | u32::from(byte & 0x3f);
        scan.extra -= 1;
        if scan.extra & 0xff != 0 {
            return true;
        }
        scan.value >= least_of_width(scan.extra >> 8) && self.character(scan, scan.value)
    }

    fn remaining_minimum(&self, count: u32) -> u32 {
        self.minimum.saturating_sub(count)
    }

    /// Completes the character `cp`; false when the string cannot hold it.
    fn character(&self, scan: &mut Scan, cp: u32) -> bool {
        if scan.count == self.maximum || cp > 0x10ffff || (0xd800..=0xdfff).contains(&cp) {
            return false;
        }
        let count = scan.count + 1;
        if !self.scalar_only {
            let next = self.pattern.advance(scan.state, cp);
            let remaining = self.maximum - count;
            // Every live state can finish within `maximum_suffix`.
            if next == DEAD
                || ((count < self.minimum || remaining < self.maximum_suffix)
                    && !self.pattern.can_finish(next, self.remaining_minimum(count), remaining))
            {
                return false;
            }
            scan.state = next;
        }
        scan.count = if self.maximum == u32::MAX { count.min(self.minimum) } else { count };
        scan.value = 0;
        scan.extra = 0;
        scan.phase = phase::BODY;
        true
    }

    /// Whether some character in `first..=last` continues the string.
    fn admits(&self, scan: &Scan, first: u32, last: u32) -> bool {
        if first > last || scan.count == self.maximum {
            return false;
        }
        let count = scan.count + 1;
        self.pattern.can_advance(
            scan.state,
            first,
            last,
            self.remaining_minimum(count),
            self.maximum - count,
        )
    }

    /// Whether the character being spelled can still become an admitted one.
    fn pending(&self, scan: &Scan) -> bool {
        if self.scalar_only {
            return scan.count < self.maximum;
        }
        let digits = scan.extra & 0xff;
        // The values whose spelling begins like this one.
        let span = |bits: u32| {
            let first = scan.value << (bits * digits);
            (first, first + ((1 << (bits * digits)) - 1))
        };
        // The characters above U+FFFF with this high surrogate.
        let pairs = |high: u32| 0x10000 + (high - 0xd800) * 1024;
        match scan.phase {
            phase::ESCAPE => self.admits(scan, 0, 0x10ffff),
            phase::UTF8 => {
                let (first, last) = span(6);
                let least = least_of_width(scan.extra >> 8);
                self.admits(scan, first.max(least), last.min(0x10ffff))
            }
            phase::LOW_SLASH | phase::LOW_U => {
                let first = pairs(scan.value);
                self.admits(scan, first, first + 1023)
            }
            phase::LOW_HEX => {
                let (first, last) = span(4);
                let (low, high) = (first.max(0xdc00), last.min(0xdfff));
                let base = pairs(scan.extra >> 8);
                low <= high && self.admits(scan, base + low - 0xdc00, base + high - 0xdc00)
            }
            _ => {
                let (first, last) = span(4);
                self.admits(scan, first, last.min(0xd7ff))
                    || self.admits(scan, first.max(0xe000), last)
                    || (first <= 0xdbff
                        && last >= 0xd800
                        && self.admits(
                            scan,
                            pairs(first.max(0xd800)),
                            pairs(last.min(0xdbff)) + 1023,
                        ))
            }
        }
    }
}

/// The least codepoint UTF-8 spells with `width` bytes.
const fn least_of_width(width: u32) -> u32 {
    match width {
        2 => 0x80,
        3 => 0x800,
        _ => 0x10000,
    }
}

/// A JSON string literal, from quote to quote.
#[derive(Debug)]
pub struct QuotedString(Contents);

impl QuotedString {
    pub fn new(
        keywords: &StringKeywords<'_>,
        cache: Option<&PatternCache>,
        sets: &dyn UnicodeSets,
    ) -> Result<Self> {
        Ok(Self(Contents::new(keywords, cache, sets)?))
    }

    pub fn advance(&self, state: &mut Vec<u8>, byte: u8) -> Match {
        if state.is_empty() {
            if byte != b'"' {
                return REFUSED;
            }
            state.extend_from_slice(&Scan::default().bytes());
            return OPEN;
        }
        let mut scan = Scan::load(state);
        let result = self.0.advance(&mut scan, byte);
        if result.prefix {
            state.copy_from_slice(&scan.bytes());
        }
        result
    }

    pub fn canonicalize(&self, state: &mut [u8], token_bytes: usize) {
        if !state.is_empty() {
            let mut scan = Scan::load(state);
            self.0.canonicalize(&mut scan, token_bytes);
            state.copy_from_slice(&scan.bytes());
        }
    }
}

/// Raw UTF-8 text of a native tool argument, up to a delimiter the enclosing
/// grammar supplies. Quotes and backslashes are literal data.
#[derive(Debug)]
pub struct RawString {
    contents: Contents,
    delimiter: Vec<u8>,
    /// Knuth-Morris-Pratt links of the delimiter.
    failure: Vec<usize>,
    /// Whether text that ends in this much of the delimiter may end there:
    /// the first delimiter must begin after the value, not inside a trailing
    /// prefix, or a value would admit two closers.
    can_close: Vec<bool>,
}

impl RawString {
    pub fn new(
        keywords: &StringKeywords<'_>,
        delimiter: &[u8],
        cache: Option<&PatternCache>,
        sets: &dyn UnicodeSets,
    ) -> Result<Self> {
        let mut raw = Self {
            contents: Contents::new(keywords, cache, sets)?,
            delimiter: delimiter.to_vec(),
            failure: vec![0; delimiter.len()],
            can_close: vec![true; delimiter.len()],
        };
        for i in 1..delimiter.len() {
            raw.failure[i] = raw.advance_delimiter(raw.failure[i - 1], delimiter[i]);
        }
        // Whether the first delimiter in its own first `i` bytes followed by a
        // delimiter is that second one.
        for i in 1..delimiter.len() {
            let (mut matched, mut read) = (i, 0);
            while matched < delimiter.len() {
                matched = raw.advance_delimiter(matched, delimiter[read]);
                read += 1;
            }
            raw.can_close[i] = read == delimiter.len();
        }
        Ok(raw)
    }

    pub fn accepts_empty(&self) -> bool {
        self.contents.can_close(&Scan::default())
    }

    /// The progress through the delimiter is one byte for the usual short
    /// tags, and precedes the progress through the text.
    fn matched_bytes(&self) -> usize {
        if self.delimiter.len() <= 256 { 1 } else { size_of::<usize>() }
    }

    fn load(&self, state: &[u8]) -> (usize, Scan) {
        let Some((matched, scan)) = state.split_at_checked(self.matched_bytes()) else {
            return (0, Scan::default());
        };
        let matched = matched.iter().rev().fold(0, |n, &byte| (n << 8) | usize::from(byte));
        (matched, Scan::load(scan))
    }

    fn store(&self, state: &mut Vec<u8>, matched: usize, scan: &Scan) {
        state.clear();
        state.extend_from_slice(&matched.to_le_bytes()[..self.matched_bytes()]);
        state.extend_from_slice(&scan.bytes());
    }

    fn advance_delimiter(&self, mut matched: usize, byte: u8) -> usize {
        while matched != 0 && self.delimiter[matched] != byte {
            matched = self.failure[matched - 1];
        }
        matched + usize::from(self.delimiter[matched] == byte)
    }

    pub fn advance(&self, state: &mut Vec<u8>, byte: u8) -> Match {
        if self.delimiter.is_empty() {
            return REFUSED;
        }
        let (matched, mut scan) = self.load(state);
        let matched = self.advance_delimiter(matched, byte);
        if matched == self.delimiter.len() {
            return REFUSED;
        }
        // The contents read JSON, so bytes that JSON escapes are escaped here.
        let open = match byte {
            b'"' | b'\\' => {
                self.contents.advance(&mut scan, b'\\').prefix
                    && self.contents.advance(&mut scan, byte).prefix
            }
            0..0x20 => {
                let digit = |value: u8| b"0123456789abcdef"[usize::from(value)];
                [b'\\', b'u', b'0', b'0', digit(byte >> 4), digit(byte & 15)]
                    .iter()
                    .all(|&part| self.contents.advance(&mut scan, part).prefix)
            }
            _ => self.contents.advance(&mut scan, byte).prefix,
        };
        if !open {
            return REFUSED;
        }
        self.store(state, matched, &scan);
        Match { prefix: true, complete: self.can_close[matched] && self.contents.can_close(&scan) }
    }

    pub fn canonicalize(&self, state: &mut [u8], token_bytes: usize) {
        if !state.is_empty() {
            let (_, mut scan) = self.load(state);
            self.contents.canonicalize(&mut scan, token_bytes);
            state[self.matched_bytes()..].copy_from_slice(&scan.bytes());
        }
    }
}

/// Where `needle` first occurs in `text`.
pub fn find(text: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    text.windows(needle.len()).position(|window| window == needle)
}
