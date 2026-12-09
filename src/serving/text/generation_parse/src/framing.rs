//! Framing that is removed from content: closer echoes directly after a
//! parsed call, and a client envelope naming a declared tool. Other XML is
//! data.

use crate::config::{Envelope, Tool};
use crate::quote::QuoteTracker;
use crate::text::{NPOS, find, find_byte, find_last_byte, is_space, rfind, trim, trim_trailing};

/// The last of `tags` at or before `stop`, or NPOS when there is none or the
/// last one sits in quoted prose.
fn last_unquoted_tag(
    full: &[u8],
    stop: usize,
    floor: usize,
    tags: &[Vec<u8>],
    quotes: &QuoteTracker,
) -> usize {
    // Search only what the caller can use: a tag starting before `floor` is
    // discarded there.
    let last = last_unquoted_tag_text(full, stop, floor, tags);
    if last == NPOS || quotes.quoted_at(last) {
        return NPOS;
    }
    last
}

fn declared(tag: &[u8], envelope: &Envelope, tools: &[Tool]) -> bool {
    let head = envelope.heads.first().map_or(0, Vec::len);
    let value = &tag[head.min(tag.len())..];
    let Some(&quote) = value.first() else {
        return false;
    };
    if quote != b'"' && quote != b'\'' {
        return false;
    }
    let end = find_byte(value, quote, 1);
    end != NPOS && tools.iter().any(|tool| tool.name.as_bytes() == &value[1..end])
}

/// Find a closed or truncated client envelope whose request context
/// identifies a tool attempt. A bare parameter block is not enough evidence.
#[allow(clippy::too_many_arguments)]
fn block_start(
    full: &[u8],
    stop: usize,
    floor: usize,
    closers: &[Vec<u8>],
    envelope: &Envelope,
    tools: &[Tool],
    after_call: bool,
    quotes: &QuoteTracker,
) -> usize {
    let opening = last_unquoted_tag(full, stop, floor, &envelope.heads, quotes);
    if opening == NPOS {
        return NPOS;
    }
    let tag_end = find_byte(full, b'>', opening);
    if !after_call {
        if tag_end == NPOS || tag_end >= stop {
            return NPOS;
        }
        if !declared(&full[opening..tag_end], envelope, tools) {
            return NPOS;
        }
    }
    let region = trim_trailing(&full[opening..stop]);
    if envelope.closers.iter().any(|closer| region.ends_with(closer)) {
        return opening;
    }
    if !envelope.parameters.iter().any(|parameter| find(region, parameter, 0) != NPOS) {
        return NPOS;
    }
    if closers.iter().any(|closer| find(region, closer, 0) != NPOS) {
        return NPOS;
    }
    opening
}

/// The content of `full[begin, end)`. With request context only: a closer
/// echo directly after a parsed call (`after_call`), or a client envelope
/// naming a declared tool, is removed. A dialect without closers removes
/// nothing.
#[allow(clippy::too_many_arguments)]
pub fn content_before<'a>(
    full: &'a [u8],
    begin: usize,
    end: usize,
    closers: &[Vec<u8>],
    envelope: &Envelope,
    quotes: &QuoteTracker,
    tools: &[Tool],
    after_call: bool,
) -> &'a [u8] {
    let stop = end.min(full.len());
    let mut begin = begin;
    if stop <= begin {
        return &[];
    }
    if closers.is_empty() {
        return &full[begin..stop];
    }
    if after_call {
        let mut cursor = begin;
        let mut removed = false;
        while cursor < stop {
            while cursor < stop && is_space(full[cursor]) {
                cursor += 1;
            }
            let tag = closers.iter().find(|closer| full[cursor..stop].starts_with(closer));
            match tag {
                Some(tag) if !quotes.quoted_at(cursor) => {
                    cursor += tag.len();
                    removed = true;
                }
                _ => break,
            }
        }
        if removed {
            begin = cursor;
        }
    }
    let slice = &full[begin..stop];
    // The newline a model writes between or after its calls is layout, not a
    // reply: a turn of parallel calls would otherwise carry content "\n"
    // (#673).
    if after_call && trim(slice).is_empty() {
        return &[];
    }
    let adjacent =
        after_call && envelope.heads.first().is_some_and(|head| trim(slice).starts_with(head));
    let block = block_start(full, stop, begin, closers, envelope, tools, adjacent, quotes);
    if block != NPOS {
        return trim_trailing(&full[begin..block]);
    }
    slice
}

/// The last envelope head a stream has found so far, by text alone, and how
/// far it searched: each later call searches only the bytes after that, so
/// a held envelope's rest is searched once, not again for every piece.
#[derive(Debug, Clone, Copy)]
pub struct HeadScan {
    last: usize,
    searched: usize,
    /// Bytes searched, for the tests.
    #[cfg(test)]
    bytes: usize,
}

impl Default for HeadScan {
    fn default() -> Self {
        Self {
            last: NPOS,
            searched: 0,
            #[cfg(test)]
            bytes: 0,
        }
    }
}

impl HeadScan {
    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// This scan, to continue for a search that stops at `end`, when the
    /// last head it found ends there or earlier. Every head before it was
    /// searched already. Otherwise None: a search must start again.
    pub fn until(&self, full: &[u8], end: usize, heads: &[Vec<u8>]) -> Option<Self> {
        let fits = self.last == NPOS
            || heads
                .iter()
                .any(|head| self.last + head.len() <= end && full[self.last..].starts_with(head));
        fits.then_some(*self)
    }

    /// `last_unquoted_tag(full, end, floor, heads, quotes)`. `end` and
    /// `floor` never fall between calls, and the bytes before `end` never
    /// change.
    fn last_unquoted(
        &mut self,
        full: &[u8],
        end: usize,
        floor: usize,
        heads: &[Vec<u8>],
        quotes: &QuoteTracker,
    ) -> usize {
        let from = floor.max(self.searched).min(end);
        #[cfg(test)]
        {
            self.bytes += end - from;
        }
        let found = last_unquoted_tag_text(full, end, from, heads);
        if found != NPOS {
            self.last = found;
        }
        // A head that starts this close to `end` may not have arrived whole.
        let longest = heads.iter().map(Vec::len).max().unwrap_or(1);
        self.searched = self.searched.max((end + 1).saturating_sub(longest));
        if self.last == NPOS || self.last < floor || quotes.quoted_at(self.last) {
            return NPOS;
        }
        self.last
    }
}

/// The last of `tags` in `full[floor, stop)`, quoted or not, or NPOS.
fn last_unquoted_tag_text(full: &[u8], stop: usize, floor: usize, tags: &[Vec<u8>]) -> usize {
    if stop <= floor {
        return NPOS;
    }
    let window = &full[floor..stop];
    let mut last = NPOS;
    for tag in tags {
        let found = rfind(window, tag);
        if found != NPOS && (last == NPOS || found > last) {
            last = found;
        }
    }
    if last == NPOS { NPOS } else { floor + last }
}

/// Hold only a possible client envelope. A declared-tool head must stay
/// pending until final parsing decides whether it is quoted documentation or
/// framing. `scan` remembers what earlier calls searched: pass the same one
/// while `end` and `floor` only grow, or a new one.
#[allow(clippy::too_many_arguments)]
pub fn hold(
    full: &[u8],
    end: usize,
    floor: usize,
    closers: &[Vec<u8>],
    envelope: &Envelope,
    quotes: &QuoteTracker,
    tools: &[Tool],
    scan: &mut HeadScan,
) -> usize {
    if closers.is_empty() {
        return 0;
    }
    let mut held = 0;
    if end > 0 {
        // Hold only a suffix that can still become admitted framing. A bare
        // comparison such as "3 < 5" is already prose once the space arrives.
        // A suffix longer than every head can match none: look no further
        // back than that.
        let longest = envelope.heads.iter().map(Vec::len).max().unwrap_or(0);
        let lowest = floor.max(end.saturating_sub(longest));
        let open = if lowest < end { find_last_byte(&full[lowest..end], b'<', NPOS) } else { NPOS };
        if open != NPOS && !quotes.quoted_at(lowest + open) {
            let suffix = &full[lowest + open..end];
            if envelope.heads.iter().any(|head| head.starts_with(suffix)) {
                held = suffix.len();
            }
        }
    }
    let opening = scan.last_unquoted(full, end, floor, &envelope.heads, quotes);
    if opening != NPOS {
        let tag_end = find_byte(full, b'>', opening);
        if tag_end == NPOS || tag_end >= end || declared(&full[opening..tag_end], envelope, tools) {
            held = held.max(end - opening);
        }
    }
    // The separator before framing is removed with it. Keep trailing
    // whitespace undecided until the next piece establishes whether it
    // introduces prose or a held tag, rather than streaming a separator we
    // cannot retract later.
    let ready = &full[floor..end - held];
    held += ready.len() - trim_trailing(ready).len();
    held
}
