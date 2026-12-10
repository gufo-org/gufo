//! The streamed text filter (`StreamingTextFilter`): separates reasoning
//! from content as pieces arrive, holds back bytes that may still open a
//! reasoning close, a call marker or client framing, and switches to tool
//! mode at the first call marker.

use super::utf8::Decoder;
use crate::config::{Config, Error, Initial, Mode};
use crate::events::{Event, Sink, Span};
use crate::framing::{HeadScan, content_before, hold};
use crate::markers::{earliest, held_prefix, is_prefix, reasoning_tool};
use crate::parse::append_spans;
use crate::quote::{Provisional, QuoteTracker};
use crate::reasoning::after_separator;
use crate::text::{NPOS, find, find_byte, is_space, offset_in, trim};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Initial,
    Thinking,
    Content,
}

/// The bytes streamed so far, for the final tail.
#[derive(Debug, Default)]
struct Emitted {
    reasoning: Vec<u8>,
    content: usize,
}

impl Emitted {
    fn mapped(
        &mut self,
        sink: &mut dyn Sink,
        piece: &[u8],
        reasoning: bool,
        spans: &[Span],
    ) -> Result<(), Error> {
        if reasoning {
            self.reasoning.try_reserve(piece.len())?;
        }
        let event = if reasoning {
            Event::ReasoningDelta { text: piece, spans }
        } else {
            Event::ContentDelta { text: piece, spans }
        };
        if !sink.event(event) {
            return Err(Error::Stopped);
        }
        if reasoning {
            self.reasoning.extend_from_slice(piece);
        } else {
            self.content += piece.len();
        }
        Ok(())
    }

    /// `offset` locates `piece` in the response, when known.
    fn emit(
        &mut self,
        sink: &mut dyn Sink,
        piece: &[u8],
        reasoning: bool,
        offset: Option<usize>,
    ) -> Result<(), Error> {
        match offset {
            None => self.mapped(sink, piece, reasoning, &[]),
            Some(begin) => {
                self.mapped(sink, piece, reasoning, &[Span { begin, size: piece.len() }])
            }
        }
    }
}

fn append(buffer: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Error> {
    buffer.try_reserve(bytes.len())?;
    buffer.extend_from_slice(bytes);
    Ok(())
}

#[derive(Debug)]
pub struct Filter {
    decoder: Decoder,
    piece: Vec<u8>,
    raw: Vec<u8>,
    pending: Vec<u8>,
    hidden: Vec<u8>,
    state: State,
    tool_mode: bool,
    raw_content: bool,
    tool_only: bool,
    recognize_tools: bool,
    structured_started: bool,
    quotes: QuoteTracker,
    emitted: Emitted,
    trim_reasoning_separator: bool,
    reasoning_start: bool,
    /// Byte ranges of `raw` the runner emitted as single control tokens; a
    /// delimiter spelling is structural only inside one of them.
    structural: Vec<(usize, usize)>,
    /// True once the backend has reported token identities for this response;
    /// false means legacy spelling-based detection.
    gating: bool,
    /// The last piece arrived: no later byte can reopen a span.
    ended: bool,
    /// The span that only the last bytes close, when it held all of
    /// `pending` after the last piece, with what waits with it (see
    /// `push_decoded`).
    held_by: Option<Provisional>,
    /// A pattern a pass searches for ends in a space or tab.
    blank_patterns: bool,
    /// What the passes over content already searched, so each byte is
    /// searched once however long `pending` waits (see `Scanned`).
    scanned: Scanned,
    /// Passes over `pending`, for the tests.
    #[cfg(test)]
    passes: usize,
    /// Bytes the content passes searched for markers and thoughts, for the
    /// tests; `HeadScan` counts its own.
    #[cfg(test)]
    searched: usize,
    /// Bytes `provisional_extent` searched for envelope heads, for the tests.
    #[cfg(test)]
    extent_searched: std::cell::Cell<usize>,
}

/// Positions in `raw` where the content passes resume their searches. Before
/// them no call marker starts outside quoted prose (a span that only the
/// last bytes close stays searched), and no later thought opens; `heads`
/// keeps the last client envelope head. Content restarts them with its
/// quoting.
#[derive(Debug, Default)]
struct Scanned {
    markers: usize,
    thought: usize,
    heads: HeadScan,
}

/// Where a search for `patterns` that found nothing in `raw` resumes: a
/// match starting later may not have arrived whole.
fn resume(raw: &[u8], patterns: &[Vec<u8>]) -> usize {
    let longest = patterns.iter().map(Vec::len).max().unwrap_or(1);
    (raw.len() + 1).saturating_sub(longest)
}

fn ends_blank(pattern: &[u8]) -> bool {
    matches!(pattern.last(), Some(b' ' | b'\t'))
}

impl Filter {
    pub fn new(config: &Config) -> Self {
        let mut filter = Self {
            decoder: Decoder::default(),
            piece: Vec::new(),
            raw: Vec::new(),
            pending: Vec::new(),
            hidden: Vec::new(),
            state: State::Initial,
            tool_mode: false,
            raw_content: config.mode != Mode::Plain,
            tool_only: config.mode == Mode::ToolOnly,
            recognize_tools: config.recognize_tools(),
            structured_started: false,
            quotes: QuoteTracker::default(),
            emitted: Emitted::default(),
            trim_reasoning_separator: false,
            reasoning_start: false,
            structural: Vec::new(),
            gating: false,
            ended: false,
            held_by: None,
            blank_patterns: ends_blank(&config.reasoning.open)
                || ends_blank(&config.reasoning.close)
                || [
                    &config.markup.markers,
                    &config.markup.reasoning_markers,
                    &config.markup.envelope.heads,
                ]
                .iter()
                .any(|patterns| patterns.iter().any(|pattern| ends_blank(pattern))),
            #[cfg(test)]
            passes: 0,
            #[cfg(test)]
            searched: 0,
            #[cfg(test)]
            extent_searched: std::cell::Cell::new(0),
            scanned: Scanned::default(),
        };
        match config.initial {
            Initial::Reasoning => {
                filter.state = State::Thinking;
                filter.reasoning_start = true;
            }
            Initial::Content | Initial::ContentAfterReasoning => {
                filter.state = State::Content;
                // The prompt closed reasoning: the model writes the separator.
                filter.trim_reasoning_separator = config.initial == Initial::ContentAfterReasoning;
            }
            Initial::Auto => {}
        }
        filter
    }

    /// The decoded response so far.
    /// The structural byte ranges recorded so far, addressing `raw`; None
    /// while the backend reports no token identities (legacy detection).
    pub fn structural(&self) -> Option<&[(usize, usize)]> {
        if self.gating {
            Some(&self.structural)
        } else {
            None
        }
    }

    /// True when the reasoning opener at `skipped` bytes into the pending
    /// window is an emitted control token rather than prose spelling. With no
    /// token identities reported, every opener counts (legacy detection).
    fn opener_is_structural(&self, open: &[u8], skipped: usize) -> bool {
        match self.structural() {
            None => true,
            Some(spans) => {
                let at = self.pending_offset() + skipped;
                crate::text::find_structural(&self.raw, open, at, spans) == at
            }
        }
    }

    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    pub fn in_tools(&self) -> bool {
        self.tool_mode
    }

    #[cfg(test)]
    pub fn passes(&self) -> usize {
        self.passes
    }

    #[cfg(test)]
    pub fn searched(&self) -> usize {
        self.searched + self.scanned.heads.bytes() + self.extent_searched.get()
    }

    /// `pending` always holds a suffix of what the model generated, so the
    /// context of a marker inside it is decided against the whole response.
    fn pending_offset(&self) -> usize {
        self.raw.len() - self.pending.len()
    }

    /// Where the unstreamed bytes of a span that only the last bytes close
    /// begin, or NPOS: there is none, or the response ended and nothing can
    /// reopen it.
    fn provisional_from(&self) -> usize {
        let open = self.quotes.provisional_begin();
        if open == NPOS || self.ended {
            return NPOS;
        }
        open.max(self.pending_offset())
    }

    /// Bytes at the end of `pending` from the opening delimiter of a span
    /// that only the last bytes close. More text can reopen that span, which
    /// makes a call marker or framing tag inside it markup after all, and
    /// streamed bytes cannot be taken back. Prose without a tag reads the
    /// same either way and is not held, nor is anything once the response
    /// ended.
    fn provisional_hold(&self) -> usize {
        let from = self.provisional_from();
        if from == NPOS || find_byte(&self.raw, b'<', from) == NPOS {
            return 0;
        }
        self.raw.len() - from
    }

    /// Under the tool grammar, the bytes at the end of `pending` that wait
    /// for a span that only the last bytes close: from its opening delimiter
    /// back over the client envelope before it, with the separator. Reopened,
    /// the span can hold a call, and the final parse removes the envelope
    /// right before that call as framing. Earlier envelopes of a run stay
    /// content either way.
    fn provisional_extent(&self, config: &Config) -> usize {
        let extent = self.provisional_hold();
        if extent == 0 {
            return 0;
        }
        let markup = &config.markup;
        let end = self.raw.len() - extent;
        // The heads the content passes found serve unless one reaches into
        // the span; otherwise every piece that ends on such a close would
        // search a held envelope's rest again.
        let mut scan =
            self.scanned.heads.until(&self.raw, end, &markup.envelope.heads).unwrap_or_default();
        #[cfg(test)]
        let before = scan.bytes();
        let more = hold(
            &self.raw,
            end,
            self.pending_offset(),
            &markup.closers,
            &markup.envelope,
            &self.quotes,
            &config.tools,
            &mut scan,
        );
        #[cfg(test)]
        self.extent_searched.set(self.extent_searched.get() + scan.bytes() - before);
        (extent + more).min(self.pending.len())
    }

    /// The earliest call marker in `pending` outside quoted prose, as
    /// `earliest` finds it, searching each byte once.
    fn earliest_marker(&mut self, markers: &[Vec<u8>]) -> usize {
        let from = self.pending_offset().max(self.scanned.markers);
        #[cfg(test)]
        {
            self.searched += self.raw.len() - from;
        }
        let found = earliest(&self.raw, markers, &self.quotes, from);
        if found == NPOS {
            // A marker inside a span that only the last bytes close can
            // still turn out unquoted.
            let open = self.quotes.provisional_begin();
            self.scanned.markers = resume(&self.raw, markers).min(open).max(self.scanned.markers);
        }
        found
    }

    /// Where `pending` opens a later thought, or NPOS.
    fn later_thought(&mut self, open: &[u8]) -> usize {
        let offset = self.pending_offset();
        let from = offset.max(self.scanned.thought);
        #[cfg(test)]
        {
            self.searched += self.raw.len() - from;
        }
        let found = find(&self.raw, open, from);
        if found == NPOS {
            let from = (self.raw.len() + 1).saturating_sub(open.len());
            self.scanned.thought = self.scanned.thought.max(from);
            return NPOS;
        }
        found - offset
    }

    /// The bytes at the end of `pending` that `hold` keeps for a client
    /// envelope.
    fn envelope_hold(&mut self, config: &Config) -> usize {
        let markup = &config.markup;
        let offset = self.pending_offset();
        hold(
            &self.raw,
            self.raw.len(),
            offset,
            &markup.closers,
            &markup.envelope,
            &self.quotes,
            &config.tools,
            &mut self.scanned.heads,
        )
    }

    /// Whether a phase boundary at `limit`, a position in `raw`, waits for
    /// more text: a span that only the last bytes close opens before it and
    /// holds a '<' before it. Reopened, that span makes a call marker before
    /// the boundary markup, and the call comes first.
    fn undecided_before(&self, limit: usize) -> bool {
        let from = self.provisional_from();
        from < limit && find_byte(&self.raw, b'<', from) < limit
    }

    /// `structural`: -1 when the backend reports no token identities (legacy
    /// detection), 0 for an ordinary piece, 1 for a piece emitted as a single
    /// control token.
    pub fn push(
        &mut self,
        bytes: &[u8],
        last: bool,
        structural: i32,
        config: &Config,
        sink: &mut dyn Sink,
    ) -> Result<(), Error> {
        let mut piece = std::mem::take(&mut self.piece);
        piece.clear();
        let result = self.push_decoded(bytes, last, structural, config, sink, &mut piece);
        self.piece = piece;
        result
    }

    fn push_decoded(
        &mut self,
        bytes: &[u8],
        last: bool,
        structural: i32,
        config: &Config,
        sink: &mut dyn Sink,
        piece: &mut Vec<u8>,
    ) -> Result<(), Error> {
        if structural >= 0 {
            self.gating = true;
        }
        self.decoder.push(bytes, last, piece)?;
        self.ended = last;
        if structural == 1 && !piece.is_empty() {
            self.structural
                .push((self.raw.len(), self.raw.len() + piece.len()));
        }
        append(&mut self.raw, piece)?;
        self.quotes.append(piece);
        if self.tool_mode {
            return append(&mut self.hidden, piece);
        }
        append(&mut self.pending, piece)?;
        // Spaces or tabs after a closing fence leave its span undecided and
        // change no position's quoting, and no '<' arrives with them. A pass
        // would find nothing the last one did not: a match that takes in
        // these bytes would end in a blank, and no searched pattern does. So
        // the span, with what waits with it, holds all of `pending` again;
        // keep it without searching it once more per piece.
        let held_by = self.held_by.take();
        if held_by.is_some()
            && !last
            && !piece.is_empty()
            && !self.blank_patterns
            && piece.iter().all(|&byte| byte == b' ' || byte == b'\t')
            && self.quotes.provisional_state() == held_by
        {
            self.held_by = held_by;
            return Ok(());
        }
        let open = &config.reasoning.open;
        if self.reasoning_start {
            // A prompt-opened reasoning phase may still emit its opening tag.
            // Match the buffered parser without exposing a split opener as
            // thought.
            if !last && open.starts_with(&self.pending) && self.pending.len() < open.len() {
                return Ok(());
            }
            if self.pending.starts_with(open) {
                self.pending.drain(..open.len());
            }
            self.reasoning_start = false;
        }
        // Content can open a later thought (`Reasoning::repeats`), which then
        // runs through the thinking state again.
        while self.process(config, sink)? {}
        self.held_by = self.held_span(config);
        Ok(())
    }

    /// The span that only the last bytes close, when it holds all of
    /// `pending` in a phase that holds for it: reasoning or content with
    /// tools recognized, or the tool grammar, where what waits with the span
    /// counts too (`provisional_extent`).
    fn held_span(&self, config: &Config) -> Option<Provisional> {
        let holds = match self.state {
            State::Initial => false,
            State::Thinking => self.recognize_tools,
            State::Content => self.tool_only || (self.recognize_tools && !self.raw_content),
        };
        if !holds || self.tool_mode || self.reasoning_start || self.pending.is_empty() {
            return None;
        }
        let held = if self.state == State::Content && self.tool_only {
            self.provisional_extent(config)
        } else {
            self.provisional_hold()
        };
        if held != self.pending.len() {
            return None;
        }
        self.quotes.provisional_state()
    }

    /// One pass over the states; true when content opened a later thought
    /// and the rest of `pending` is reasoning to process.
    fn process(&mut self, config: &Config, sink: &mut dyn Sink) -> Result<bool, Error> {
        #[cfg(test)]
        {
            self.passes += 1;
        }
        let markup = &config.markup;
        let open = &config.reasoning.open;
        let close = &config.reasoning.close;
        if self.state == State::Initial {
            let skipped = self.pending.iter().take_while(|&&byte| is_space(byte)).count();
            let view = &self.pending[skipped..];
            if view.is_empty() {
                return Ok(false);
            }
            if !open.is_empty() && open.starts_with(view) {
                if view == open.as_slice() {
                    // Only an emitted opener token opens reasoning; a spelled
                    // one assembled from ordinary pieces stays prose.
                    if self.opener_is_structural(open, skipped) {
                        self.state = State::Thinking;
                        self.pending.clear();
                    } else {
                        self.state = State::Content;
                    }
                }
                return Ok(false);
            }
            if !open.is_empty() && view.starts_with(open) {
                // A buffered result arrives as one piece: the opening tag
                // together with the reasoning after it.
                if self.opener_is_structural(open, skipped) {
                    self.state = State::Thinking;
                    self.pending.drain(..skipped + open.len());
                } else {
                    self.state = State::Content;
                }
            } else {
                self.state = State::Content;
            }
        }

        if self.state == State::Thinking {
            let offset = self.pending_offset();
            // A close ends reasoning only where the model emitted the token;
            // a spelled close from ordinary pieces is prose. A structural
            // close still waits when it lands in a span the last bytes may
            // reopen, because streamed bytes cannot be taken back.
            let mut think_found =
                crate::text::find_delimiter(&self.raw, close, offset, self.structural());
            if think_found != NPOS && self.recognize_tools && self.undecided_before(think_found) {
                think_found = NPOS;
            }
            let end_pos = if think_found == NPOS { NPOS } else { think_found - offset };
            let thinking_markers =
                if self.raw_content { &markup.reasoning_markers } else { &markup.markers };
            let found = if !self.recognize_tools {
                NPOS
            } else if self.raw_content {
                reasoning_tool(&self.raw, thinking_markers, &self.quotes, offset)
            } else {
                earliest(&self.raw, thinking_markers, &self.quotes, offset)
            };
            let marker = if found == NPOS { NPOS } else { found - offset };
            if marker < end_pos {
                if marker > 0 {
                    self.emitted.emit(sink, &self.pending[..marker], true, None)?;
                }
                self.hidden.clear();
                append(&mut self.hidden, &self.pending[marker..])?;
                self.pending.clear();
                self.tool_mode = true;
                return Ok(false);
            }
            if end_pos != NPOS {
                if end_pos > 0 {
                    self.emitted.emit(sink, &self.pending[..end_pos], true, None)?;
                }
                self.pending.drain(..end_pos + close.len());
                self.state = State::Content;
                self.quotes.reset(&self.raw, offset + end_pos + close.len());
                self.scanned = Scanned::default();
                self.trim_reasoning_separator = true;
            } else {
                let mut held = if self.recognize_tools {
                    held_prefix(&self.raw, self.raw.len(), thinking_markers, &self.quotes)
                } else {
                    0
                };
                held = held.min(self.pending.len());
                if self.recognize_tools {
                    held = held.max(self.provisional_hold());
                }
                for len in (1..=self.pending.len().min(close.len().saturating_sub(1))).rev() {
                    if close.starts_with(&self.pending[self.pending.len() - len..]) {
                        held = held.max(len);
                        break;
                    }
                }
                let ready = self.pending.len() - held;
                if ready > 0 {
                    self.emitted.emit(sink, &self.pending[..ready], true, None)?;
                }
                self.pending.drain(..ready);
                return Ok(false);
            }
        }

        if self.state == State::Content {
            if self.trim_reasoning_separator {
                let content = after_separator(&self.pending, &markup.reasoning_separator).len();
                if content == 0 {
                    self.pending.clear();
                    return Ok(false);
                }
                self.pending.drain(..self.pending.len() - content);
                self.trim_reasoning_separator = false;
            }
            if self.raw_content {
                return self.structured_content(config, sink);
            }
            let offset = self.pending_offset();
            let found =
                if self.recognize_tools { self.earliest_marker(&markup.markers) } else { NPOS };
            let marker = if found == NPOS { NPOS } else { found - offset };
            let repeats = config.reasoning.repeats && !open.is_empty();
            let mut thought = if repeats { self.later_thought(open) } else { NPOS };
            if thought != NPOS && self.recognize_tools && self.undecided_before(offset + thought) {
                thought = NPOS;
            }
            if thought != NPOS && (marker == NPOS || thought < marker) {
                // A later thought: the content before it, then reasoning.
                let prose = if self.recognize_tools {
                    content_before(
                        &self.raw,
                        offset,
                        offset + thought,
                        &markup.closers,
                        &markup.envelope,
                        &self.quotes,
                        &config.tools,
                        false,
                    )
                } else {
                    &self.pending[..thought]
                };
                if !prose.is_empty() {
                    self.emitted.emit(sink, prose, false, Some(offset_in(&self.raw, prose)))?;
                }
                self.pending.drain(..thought + open.len());
                self.state = State::Thinking;
                return Ok(true);
            }
            if marker != NPOS {
                let prose = if self.recognize_tools {
                    content_before(
                        &self.raw,
                        offset,
                        found,
                        &markup.closers,
                        &markup.envelope,
                        &self.quotes,
                        &config.tools,
                        false,
                    )
                } else {
                    &self.pending[..marker]
                };
                if !prose.is_empty() {
                    self.emitted.emit(sink, prose, false, Some(offset_in(&self.raw, prose)))?;
                }
                self.hidden.clear();
                append(&mut self.hidden, &self.pending[marker..])?;
                self.pending.clear();
                self.tool_mode = true;
                return Ok(false);
            }
            let held = if self.recognize_tools {
                held_prefix(&self.raw, self.raw.len(), &markup.markers, &self.quotes)
                    .max(self.envelope_hold(config))
                    .min(self.pending.len())
                    .max(self.provisional_hold())
            } else {
                0
            };
            // Hold an unfinished opener of a later thought.
            let mut held = held;
            if repeats {
                for len in (1..=self.pending.len().min(open.len() - 1)).rev() {
                    if open.starts_with(&self.pending[self.pending.len() - len..]) {
                        held = held.max(len);
                        break;
                    }
                }
            }
            let ready = self.pending.len() - held;
            if ready > 0 {
                self.emitted.emit(sink, &self.pending[..ready], false, Some(offset))?;
            }
            self.pending.drain(..ready);
        }
        Ok(false)
    }

    /// Content under a response format or the tool grammar; true when it
    /// opened a later thought (`Reasoning::repeats`).
    fn structured_content(&mut self, config: &Config, sink: &mut dyn Sink) -> Result<bool, Error> {
        let markup = &config.markup;
        let markers = &markup.markers;
        if self.tool_only {
            let offset = self.pending_offset();
            let found = self.earliest_marker(markers);
            let start = if found == NPOS { NPOS } else { found - offset };
            let open = &config.reasoning.open;
            let repeats = config.reasoning.repeats && !open.is_empty();
            let mut thought = if repeats { self.later_thought(open) } else { NPOS };
            if thought != NPOS && self.undecided_before(offset + thought) {
                thought = NPOS;
            }
            if thought != NPOS && (start == NPOS || thought < start) {
                let prose = content_before(
                    &self.raw,
                    offset,
                    offset + thought,
                    &markup.closers,
                    &markup.envelope,
                    &self.quotes,
                    &config.tools,
                    false,
                );
                if !prose.is_empty() {
                    self.emitted.emit(sink, prose, false, Some(offset_in(&self.raw, prose)))?;
                }
                self.pending.drain(..thought + open.len());
                self.state = State::Thinking;
                return Ok(true);
            }
            if start != NPOS {
                let prose = content_before(
                    &self.raw,
                    offset,
                    found,
                    &markup.closers,
                    &markup.envelope,
                    &self.quotes,
                    &config.tools,
                    false,
                );
                if !prose.is_empty() {
                    self.emitted.emit(sink, prose, false, Some(offset_in(&self.raw, prose)))?;
                }
                self.hidden.clear();
                append(&mut self.hidden, &self.pending[start..])?;
                self.pending.clear();
                self.tool_mode = true;
                return Ok(false);
            }
            let held = held_prefix(&self.raw, self.raw.len(), markers, &self.quotes)
                .max(self.envelope_hold(config))
                .min(self.pending.len());
            let mut held = held.max(self.provisional_extent(config));
            if repeats {
                for len in (1..=self.pending.len().min(open.len() - 1)).rev() {
                    if open.starts_with(&self.pending[self.pending.len() - len..]) {
                        held = held.max(len);
                        break;
                    }
                }
            }
            // `hold` keeps the last client envelope head that may be
            // framing, with all after it. The final parse removes only that
            // last envelope, so the bytes before it are content as they are:
            // an envelope of a run that ends here is followed by another.
            let ready = self.pending.len() - held;
            if ready > 0 {
                self.emitted.emit(sink, &self.pending[..ready], false, Some(offset))?;
            }
            self.pending.drain(..ready);
            return Ok(false);
        }
        if !self.structured_started {
            let content = trim(&self.pending);
            // Positions in `content` are read against the response's quote
            // state, as the C++ filter read them.
            if content.is_empty()
                || (is_prefix(content, markers) && earliest(content, markers, &self.quotes, 0) != 0)
            {
                return Ok(false);
            }
            self.structured_started = true;
            if earliest(content, markers, &self.quotes, 0) == 0 {
                self.tool_mode = true;
                self.hidden = std::mem::take(&mut self.pending);
                return Ok(false);
            }
        }
        let offset = self.pending_offset();
        let text = std::mem::take(&mut self.pending);
        if text.is_empty() {
            return Ok(false);
        }
        self.emitted.emit(sink, &text, false, Some(offset))?;
        Ok(false)
    }

    /// Streams the tail the final parse decided: `content`, `reasoning` and
    /// `spans` are its result.
    pub fn finish(
        &mut self,
        hide_tool_markup: bool,
        content: &[u8],
        reasoning: &[u8],
        content_spans: &[Span],
        config: &Config,
        sink: &mut dyn Sink,
    ) -> Result<(), Error> {
        let emit_content = |emitted: &mut Emitted, sink: &mut dyn Sink, offset: usize| {
            let mut spans = Vec::new();
            append_spans(&mut spans, content_spans, offset, content.len() - offset);
            emitted.mapped(sink, &content[offset..], false, &spans)
        };
        if self.tool_mode && self.state == State::Thinking {
            let tail = &reasoning[self.emitted.reasoning.len().min(reasoning.len())..];
            if !tail.is_empty() {
                self.emitted.emit(sink, tail, true, None)?;
            }
            if !content.is_empty() {
                emit_content(&mut self.emitted, sink, 0)?;
            }
            return Ok(());
        }
        if self.tool_mode && hide_tool_markup && (self.tool_only || config.reasoning.repeats) {
            if config.reasoning.repeats {
                // The final parse trims each thought, so what streamed may
                // not prefix its reasoning; then stream the thoughts after
                // the first call, when the final reasoning ends with them.
                let tail = if reasoning.starts_with(&self.emitted.reasoning) {
                    reasoning[self.emitted.reasoning.len()..].to_vec()
                } else {
                    let later = thoughts(&self.hidden, config)?;
                    if reasoning.ends_with(&later) { later } else { Vec::new() }
                };
                if !tail.is_empty() {
                    self.emitted.emit(sink, &tail, true, None)?;
                }
            }
            // The prefix was streamed before the first call. Preserve prose
            // between or after complete calls without exposing their markup
            // or partial calls.
            let offset = self.emitted.content.min(content.len());
            if offset < content.len() {
                emit_content(&mut self.emitted, sink, offset)?;
            }
            return Ok(());
        }
        if self.raw_content && !self.structured_started && hide_tool_markup {
            self.pending.clear();
            return Ok(());
        }
        if !self.tool_mode {
            if !self.pending.is_empty() {
                // With tools declared, the closing tags the model repeats
                // after a call are markup; a client must never store them as
                // assistant prose (#383).
                let offset = self.pending_offset();
                let markup = &config.markup;
                let text = if self.recognize_tools && self.state == State::Content {
                    content_before(
                        &self.raw,
                        offset,
                        self.raw.len(),
                        &markup.closers,
                        &markup.envelope,
                        &self.quotes,
                        &config.tools,
                        false,
                    )
                } else {
                    &self.pending
                };
                let emitted =
                    self.emitted.emit(sink, text, self.state == State::Thinking, Some(offset));
                self.pending.clear();
                emitted?;
            }
            return Ok(());
        }
        if !hide_tool_markup && !self.hidden.is_empty() {
            let offset = self.raw.len() - self.hidden.len();
            return self.emitted.emit(sink, &self.hidden, false, Some(offset));
        }
        Ok(())
    }
}

/// The thoughts `text` opens, each trimmed, as the final parse collects them.
fn thoughts(text: &[u8], config: &Config) -> Result<Vec<u8>, Error> {
    let open = &config.reasoning.open;
    let close = &config.reasoning.close;
    let mut out = Vec::new();
    if open.is_empty() {
        return Ok(out);
    }
    let mut at = 0;
    loop {
        let opener = find(text, open, at);
        if opener == NPOS {
            return Ok(out);
        }
        let begin = opener + open.len();
        let end = find(text, close, begin);
        let thought = trim(&text[begin..if end == NPOS { text.len() } else { end }]);
        out.try_reserve(thought.len())?;
        out.extend_from_slice(thought);
        if end == NPOS {
            return Ok(out);
        }
        at = end + close.len();
    }
}
