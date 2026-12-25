//! A reasoning phase that ends at its close delimiter or at a complete native
//! call header. Literal marker mentions in quotes and Markdown code do not end
//! it. Only a small scan state belongs to each speculative branch.

use crate::number::Match;

/// Which end of the phase the lexeme accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEnd {
    Explicit,
    Tool,
    Unfinished,
}

/// A marker and its Knuth-Morris-Pratt links, so that overlapping prefixes
/// survive a mismatch.
#[derive(Debug)]
struct Marker {
    text: Vec<u8>,
    failure: Vec<u32>,
}

impl Marker {
    fn new(text: &[u8]) -> Self {
        let mut failure = vec![0u32; text.len()];
        let mut matched = 0usize;
        for i in 1..text.len() {
            while matched != 0 && text[i] != text[matched] {
                matched = failure[matched - 1] as usize;
            }
            matched += usize::from(text[i] == text[matched]);
            failure[i] = matched as u32;
        }
        Self { text: text.to_vec(), failure }
    }

    fn advance(&self, mut matched: u32, byte: u8) -> u32 {
        while matched != 0 && self.text[matched as usize] != byte {
            matched = self.failure[matched as usize - 1];
        }
        matched + u32::from(self.text[matched as usize] == byte)
    }

    fn complete(&self, matched: u32) -> bool {
        matched as usize == self.text.len()
    }
}

#[derive(Debug)]
pub struct Reasoning {
    call: Marker,
    close: Marker,
    end: ReasoningEnd,
}

/// Progress through the phase. The initial progress is stored as no bytes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Scan {
    close: u32,
    call: u32,
    inline_quote: u32,
    fence: u32,
    run: u32,
    run_char: u32,
    run_at_start: u32,
    fence_char: u32,
    nonblank: u32,
    closing_fence: u32,
}

impl Scan {
    const FIELDS: usize = 10;

    fn load(state: &[u8]) -> Self {
        let mut words = state.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word));
        let mut next = || words.next().unwrap_or(0);
        Self {
            close: next(),
            call: next(),
            inline_quote: next(),
            fence: next(),
            run: next(),
            run_char: next(),
            run_at_start: next(),
            fence_char: next(),
            nonblank: next(),
            closing_fence: next(),
        }
    }

    fn store(&self, state: &mut Vec<u8>) {
        state.clear();
        if *self == Self::default() {
            return;
        }
        let words: [u32; Self::FIELDS] = [
            self.close,
            self.call,
            self.inline_quote,
            self.fence,
            self.run,
            self.run_char,
            self.run_at_start,
            self.fence_char,
            self.nonblank,
            self.closing_fence,
        ];
        state.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    }

    /// Follows Markdown quoting: inline code and fenced blocks.
    fn quote(&mut self, byte: u8) {
        let line_start = self.nonblank == 0;
        if !b" \t\r\n".contains(&byte) {
            self.nonblank = 1;
        }
        if self.run != 0 && u32::from(byte) != self.run_char {
            self.end_run();
        }
        match byte {
            b'`' | b'~' => {
                if self.run == 0 {
                    self.run_char = u32::from(byte);
                    self.run_at_start = u32::from(line_start);
                }
                self.run = self.run.saturating_add(1);
            }
            b'\n' => {
                if self.fence != 0 && self.closing_fence != 0 {
                    self.fence = 0;
                    self.fence_char = 0;
                }
                if self.nonblank == 0 {
                    self.inline_quote = 0;
                }
                self.closing_fence = 0;
                self.nonblank = 0;
            }
            b' ' | b'\t' | b'\r' => {}
            _ => {
                // A closing run glued to markup (```<tool_call>) ends the
                // block, as generation parsing's quote tracker reads it.
                if byte == b'<' && self.fence != 0 && self.closing_fence != 0 {
                    self.fence = 0;
                    self.fence_char = 0;
                }
                self.closing_fence = 0;
            }
        }
    }

    /// A run of backquotes or tildes ended: it opens or closes a quotation.
    fn end_run(&mut self) {
        if self.fence != 0 {
            if self.run_char == self.fence_char && self.run >= self.fence && self.run_at_start != 0
            {
                self.closing_fence = 1;
            }
        } else if self.inline_quote == 0 && self.run >= 3 && self.run_at_start != 0 {
            self.fence = self.run;
            self.fence_char = self.run_char;
        } else if self.run_char == u32::from(b'`') {
            if self.inline_quote == 0 {
                self.inline_quote = self.run;
            } else if self.run == self.inline_quote {
                self.inline_quote = 0;
            }
        }
        self.run = 0;
        self.run_char = 0;
        self.run_at_start = 0;
    }
}

impl Reasoning {
    /// `call` is the complete header of a native call, `close` the delimiter;
    /// neither is empty.
    pub fn new(call: &[u8], end: ReasoningEnd, close: &[u8]) -> Self {
        Self { call: Marker::new(call), close: Marker::new(close), end }
    }

    pub fn accepts_unfinished(&self) -> bool {
        self.end == ReasoningEnd::Unfinished
    }

    /// No marker is partly written.
    pub fn is_plain(&self, state: &[u8]) -> bool {
        let scan = Scan::load(state);
        scan.close == 0 && scan.call == 0
    }

    pub fn advance(&self, state: &mut Vec<u8>, byte: u8) -> Match {
        let mut scan = Scan::load(state);
        scan.quote(byte);
        scan.close = self.close.advance(scan.close, byte);
        scan.call = if scan.inline_quote != 0 || scan.fence != 0 {
            0
        } else {
            self.call.advance(scan.call, byte)
        };
        let ended = |end| Match { prefix: false, complete: self.end == end };
        if self.close.complete(scan.close) {
            return ended(ReasoningEnd::Explicit);
        }
        if self.call.complete(scan.call) {
            return ended(ReasoningEnd::Tool);
        }
        scan.store(state);
        Match { prefix: true, complete: self.accepts_unfinished() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexeme::Lexeme;

    fn check(end: ReasoningEnd, text: &str) -> Match {
        Lexeme::Reasoning(Reasoning::new(b"<tool_call>", end, b"</think>")).check(text.as_bytes())
    }

    #[test]
    fn ends_at_its_own_marker() {
        let done = Match { prefix: false, complete: true };
        let open = Match { prefix: true, complete: false };
        assert_eq!(check(ReasoningEnd::Explicit, "a <</think>"), done);
        assert_eq!(check(ReasoningEnd::Tool, "a <</think>"), Match::default());
        assert_eq!(check(ReasoningEnd::Tool, "a <tool_<tool_call>"), done);
        assert_eq!(check(ReasoningEnd::Tool, "a <tool_"), open);
        let unfinished = Match { prefix: true, complete: true };
        assert_eq!(check(ReasoningEnd::Unfinished, ""), unfinished);
        assert_eq!(check(ReasoningEnd::Unfinished, "a <tool_"), unfinished);
    }

    #[test]
    fn quoted_calls_do_not_end_it() {
        for (text, ends) in [
            ("`<tool_call>", false),
            ("`` ` <tool_call>", false),
            ("`x` <tool_call>", true),
            ("```\n<tool_call>", false),
            ("```\nx\n```\n<tool_call>", true),
            ("```\nx\n```<tool_call>", true),
            ("~~~\n```\n<tool_call>", false),
            ("`x\n\n<tool_call>", true),
        ] {
            assert_eq!(check(ReasoningEnd::Tool, text).complete, ends, "{text:?}");
        }
        assert!(check(ReasoningEnd::Explicit, "`</think>").complete);
    }

    #[test]
    fn a_partly_written_marker_is_not_plain() {
        let phase = Reasoning::new(b"<tool_call>", ReasoningEnd::Tool, b"</think>");
        for (text, plain) in
            [("a", true), ("a<tool_", false), ("a</thi", false), ("a<tool x", true)]
        {
            let mut state = Vec::new();
            for byte in text.bytes() {
                assert!(phase.advance(&mut state, byte).prefix);
            }
            assert_eq!(phase.is_plain(&state), plain, "{text:?}");
        }
    }
}
