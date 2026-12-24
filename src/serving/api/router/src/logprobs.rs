//! Token probabilities as Chat Completions and Responses write them.

use crate::ffi::{GufoApiLogprob, GufoApiTokenLogprobs};
use crate::generation::entries;
use crate::host::{Raised, bytes};
use crate::json::Json;
use crate::memory::{copy, no_memory};
use crate::utf8::Decoder;
use gufo_generation_parse::Span;

/// The least that is written, for a token that cannot come.
fn written(logprob: f64) -> f64 {
    if logprob < -9999.0 { -9999.0 } else { logprob }
}

fn entry(json: &mut Json, token: &[u8], logprob: f64) {
    json.key("token").string(token);
    json.key("logprob").number(written(logprob));
    json.key("bytes").array(|json| {
        for byte in token {
            json.count(usize::from(*byte));
        }
    });
}

/// A chosen token with up to `count` of its alternatives, itself among them.
fn token<'t>(json: &mut Json, values: impl Iterator<Item = (&'t [u8], f64)> + Clone, count: usize) {
    json.object(|json| {
        if let Some((text, logprob)) = values.clone().next() {
            entry(json, text, logprob);
        }
        json.key("top_logprobs").array(|json| {
            for (text, logprob) in values.take(count) {
                json.object(|json| entry(json, text, logprob));
            }
        });
    });
}

fn views(values: &[GufoApiLogprob]) -> impl Iterator<Item = (&[u8], f64)> + Clone {
    values.iter().map(|value| (bytes(&value.token), value.logprob))
}

/// Chat Completions' `logprobs` of one token.
pub fn chat(values: &[GufoApiLogprob], count: u32) -> Result<Vec<u8>, Raised> {
    crate::json::object(|json| {
        json.key("content").array(|json| token(json, views(values), count as usize));
    })
}

/// Chat Completions' `logprobs` of a whole text.
pub fn chat_whole(tokens: &[GufoApiTokenLogprobs], count: u32) -> Result<Vec<u8>, Raised> {
    crate::json::object(|json| {
        json.key("content").array(|json| {
            for values in tokens {
                token(json, views(entries(values)), count as usize);
            }
        });
    })
}

/// Completions' `logprobs` of `tokens`, whose text starts at character
/// `offset`.
pub fn completion<'t>(
    tokens: impl Iterator<Item = &'t [GufoApiLogprob]> + Clone,
    offset: usize,
) -> Result<Vec<u8>, Raised> {
    let chosen = tokens.clone().filter_map(|values| views(values).next());
    crate::json::object(|json| {
        json.key("tokens").array(|json| {
            for (text, _) in chosen.clone() {
                json.string(text);
            }
        });
        json.key("token_logprobs").array(|json| {
            for (_, logprob) in chosen.clone() {
                json.number(written(logprob));
            }
        });
        json.key("top_logprobs").array(|json| {
            for values in tokens {
                json.object(|json| {
                    // The last of equal texts counts, in the first one's place.
                    for (at, value) in values.iter().enumerate() {
                        let same =
                            |other: &&GufoApiLogprob| bytes(&other.token) == bytes(&value.token);
                        if values[..at].iter().any(|other| same(&other)) {
                            continue;
                        }
                        let last = values.iter().rfind(same).unwrap_or(value);
                        json.text_key(bytes(&value.token)).number(written(last.logprob));
                    }
                });
            }
        });
        json.key("text_offset").array(|json| {
            let mut offset = offset;
            for (text, _) in chosen {
                json.count(offset);
                offset += characters(text);
            }
        });
    })
}

/// How many characters start in `text`.
pub fn characters(text: &[u8]) -> usize {
    text.iter().filter(|&byte| byte & 0xc0 != 0x80).count()
}

struct Token {
    /// Where its bytes are in the model's output.
    input: std::ops::Range<usize>,
    /// Where its text is in the decoded output, once that is known.
    text: Option<std::ops::Range<usize>>,
    values: Vec<(Vec<u8>, f64)>,
    taken: bool,
}

/// Finds the tokens of a part of the decoded text, for Responses: the model's
/// tokens can split characters, and the parser drops markup.
pub struct Places {
    count: u32,
    tokens: Vec<Token>,
    /// Tokens before this one have their text's end.
    placed: usize,
    received: usize,
    consumed: usize,
    decoded: usize,
    decoder: Decoder,
}

impl Places {
    pub fn new(count: u32) -> Self {
        Self {
            count,
            tokens: Vec::new(),
            placed: 0,
            received: 0,
            consumed: 0,
            decoded: 0,
            decoder: Decoder::default(),
        }
    }

    /// Adds a piece of output; `last` ends it.
    pub fn push(
        &mut self,
        piece: &[u8],
        values: Option<&[GufoApiLogprob]>,
        last: bool,
    ) -> Result<(), Raised> {
        if let Some(values) = values
            && !piece.is_empty()
        {
            let mut owned = Vec::new();
            owned.try_reserve_exact(values.len()).map_err(|_| no_memory())?;
            for (text, logprob) in views(values) {
                owned.push((copy(text)?, logprob));
            }
            self.tokens.try_reserve(1).map_err(|_| no_memory())?;
            self.tokens.push(Token {
                input: self.received..self.received + piece.len(),
                text: None,
                values: owned,
                taken: false,
            });
        }
        self.received += piece.len();
        let mut decoder = std::mem::take(&mut self.decoder);
        let placed = decoder.push(piece, last, |_, input, output| {
            self.place(input, output);
            Ok(())
        });
        self.decoder = decoder;
        placed?;
        Ok(())
    }

    fn place(&mut self, input: usize, output: usize) {
        let end = self.consumed + input;
        for token in &mut self.tokens[self.placed..] {
            if token.input.start >= end {
                break;
            }
            let start = token.text.as_ref().map_or(self.decoded, |text| text.start);
            token.text = Some(start..self.decoded + output);
        }
        while self.tokens.get(self.placed).is_some_and(|token| token.input.end <= end) {
            self.placed += 1;
        }
        self.consumed = end;
        self.decoded += output;
    }

    /// The probabilities of the tokens in `spans` that were not taken yet, as
    /// the response keeps them and as its events carry them. `None` without
    /// any.
    pub fn take(&mut self, spans: &[Span]) -> Result<Option<(Vec<u8>, Vec<u8>)>, Raised> {
        let (mut kept, mut sent) = (Json::default(), Json::default());
        let mut any = false;
        let count = self.count as usize;
        let mut each = |values: &[(Vec<u8>, f64)]| {
            let values = values.iter().map(|(text, logprob)| (text.as_slice(), *logprob));
            token(&mut kept, values.clone(), count);
            sent.object(|json| {
                let pair = |json: &mut Json, (text, logprob): (&[u8], f64)| {
                    json.key("token").string(text);
                    json.key("logprob").number(written(logprob));
                };
                if let Some(first) = values.clone().next() {
                    pair(json, first);
                }
                json.key("top_logprobs").array(|json| {
                    for value in values.take(count) {
                        json.object(|json| pair(json, value));
                    }
                });
            });
        };
        for span in spans.iter().filter(|span| span.size > 0) {
            let from = self
                .tokens
                .partition_point(|token| token.text.as_ref().is_some_and(|t| t.end <= span.begin));
            for token in &mut self.tokens[from..] {
                let Some(text) = &token.text else { break };
                if text.start >= span.begin + span.size {
                    break;
                }
                if !std::mem::replace(&mut token.taken, true) {
                    any = true;
                    each(&token.values);
                }
            }
        }
        let list = |items: Json| -> Result<Vec<u8>, Raised> {
            let items = items.into_bytes()?;
            let mut out = Vec::new();
            out.try_reserve_exact(items.len() + 2).map_err(|_| no_memory())?;
            out.push(b'[');
            out.extend_from_slice(&items);
            out.push(b']');
            Ok(out)
        };
        Ok(if any { Some((list(kept)?, list(sent)?)) } else { None })
    }
}
