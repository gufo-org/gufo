//! Responses, rank 1 to rank 0: a request's result, or the acknowledgement of
//! a cache instruction.

use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};
use std::borrow::Cow;

pub const KIND_RESULT: u8 = 1;
pub const KIND_ACKNOWLEDGEMENT: u8 = 2;

/// The payload of a successful acknowledgement, the smallest response.
pub const SMALLEST_BYTES: usize = 24;

const MAX_TOKENS: usize = 1 << 20;
const MAX_ERROR_BYTES: usize = 1 << 20;

/// `TpControlResponse`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response<'a> {
    pub sequence: u64,
    pub kind: u8,
    pub instruction_index: u64,
    pub tokens: Cow<'a, [i32]>,
    pub draft_tokens: u64,
    pub draft_accepted_tokens: u64,
    pub cached_prompt_tokens: u32,
    pub cache_snapshot_bytes: u64,
    pub error: &'a [u8],
}

impl Default for Response<'_> {
    fn default() -> Self {
        Self {
            sequence: 0,
            kind: KIND_RESULT,
            instruction_index: 0,
            tokens: Cow::Borrowed(&[]),
            draft_tokens: 0,
            draft_accepted_tokens: 0,
            cached_prompt_tokens: 0,
            cache_snapshot_bytes: 0,
            error: &[],
        }
    }
}

pub fn validate(response: &Response) -> Result<()> {
    if response.error.len() > MAX_ERROR_BYTES {
        return Err(Error::invalid("TP control response error is too large"));
    }
    match response.kind {
        KIND_ACKNOWLEDGEMENT => {
            let result = !response.tokens.is_empty()
                || response.draft_tokens != 0
                || response.draft_accepted_tokens != 0
                || response.cached_prompt_tokens != 0
                || response.cache_snapshot_bytes != 0;
            if result {
                return Err(Error::invalid("TP cache acknowledgement is invalid"));
            }
            Ok(())
        }
        KIND_RESULT => {
            if response.instruction_index != 0 {
                return Err(Error::invalid("TP final response carries an instruction index"));
            }
            if response.tokens.len() > MAX_TOKENS
                || response.cached_prompt_tokens as usize > MAX_TOKENS
            {
                return Err(Error::invalid("TP control response is too large"));
            }
            Ok(())
        }
        _ => Err(Error::invalid("TP control response kind is invalid")),
    }
}

pub fn encode(response: &Response, out: &mut Writer) -> Result<()> {
    validate(response)?;
    out.reserve(48 + response.tokens.len() * 4 + response.error.len())?;
    out.u64(response.sequence);
    out.u32(u32::from(response.kind));
    if response.kind == KIND_ACKNOWLEDGEMENT {
        out.u64(response.instruction_index);
    } else {
        out.u32(response.tokens.len() as u32);
        out.u64(response.draft_tokens);
        out.u64(response.draft_accepted_tokens);
        out.u32(response.cached_prompt_tokens);
        out.u64(response.cache_snapshot_bytes);
        for &token in response.tokens.iter() {
            out.u32(token as u32);
        }
    }
    out.string(response.error);
    Ok(())
}

pub fn decode(payload: &[u8], sequence: u64) -> Result<Response<'_>> {
    let mut read = Reader::new(payload);
    let (embedded, kind) = (read.u64(), read.u32());
    if embedded != Some(sequence) || kind.is_none() {
        return Err(Error::invalid("TP control response header is invalid"));
    }
    let mut response = Response { sequence, ..Response::default() };
    match kind.unwrap() {
        2 => {
            response.kind = KIND_ACKNOWLEDGEMENT;
            response.instruction_index = read
                .u64()
                .ok_or_else(|| Error::invalid("TP cache acknowledgement is malformed"))?;
        }
        1 => {
            let fields =
                (|| Some((read.u32()?, read.u64()?, read.u64()?, read.u32()?, read.u64()?)))();
            let (count, drafts, accepted, cached, snapshot) =
                fields.ok_or_else(|| Error::invalid("TP control response is invalid"))?;
            if count as usize > MAX_TOKENS || read.remaining() < count as usize * 4 {
                return Err(Error::invalid("TP control response is invalid"));
            }
            let tokens = read.take(count as usize * 4).unwrap();
            response.tokens = Cow::Owned(
                tokens.as_chunks::<4>().0.iter().map(|&bytes| i32::from_le_bytes(bytes)).collect(),
            );
            (response.draft_tokens, response.draft_accepted_tokens) = (drafts, accepted);
            (response.cached_prompt_tokens, response.cache_snapshot_bytes) = (cached, snapshot);
        }
        _ => return Err(Error::invalid("TP control response kind is invalid")),
    }
    let error_size = read.u32();
    match error_size {
        Some(size) if size as usize <= MAX_ERROR_BYTES && read.remaining() == size as usize => {
            response.error = read.take(size as usize).unwrap();
        }
        _ => return Err(Error::invalid("TP control response error payload is invalid")),
    }
    validate(&response)?;
    Ok(response)
}
