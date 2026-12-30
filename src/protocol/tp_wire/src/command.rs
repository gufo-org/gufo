//! Commands, rank 0 to rank 1: a request, or one model call within one.

use crate::abi::{GufoTpBatchMember, GufoTpLora, GufoTpPosition, GufoTpSampling};
use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};
use std::borrow::Cow;

pub const KIND_REQUEST: u8 = 1;
pub const KIND_INSTRUCTION: u8 = 2;
/// Rank 0 stops serving: rank 1 finishes its work and exits cleanly. It is
/// the last command, outside any request, and carries nothing.
pub const KIND_GOODBYE: u8 = 3;

/// The payload of a goodbye, the smallest command.
pub const SMALLEST_BYTES: usize = 12;

const MAX_PROMPT_TOKENS: usize = 1 << 20;
const MAX_BATCH_MEMBERS: usize = 8;
const MAX_CLIENT_ID_BYTES: usize = 4096;
/// A request's frame also holds its prompt and fields: leave them 64 MiB.
const MAX_PROMPT_CONTEXT_BYTES: usize = (1 << 30) - (64 << 20);
/// Far above any model's component count; bounds a corrupt frame.
const MAX_CACHE_POSITIONS: usize = 4096;
const MAX_LORA_ADAPTERS: usize = 4096;
const MAX_LOGPROBS: u32 = 20;

/// `TpInstructionOp`.
pub mod op {
    pub const NONE: u8 = 0;
    pub const INVALIDATE: u8 = 1;
    pub const PREFILL: u8 = 2;
    pub const ADVANCE: u8 = 3;
    pub const DECODE: u8 = 4;
    pub const END: u8 = 5;
    pub const REUSE: u8 = 9;
    pub const CANCEL_PREPARE: u8 = 10;
    pub const ADVANCE_BATCH: u8 = 11;
    pub const PROMPT_CONTEXT: u8 = 12;
    pub const DECODE_BATCH: u8 = 15;
    pub const BEGIN_RESTORE: u8 = 16;
    pub const VALIDATE: u8 = 17;
    pub const RECONCILE: u8 = 18;
    pub const STASH: u8 = 19;
    pub const LOAD_STASHED: u8 = 20;
    pub const INSTALL_LORA: u8 = 21;
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Tool<'a> {
    pub name: &'a [u8],
    pub description: &'a [u8],
    pub parameters_json: &'a [u8],
    pub definition_json: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConstraintSource<'a> {
    pub response_format_json: &'a [u8],
    pub response_format_responses: bool,
    pub parallel_tool_calls: bool,
    /// `ext::InitialOutputState`: 0 auto, 1 thought, 2 text, 3 text after
    /// thought.
    pub initial_output_state: u8,
    pub history_tool_calls: bool,
    pub tool_choice: u8,
    pub tools: Vec<Tool<'a>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction<'a> {
    pub op: u8,
    pub index: u64,
    pub state: u32,
    pub token: i32,
    pub offset: u32,
    pub count: u32,
    pub prompt_size: u32,
    pub digest: u64,
    pub rng: u64,
    pub pending: i32,
    pub component: u32,
    pub is_private: u32,
    pub first: u64,
    pub end: u64,
    pub key: u64,
    pub key_first: u64,
    pub positions: Cow<'a, [GufoTpPosition]>,
    pub batch: Cow<'a, [GufoTpBatchMember]>,
    pub batch_drafts: u32,
    pub drafts: u32,
    pub lookahead: u32,
    pub prompt_end: u32,
    pub prefill_plan: u32,
}

impl Default for Instruction<'_> {
    /// `TpInstruction{}`.
    fn default() -> Self {
        Self {
            op: op::NONE,
            index: 0,
            state: 0,
            token: 0,
            offset: 0,
            count: 0,
            prompt_size: 0,
            digest: 0,
            rng: 0,
            pending: -1,
            component: 0,
            is_private: 0,
            first: 0,
            end: 0,
            key: 0,
            key_first: 0,
            positions: Cow::Borrowed(&[]),
            batch: Cow::Borrowed(&[]),
            batch_drafts: 0,
            drafts: 0,
            lookahead: 0,
            prompt_end: 0,
            prefill_plan: 0,
        }
    }
}

/// `TpControlCommand`, with its request fields as the wire carries them.
#[derive(Debug, Clone, PartialEq)]
pub struct Command<'a> {
    pub sequence: u64,
    pub kind: u8,
    pub max_tokens: u32,
    pub cache_prompt: bool,
    pub cache_prefix_tokens: u32,
    pub prompt_tokens: Cow<'a, [i32]>,
    pub lora: Cow<'a, [GufoTpLora]>,
    pub client_id: &'a [u8],
    pub prompt_context: &'a [u8],
    pub sampling: GufoTpSampling,
    /// Decoding is constrained; implied by a constraint source.
    pub constrained: bool,
    pub stop_at_eos: bool,
    pub constraint_source: Option<ConstraintSource<'a>>,
    pub reasoning_budget: Option<u64>,
    /// The output state the reasoning budget starts in
    /// (`ext::InitialOutputState`, 0 to 3); zero without a budget.
    pub reasoning_initial: u8,
    pub instruction: Instruction<'a>,
}

impl Default for Command<'_> {
    fn default() -> Self {
        Self {
            sequence: 0,
            kind: KIND_REQUEST,
            max_tokens: 0,
            cache_prompt: false,
            cache_prefix_tokens: 0,
            prompt_tokens: Cow::Borrowed(&[]),
            lora: Cow::Borrowed(&[]),
            client_id: &[],
            prompt_context: &[],
            sampling: GufoTpSampling::default(),
            constrained: false,
            stop_at_eos: true,
            constraint_source: None,
            reasoning_budget: None,
            reasoning_initial: 0,
            instruction: Instruction::default(),
        }
    }
}

fn has_request_fields(command: &Command) -> bool {
    command.max_tokens != 0
        || command.cache_prompt
        || command.cache_prefix_tokens != 0
        || !command.prompt_tokens.is_empty()
        || !command.lora.is_empty()
        || !command.client_id.is_empty()
        || !command.prompt_context.is_empty()
        || command.sampling != GufoTpSampling::default()
        || command.constrained
        || !command.stop_at_eos
        || command.constraint_source.is_some()
        || command.reasoning_budget.is_some()
        || command.reasoning_initial != 0
}

/// An instruction names one model call and its arguments; every argument the
/// call does not take must be zero, so two encodings of one call cannot differ.
fn validate_instruction(sequence: u64, instruction: &Instruction) -> Result<()> {
    let i = instruction;
    let only = |token: bool, offset: bool, count: bool, prompt_size: bool, digest: bool| {
        (token || i.token == 0)
            && (offset || i.offset == 0)
            && (count || i.count == 0)
            && (prompt_size || i.prompt_size == 0)
            && (digest || i.digest == 0)
    };
    // Only a decode carries a draw state or a draft count.
    if i.op != op::DECODE && (i.rng != 0 || i.pending != -1) {
        return Err(Error::invalid("TP instruction carries a draw state it does not use"));
    }
    if i.op != op::DECODE && i.drafts != 0 {
        return Err(Error::invalid("TP instruction carries a draft count it does not use"));
    }
    let stash = i.op == op::STASH || i.op == op::LOAD_STASHED;
    if stash != (i.key != 0) || (i.op != op::LOAD_STASHED && i.key_first != 0) {
        return Err(Error::invalid("TP instruction stash arguments are invalid"));
    }
    if (!stash && (i.component != 0 || i.is_private != 0))
        || (stash && i.is_private > 1)
        || (!stash && i.op != op::RECONCILE && (i.first != 0 || i.end != 0))
    {
        return Err(Error::invalid("TP instruction transfer arguments are invalid"));
    }
    let positions = i.op == op::BEGIN_RESTORE || i.op == op::VALIDATE;
    // A prefill may name the boundaries whose checkpoints it keeps.
    let captures = i.op == op::PREFILL
        && i.positions.iter().all(|at| at.component == 0)
        && i.positions.windows(2).all(|pair| pair[0].rows < pair[1].rows)
        && i.positions.iter().all(|at| {
            at.rows > u64::from(i.offset) && at.rows < u64::from(i.offset) + u64::from(i.count)
        });
    if (positions && i.positions.is_empty())
        || (!positions && !captures && !i.positions.is_empty())
        || i.positions.len() > MAX_CACHE_POSITIONS
    {
        return Err(Error::invalid("TP instruction component positions are invalid"));
    }
    let batch = i.op == op::ADVANCE_BATCH || i.op == op::DECODE_BATCH;
    if batch == i.batch.is_empty() || (i.op != op::DECODE_BATCH && i.batch_drafts != 0) {
        return Err(Error::invalid("TP instruction batch does not match its operation"));
    }
    if i.op != op::PREFILL && (i.lookahead != 0 || i.prompt_end != 0 || i.prefill_plan != 0) {
        return Err(Error::invalid(
            "TP instruction carries a lookahead, prompt end or prefill plan it does not use",
        ));
    }
    let max_prompt = MAX_PROMPT_TOKENS as u64;
    let valid = match i.op {
        op::ADVANCE_BATCH | op::DECODE_BATCH => {
            let decode = i.op == op::DECODE_BATCH;
            let shape = i.state == 0
                && only(false, false, false, false, false)
                && (2..=MAX_BATCH_MEMBERS).contains(&i.batch.len())
                && sequence == 0;
            shape
                && i.batch.iter().enumerate().all(|(at, member)| {
                    // A member's own draft count is the plan only when the
                    // batch, taken as greedy, has no shared one.
                    let own = member.sequence != 0
                        && (member.drafts == 0 || (decode && i.batch_drafts == 0))
                        && if decode {
                            member.token == 0 && member.count != 0 && member.pending >= -1
                        } else {
                            member.token >= 0
                                && member.count == 0
                                && member.rng == 0
                                && member.pending == -1
                        };
                    // A decode batch draws with each member's own sampler.
                    own && i.batch[..at].iter().all(|earlier| {
                        earlier.state != member.state
                            && (!decode || earlier.sequence != member.sequence)
                    })
                })
        }
        op::REUSE => {
            only(false, false, false, true, false) && u64::from(i.prompt_size) <= max_prompt
        }
        op::CANCEL_PREPARE
        | op::INVALIDATE
        | op::PROMPT_CONTEXT
        | op::INSTALL_LORA
        | op::BEGIN_RESTORE
        | op::VALIDATE
        | op::RECONCILE => only(false, false, false, false, false),
        // A stash's count names the kept in-pass checkpoint it reads.
        op::STASH => only(false, false, true, false, false) && i.end > i.first,
        op::LOAD_STASHED => only(false, false, false, false, false) && i.end > i.first,
        op::PREFILL => {
            only(false, true, true, true, false)
                && i.count != 0
                && i.prompt_size > i.offset
                && u64::from(i.prompt_size) <= max_prompt
                && u64::from(i.lookahead) <= max_prompt - u64::from(i.prompt_size)
                && u64::from(i.prompt_end) <= max_prompt
        }
        op::ADVANCE => only(true, false, false, false, false) && i.token >= 0,
        op::DECODE => only(false, false, true, false, false) && i.count > 1 && i.pending >= -1,
        op::END => only(false, false, true, false, true),
        _ => false,
    };
    if !valid {
        return Err(Error::invalid("TP instruction has invalid arguments for its operation"));
    }
    // Only a reset, a cache transfer, or clearing a prompt context happens
    // between requests, and a batch names its members' requests: every other
    // call belongs to a request.
    let between_requests = matches!(
        i.op,
        op::INVALIDATE
            | op::BEGIN_RESTORE
            | op::VALIDATE
            | op::RECONCILE
            | op::STASH
            | op::LOAD_STASHED
            | op::PROMPT_CONTEXT
            | op::INSTALL_LORA
            | op::ADVANCE_BATCH
            | op::DECODE_BATCH
    );
    if sequence == 0 && !between_requests {
        return Err(Error::invalid(
            "TP instruction outside a request must be a reset, a cache transfer, or a prompt-context release",
        ));
    }
    Ok(())
}

/// The protocol's rules for a command; the sampling values themselves are
/// checked by `SamplingConfig::Validate` on both ranks.
pub fn validate(command: &Command) -> Result<()> {
    match command.kind {
        KIND_REQUEST => {
            if command.instruction != Instruction::default() {
                return Err(Error::invalid("TP request command carries an instruction"));
            }
            if command.max_tokens == 0
                || command.prompt_tokens.is_empty()
                || command.prompt_tokens.len() > MAX_PROMPT_TOKENS
                || command.cache_prefix_tokens as usize > command.prompt_tokens.len()
                || command.client_id.len() > MAX_CLIENT_ID_BYTES
                || command.prompt_context.len() > MAX_PROMPT_CONTEXT_BYTES
                || command.prompt_tokens.iter().any(|&token| token < 0)
                || command.lora.len() > MAX_LORA_ADAPTERS
                || command.lora.iter().any(|entry| !entry.scale.is_finite() || entry.scale == 0.0)
                || command.lora.windows(2).any(|pair| pair[0].id >= pair[1].id)
                || command.sampling.logprobs > MAX_LOGPROBS + 1
                || command.reasoning_initial > 3
                || (command.reasoning_budget.is_none() && command.reasoning_initial != 0)
                || command.constraint_source.as_ref().is_some_and(|source| {
                    // Every string must fit its 32-bit length.
                    source.response_format_json.len() > u32::MAX as usize
                        || source.tools.len() > u32::MAX as usize
                        || source.initial_output_state > 3
                })
            {
                return Err(Error::invalid("TP control request is invalid"));
            }
            Ok(())
        }
        KIND_INSTRUCTION => {
            // An instruction is one model call within a request that an
            // earlier request command described: a request field here would
            // mean the two disagree about the request.
            if has_request_fields(command) {
                return Err(Error::invalid("TP instruction carries request fields"));
            }
            validate_instruction(command.sequence, &command.instruction)
        }
        KIND_GOODBYE => {
            if command.sequence != 0
                || has_request_fields(command)
                || command.instruction != Instruction::default()
            {
                return Err(Error::invalid("TP goodbye carries a request or an instruction"));
            }
            Ok(())
        }
        _ => Err(Error::invalid("TP control command kind is invalid")),
    }
}

/// The payload of a valid command.
pub fn encode(command: &Command, out: &mut Writer) -> Result<()> {
    validate(command)?;
    out.reserve(
        96 + command.prompt_tokens.len() * 4
            + command.client_id.len()
            + command.prompt_context.len()
            + command.lora.len() * 8,
    )?;
    out.u64(command.sequence);
    out.u32(u32::from(command.kind));
    if command.kind == KIND_GOODBYE {
        return Ok(());
    }
    if command.kind == KIND_REQUEST {
        out.u32(command.max_tokens);
        out.u32(u32::from(command.cache_prompt));
        out.u32(command.cache_prefix_tokens);
        out.u32(command.prompt_tokens.len() as u32);
        out.u32(command.client_id.len() as u32);
        out.u32(command.prompt_context.len() as u32);
        for &token in command.prompt_tokens.iter() {
            out.u32(token as u32);
        }
        out.bytes(command.client_id);
        out.bytes(command.prompt_context);
        let s = &command.sampling;
        out.u32(s.temperature.to_bits());
        out.u32(s.top_k as u32);
        out.u32(s.top_p.to_bits());
        out.u32(s.min_p.to_bits());
        out.u64(s.min_keep);
        out.u64(s.seed as u64);
        out.u32(s.repeat_penalty.to_bits());
        out.u64(s.repeat_last_n);
        out.u32(s.frequency_penalty.to_bits());
        out.u32(s.presence_penalty.to_bits());
        out.u32(s.logprobs);
        // Bit 0 constrained decoding, bit 1 decoding past EOS, bit 2 the
        // constraint's source follows, bit 3 the reasoning budget follows it,
        // bit 4 LoRA selections follow it.
        let source = command.constraint_source.as_ref();
        out.u32(
            u32::from(command.constrained || source.is_some())
                | if command.stop_at_eos { 0 } else { 2 }
                | if source.is_some() { 4 } else { 0 }
                | if command.reasoning_budget.is_some() { 8 } else { 0 }
                | if !command.lora.is_empty() { 16 } else { 0 },
        );
        if let Some(source) = source {
            out.string(source.response_format_json);
            out.u32(
                u32::from(source.response_format_responses)
                    | u32::from(source.parallel_tool_calls) << 1
                    | u32::from(source.history_tool_calls) << 3
                    | u32::from(source.initial_output_state) << 4,
            );
            out.u32(u32::from(source.tool_choice));
            out.u32(source.tools.len() as u32);
            for tool in &source.tools {
                for field in
                    [tool.name, tool.description, tool.parameters_json, tool.definition_json]
                {
                    if field.len() > u32::MAX as usize {
                        return Err(Error::invalid("TP control request is invalid"));
                    }
                    out.string(field);
                }
            }
        }
        if let Some(budget) = command.reasoning_budget {
            out.u64(budget);
            out.u32(u32::from(command.reasoning_initial));
        }
        if !command.lora.is_empty() {
            out.u32(command.lora.len() as u32);
            for entry in command.lora.iter() {
                out.u32(entry.id);
                out.u32(entry.scale.to_bits());
            }
        }
    } else {
        let i = &command.instruction;
        out.u32(u32::from(i.op));
        out.u64(i.index);
        out.u32(i.state);
        out.u32(i.token as u32);
        out.u32(i.offset);
        out.u32(i.count);
        out.u32(i.prompt_size);
        out.u64(i.digest);
        out.u64(i.rng);
        out.u32(i.pending as u32);
        out.u32(i.component);
        out.u32(i.is_private);
        out.u64(i.first);
        out.u64(i.end);
        out.u64(i.key);
        out.u64(i.key_first);
        out.u32(i.positions.len() as u32);
        for position in i.positions.iter() {
            out.u32(position.component);
            out.u64(position.rows);
        }
        out.u32(i.batch_drafts);
        out.u32(i.lookahead);
        out.u32(i.prompt_end);
        out.u32(i.prefill_plan);
        out.u32(i.drafts);
        out.u32(i.batch.len() as u32);
        for member in i.batch.iter() {
            out.u64(member.sequence);
            out.u32(member.state);
            out.u32(member.token as u32);
            out.u32(member.count);
            out.u64(member.rng);
            out.u32(member.pending as u32);
            out.u32(member.drafts);
        }
    }
    Ok(())
}

fn truncated(what: &str) -> Error {
    Error::Invalid(format!("TP control {what} is truncated"))
}

fn decode_request<'a>(read: &mut Reader<'a>, command: &mut Command<'a>) -> Result<()> {
    let header: Option<[u32; 6]> =
        (|| Some([read.u32()?, read.u32()?, read.u32()?, read.u32()?, read.u32()?, read.u32()?]))();
    let [max_tokens, cache_prompt, cache_prefix, prompt_count, client_size, context_size] =
        header.ok_or_else(|| Error::invalid("TP control request is invalid"))?;
    let (prompt_count, client_size, context_size) =
        (prompt_count as usize, client_size as usize, context_size as usize);
    if cache_prompt > 1
        || prompt_count == 0
        || prompt_count > MAX_PROMPT_TOKENS
        || client_size > MAX_CLIENT_ID_BYTES
        || context_size > MAX_PROMPT_CONTEXT_BYTES
        || read.remaining() < prompt_count * 4 + client_size + context_size
    {
        return Err(Error::invalid("TP control request is invalid"));
    }
    command.max_tokens = max_tokens;
    command.cache_prompt = cache_prompt != 0;
    command.cache_prefix_tokens = cache_prefix;
    let tokens = read.take(prompt_count * 4).unwrap();
    command.prompt_tokens = Cow::Owned(
        tokens.as_chunks::<4>().0.iter().map(|&bytes| i32::from_le_bytes(bytes)).collect(),
    );
    command.client_id = read.take(client_size).unwrap();
    command.prompt_context = read.take(context_size).unwrap();
    let sampling = (|| {
        Some(GufoTpSampling {
            temperature: f32::from_bits(read.u32()?),
            top_k: read.u32()? as i32,
            top_p: f32::from_bits(read.u32()?),
            min_p: f32::from_bits(read.u32()?),
            min_keep: read.u64()?,
            seed: read.u64()? as i64,
            repeat_penalty: f32::from_bits(read.u32()?),
            repeat_last_n: read.u64()?,
            frequency_penalty: f32::from_bits(read.u32()?),
            presence_penalty: f32::from_bits(read.u32()?),
            logprobs: read.u32()?,
        })
    })();
    command.sampling = sampling.ok_or_else(|| truncated("request sampling"))?;
    if command.sampling.logprobs > MAX_LOGPROBS + 1 {
        return Err(Error::invalid("TP control request logprobs is invalid"));
    }
    let flags = read.u32().ok_or_else(|| truncated("request sampling"))?;
    if flags > 31 || (flags & 4 != 0 && flags & 1 == 0) {
        return Err(Error::invalid("TP control request flags are invalid"));
    }
    command.constrained = flags & 1 != 0;
    command.stop_at_eos = flags & 2 == 0;
    if flags & 4 != 0 {
        let fields = (|| Some((read.string()?, read.u32()?, read.u32()?, read.u32()?)))();
        let (format, source_flags, tool_choice, tool_count) =
            fields.ok_or_else(|| truncated("request constraint"))?;
        // Each tool takes at least its four string sizes.
        // Bits 0, 1 and 3 are flags, bits 4-5 the initial output state.
        if source_flags & !0x3b != 0
            || tool_choice > 0xff
            || tool_count as usize > read.remaining() / 16
        {
            return Err(Error::invalid("TP control request constraint is invalid"));
        }
        let mut tools = Vec::new();
        tools.try_reserve_exact(tool_count as usize).map_err(|_| Error::Memory)?;
        for _ in 0..tool_count {
            let tool = (|| {
                Some(Tool {
                    name: read.string()?,
                    description: read.string()?,
                    parameters_json: read.string()?,
                    definition_json: read.string()?,
                })
            })();
            tools.push(tool.ok_or_else(|| truncated("request constraint"))?);
        }
        command.constraint_source = Some(ConstraintSource {
            response_format_json: format,
            response_format_responses: source_flags & 1 != 0,
            parallel_tool_calls: source_flags & 2 != 0,
            initial_output_state: (source_flags >> 4) as u8,
            history_tool_calls: source_flags & 8 != 0,
            tool_choice: tool_choice as u8,
            tools,
        });
    }
    if flags & 8 != 0 {
        command.reasoning_budget =
            Some(read.u64().ok_or_else(|| truncated("request reasoning budget"))?);
        let initial = read.u32().ok_or_else(|| truncated("request reasoning budget"))?;
        if initial > 3 {
            return Err(Error::invalid("TP control request reasoning budget is invalid"));
        }
        command.reasoning_initial = initial as u8;
    }
    if flags & 16 != 0 {
        let count = read.u32().ok_or_else(|| truncated("request lora"))? as usize;
        if count == 0 || count > MAX_LORA_ADAPTERS || count > read.remaining() / 8 {
            return Err(Error::invalid("TP control request lora is invalid"));
        }
        let mut lora = Vec::new();
        lora.try_reserve_exact(count).map_err(|_| Error::Memory)?;
        for _ in 0..count {
            let entry =
                (|| Some(GufoTpLora { id: read.u32()?, scale: f32::from_bits(read.u32()?) }))();
            lora.push(entry.ok_or_else(|| truncated("request lora"))?);
        }
        command.lora = Cow::Owned(lora);
    }
    Ok(())
}

fn decode_instruction<'a>(read: &mut Reader<'a>, command: &mut Command<'a>) -> Result<()> {
    let invalid = || Error::invalid("TP control instruction is invalid");
    let i = &mut command.instruction;
    let fixed = (|| {
        let op = read.u32()?;
        i.index = read.u64()?;
        i.state = read.u32()?;
        i.token = read.u32()? as i32;
        i.offset = read.u32()?;
        i.count = read.u32()?;
        i.prompt_size = read.u32()?;
        i.digest = read.u64()?;
        i.rng = read.u64()?;
        i.pending = read.u32()? as i32;
        i.component = read.u32()?;
        i.is_private = read.u32()?;
        i.first = read.u64()?;
        i.end = read.u64()?;
        i.key = read.u64()?;
        i.key_first = read.u64()?;
        Some((op, read.u32()?))
    })();
    let (op, position_count) = fixed.ok_or_else(invalid)?;
    if op > u32::from(op::INSTALL_LORA) || position_count as usize > MAX_CACHE_POSITIONS {
        return Err(invalid());
    }
    i.op = op as u8;
    let mut positions = Vec::with_capacity(position_count as usize);
    for _ in 0..position_count {
        let position = (|| Some(GufoTpPosition { component: read.u32()?, rows: read.u64()? }))();
        positions.push(position.ok_or_else(invalid)?);
    }
    i.positions = Cow::Owned(positions);
    let tail =
        (|| Some((read.u32()?, read.u32()?, read.u32()?, read.u32()?, read.u32()?, read.u32()?)))();
    let (batch_drafts, lookahead, prompt_end, prefill_plan, drafts, batch_size) =
        tail.ok_or_else(invalid)?;
    if batch_size as usize > MAX_BATCH_MEMBERS {
        return Err(invalid());
    }
    (i.batch_drafts, i.lookahead, i.prompt_end, i.prefill_plan, i.drafts) =
        (batch_drafts, lookahead, prompt_end, prefill_plan, drafts);
    let mut batch = Vec::with_capacity(batch_size as usize);
    for _ in 0..batch_size {
        let member = (|| {
            Some(GufoTpBatchMember {
                sequence: read.u64()?,
                state: read.u32()?,
                token: read.u32()? as i32,
                count: read.u32()?,
                rng: read.u64()?,
                pending: read.u32()? as i32,
                drafts: read.u32()?,
            })
        })();
        batch.push(member.ok_or_else(|| truncated("instruction batch"))?);
    }
    i.batch = Cow::Owned(batch);
    Ok(())
}

/// Decodes and validates the payload of a command frame whose header carried
/// `sequence`.
pub fn decode(payload: &[u8], sequence: u64) -> Result<Command<'_>> {
    let mut read = Reader::new(payload);
    let (embedded, kind) = (read.u64(), read.u32());
    if embedded != Some(sequence) || kind.is_none() {
        return Err(Error::invalid("TP control command header is invalid"));
    }
    let mut command = Command { sequence, ..Command::default() };
    match kind.unwrap() {
        1 => decode_request(&mut read, &mut command)?,
        2 => {
            command.kind = KIND_INSTRUCTION;
            decode_instruction(&mut read, &mut command)?;
        }
        3 => command.kind = KIND_GOODBYE,
        _ => return Err(Error::invalid("TP control command kind is invalid")),
    }
    if read.remaining() != 0 {
        return Err(Error::invalid("TP control command payload has trailing bytes"));
    }
    validate(&command)?;
    Ok(command)
}
