//! The C interface; see include/gufo/tp_wire.h.
#![allow(unsafe_code)]

use crate::abi::*;
use crate::command::{Command, ConstraintSource, Instruction, Tool};
use crate::error::Error;
use crate::frame::{Kind, Opener, Sealer};
use crate::handshake::{Channel, HELLO_BYTES, Handshake, NONCE_BYTES, PROOF_BYTES};
use crate::response::Response;
use crate::{bulk, command, config, link, response};
use gufo_ffi::{guard, input, output, try_box};
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTpStatus {
    Ok = 0,
    /// The peer's bytes, or a frame the caller asked to send, break the
    /// protocol; the error sink has the reason.
    Invalid = 1,
    /// A tag or token proof did not match.
    Authentication = 2,
    /// The channel refused an earlier frame, or calls came out of order.
    State = 3,
    /// A callback reported failure; the caller knows why.
    Stopped = 4,
    /// A frame buffer could not be allocated.
    Memory = 5,
    /// A null argument, or a bug.
    Internal = 6,
}

/// Receives bytes valid during the call; returns 0, or nonzero to stop.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpSink {
    pub context: *mut c_void,
    pub write: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int>,
}

/// Receives a decoded command valid during the call; returns 0 or nonzero.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpCommandSink {
    pub context: *mut c_void,
    pub accept: Option<unsafe extern "C" fn(*mut c_void, *const GufoTpCommand) -> c_int>,
}

/// Receives a decoded response valid during the call; returns 0 or nonzero.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTpResponseSink {
    pub context: *mut c_void,
    pub accept: Option<unsafe extern "C" fn(*mut c_void, *const GufoTpResponse) -> c_int>,
}

pub struct GufoTpHandshake(Handshake);
pub struct GufoTpSealer(pub Sealer);
pub struct GufoTpOpener(pub Opener);

impl GufoTpSink {
    /// Calls the sink; `false` when it is missing or stops.
    pub fn send(&self, bytes: &[u8]) -> bool {
        let Some(write) = self.write else { return false };
        // SAFETY: the caller of the exported function supplied a sink whose
        // function accepts `context` and a byte range valid for the call.
        unsafe { write(self.context, gufo_ffi::pointer(bytes), bytes.len()) == 0 }
    }
}

fn status(error: &Error, sink: GufoTpSink) -> GufoTpStatus {
    if sink.write.is_some() {
        // A failing error sink changes nothing: the status reports the error.
        let _ = sink.send(error.message().as_bytes());
    }
    match error {
        Error::Invalid(_) => GufoTpStatus::Invalid,
        Error::Authentication(_) => GufoTpStatus::Authentication,
        Error::State(_) => GufoTpStatus::State,
        Error::Memory => GufoTpStatus::Memory,
    }
}

/// Runs `call` under the panic guard, mapping its error through `sink`.
fn run(error: GufoTpSink, call: impl FnOnce() -> Result<GufoTpStatus, Error>) -> GufoTpStatus {
    guard(GufoTpStatus::Internal, || match call() {
        Ok(status) => status,
        Err(failure) => status(&failure, error),
    })
}

fn internal() -> Result<GufoTpStatus, Error> {
    Ok(GufoTpStatus::Internal)
}

// ---- Handshake ----

/// Starts a handshake for `rank` on `channel` (1 control, 2 bulk) with the
/// token and this connection's fresh nonce; null on a refused token or rank
/// (the error sink has why) or on failure.
///
/// # Safety
/// `token` points to `token_len` readable bytes and `nonce` to 32; `error`'s
/// function, if any, accepts its context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_new(
    channel: u8,
    rank: u8,
    token: *const u8,
    token_len: usize,
    nonce: *const u8,
    error: GufoTpSink,
) -> *mut GufoTpHandshake {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees both ranges.
        let (Some(token), Some(nonce)) =
            (unsafe { input(token, token_len) }, unsafe { input(nonce, NONCE_BYTES) })
        else {
            return std::ptr::null_mut();
        };
        let Some(channel) = Channel::from_u8(channel) else { return std::ptr::null_mut() };
        match Handshake::new(channel, rank, token, nonce.try_into().unwrap()) {
            Ok(handshake) => try_box(GufoTpHandshake(handshake)),
            Err(failure) => {
                status(&failure, error);
                std::ptr::null_mut()
            }
        }
    })
}

/// Writes this rank's 40-byte hello.
///
/// # Safety
/// `handshake` is live and unshared; `out` points to 40 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_hello(
    handshake: *const GufoTpHandshake,
    out: *mut u8,
) -> GufoTpStatus {
    guard(GufoTpStatus::Internal, || {
        // SAFETY: the caller guarantees a live handshake and 40 bytes.
        match (unsafe { handshake.as_ref() }, unsafe { output(out, HELLO_BYTES) }) {
            (Some(handshake), Some(out)) => {
                out.copy_from_slice(&handshake.0.hello());
                GufoTpStatus::Ok
            }
            _ => GufoTpStatus::Internal,
        }
    })
}

/// Checks the peer's hello.
///
/// # Safety
/// `handshake` is live and unshared; `hello` points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_peer_hello(
    handshake: *mut GufoTpHandshake,
    hello: *const u8,
    len: usize,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a live handshake and the range.
        let (Some(handshake), Some(hello)) =
            (unsafe { handshake.as_mut() }, unsafe { input(hello, len) })
        else {
            return internal();
        };
        handshake.0.peer_hello(hello)?;
        Ok(GufoTpStatus::Ok)
    })
}

/// Writes this rank's 32-byte token proof; rank 0 only after
/// `gufo_tp_handshake_check_proof` accepted the peer's.
///
/// # Safety
/// `handshake` is live and unshared; `out` points to 32 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_proof(
    handshake: *const GufoTpHandshake,
    out: *mut u8,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a live handshake and 32 bytes.
        let (Some(handshake), Some(out)) =
            (unsafe { handshake.as_ref() }, unsafe { output(out, PROOF_BYTES) })
        else {
            return internal();
        };
        out.copy_from_slice(&handshake.0.proof()?);
        Ok(GufoTpStatus::Ok)
    })
}

/// Checks the peer's token proof.
///
/// # Safety
/// `handshake` is live and unshared; `proof` points to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_check_proof(
    handshake: *mut GufoTpHandshake,
    proof: *const u8,
    len: usize,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a live handshake and the range.
        let (Some(handshake), Some(proof)) =
            (unsafe { handshake.as_mut() }, unsafe { input(proof, len) })
        else {
            return internal();
        };
        handshake.0.check_proof(proof)?;
        Ok(GufoTpStatus::Ok)
    })
}

/// Hands out the channel's sealer and opener once the peer is proven; the
/// caller frees each.
///
/// # Safety
/// `handshake` is live; `sealer` and `opener` point to writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_handshake_finish(
    handshake: *const GufoTpHandshake,
    sealer: *mut *mut GufoTpSealer,
    opener: *mut *mut GufoTpOpener,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a live handshake and both outputs.
        let (Some(handshake), Some(sealer_out), Some(opener_out)) =
            (unsafe { handshake.as_ref() }, unsafe { sealer.as_mut() }, unsafe { opener.as_mut() })
        else {
            return internal();
        };
        let (seal, open) = handshake.0.finish()?;
        let (seal, open) = (try_box(GufoTpSealer(seal)), try_box(GufoTpOpener(open)));
        if seal.is_null() || open.is_null() {
            // SAFETY: each is null or a box this call made and nobody saw.
            unsafe {
                gufo_ffi::free_box(seal);
                gufo_ffi::free_box(open);
            }
            return Err(Error::Memory);
        }
        (*sealer_out, *opener_out) = (seal, open);
        Ok(GufoTpStatus::Ok)
    })
}

gufo_ffi::export_free! {
    /// Frees a handshake from `gufo_tp_handshake_new`.
    gufo_tp_handshake_free(GufoTpHandshake)
}
gufo_ffi::export_free! {
    /// Frees a sealer from `gufo_tp_handshake_finish`.
    gufo_tp_sealer_free(GufoTpSealer)
}
gufo_ffi::export_free! {
    /// Frees an opener from `gufo_tp_handshake_finish`.
    gufo_tp_opener_free(GufoTpOpener)
}

// ---- C views ----

/// # Safety
/// Every pointer in `c` is valid for its length for `'a`.
unsafe fn command_from_c(c: &GufoTpCommand) -> Option<Command<'_>> {
    // SAFETY: the caller guarantees each range.
    let text = |text: GufoTpText| unsafe { text.get() };
    let source = if c.has_constraint_source != 0 {
        let s = &c.constraint_source;
        // SAFETY: the caller guarantees the tool array.
        let tools = unsafe { input(s.tools, s.tool_count) }?;
        let tools = tools
            .iter()
            .map(|tool| {
                Some(Tool {
                    name: text(tool.name)?,
                    description: text(tool.description)?,
                    parameters_json: text(tool.parameters_json)?,
                    definition_json: text(tool.definition_json)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let flags = [s.response_format_responses, s.parallel_tool_calls, s.history_tool_calls];
        if flags.iter().any(|&flag| flag > 1) || s.initial_output_state > 3 {
            return None;
        }
        Some(ConstraintSource {
            response_format_json: text(s.response_format_json)?,
            response_format_responses: flags[0] != 0,
            parallel_tool_calls: flags[1] != 0,
            initial_output_state: s.initial_output_state,
            history_tool_calls: flags[2] != 0,
            tool_choice: s.tool_choice,
            tools,
        })
    } else {
        None
    };
    let flags = [
        c.cache_prompt,
        c.constrained,
        c.stop_at_eos,
        c.has_constraint_source,
        c.has_reasoning_budget,
    ];
    if flags.iter().any(|&flag| flag > 1) {
        return None;
    }
    let i = &c.instruction;
    Some(Command {
        sequence: c.sequence,
        kind: c.kind,
        max_tokens: c.max_tokens,
        cache_prompt: c.cache_prompt != 0,
        cache_prefix_tokens: c.cache_prefix_tokens,
        // SAFETY: the caller guarantees the token array.
        prompt_tokens: Cow::Borrowed(unsafe { input(c.prompt_tokens, c.prompt_token_count) }?),
        client_id: text(c.client_id)?,
        prompt_context: text(c.prompt_context)?,
        sampling: c.sampling,
        constrained: c.constrained != 0,
        stop_at_eos: c.stop_at_eos != 0,
        constraint_source: source,
        reasoning_budget: (c.has_reasoning_budget != 0).then_some(c.reasoning_budget),
        reasoning_initial: c.reasoning_initial,
        instruction: Instruction {
            op: i.op,
            index: i.index,
            state: i.state,
            token: i.token,
            offset: i.offset,
            count: i.count,
            prompt_size: i.prompt_size,
            digest: i.digest,
            rng: i.rng,
            pending: i.pending,
            component: i.component,
            is_private: i.is_private,
            first: i.first,
            end: i.end,
            key: i.key,
            key_first: i.key_first,
            // SAFETY: the caller guarantees the position array.
            positions: Cow::Borrowed(unsafe { input(i.positions, i.position_count) }?),
            // SAFETY: the caller guarantees the member array.
            batch: Cow::Borrowed(unsafe { input(i.batch, i.batch_count) }?),
            batch_drafts: i.batch_drafts,
            drafts: i.drafts,
            lookahead: i.lookahead,
            prompt_end: i.prompt_end,
            prefill_plan: i.prefill_plan,
        },
    })
}

fn slice_pointer<T>(values: &[T]) -> *const T {
    if values.is_empty() { std::ptr::null() } else { values.as_ptr() }
}

/// The C view of `command`, borrowing it and `tools`.
fn command_to_c(command: &Command, tools: &mut Vec<GufoTpTool>) -> GufoTpCommand {
    let source = command.constraint_source.as_ref();
    tools.extend(source.into_iter().flat_map(|source| &source.tools).map(|tool| GufoTpTool {
        name: GufoTpText::new(tool.name),
        description: GufoTpText::new(tool.description),
        parameters_json: GufoTpText::new(tool.parameters_json),
        definition_json: GufoTpText::new(tool.definition_json),
    }));
    let i = &command.instruction;
    GufoTpCommand {
        sequence: command.sequence,
        reasoning_budget: command.reasoning_budget.unwrap_or(0),
        prompt_tokens: slice_pointer(&command.prompt_tokens),
        prompt_token_count: command.prompt_tokens.len(),
        client_id: GufoTpText::new(command.client_id),
        prompt_context: GufoTpText::new(command.prompt_context),
        sampling: command.sampling,
        constraint_source: GufoTpConstraintSource {
            response_format_json: GufoTpText::new(
                source.map_or(&[], |source| source.response_format_json),
            ),
            tools: slice_pointer(tools),
            tool_count: tools.len(),
            response_format_responses: source
                .is_some_and(|source| source.response_format_responses)
                .into(),
            parallel_tool_calls: source.is_some_and(|source| source.parallel_tool_calls).into(),
            initial_output_state: source.map_or(0, |source| source.initial_output_state),
            history_tool_calls: source.is_some_and(|source| source.history_tool_calls).into(),
            tool_choice: source.map_or(0, |source| source.tool_choice),
        },
        instruction: GufoTpInstruction {
            index: i.index,
            digest: i.digest,
            rng: i.rng,
            first: i.first,
            end: i.end,
            key: i.key,
            key_first: i.key_first,
            positions: slice_pointer(&i.positions),
            position_count: i.positions.len(),
            batch: slice_pointer(&i.batch),
            batch_count: i.batch.len(),
            state: i.state,
            token: i.token,
            offset: i.offset,
            count: i.count,
            prompt_size: i.prompt_size,
            pending: i.pending,
            component: i.component,
            is_private: i.is_private,
            batch_drafts: i.batch_drafts,
            drafts: i.drafts,
            lookahead: i.lookahead,
            prompt_end: i.prompt_end,
            prefill_plan: i.prefill_plan,
            op: i.op,
        },
        max_tokens: command.max_tokens,
        cache_prefix_tokens: command.cache_prefix_tokens,
        kind: command.kind,
        cache_prompt: command.cache_prompt.into(),
        constrained: command.constrained.into(),
        stop_at_eos: command.stop_at_eos.into(),
        has_constraint_source: source.is_some().into(),
        has_reasoning_budget: command.reasoning_budget.is_some().into(),
        reasoning_initial: command.reasoning_initial,
    }
}

/// # Safety
/// Every pointer in `c` is valid for its length for `'a`.
unsafe fn response_from_c(c: &GufoTpResponse) -> Option<Response<'_>> {
    Some(Response {
        sequence: c.sequence,
        kind: c.kind,
        instruction_index: c.instruction_index,
        // SAFETY: the caller guarantees the token array.
        tokens: Cow::Borrowed(unsafe { input(c.tokens, c.token_count) }?),
        draft_tokens: c.draft_tokens,
        draft_accepted_tokens: c.draft_accepted_tokens,
        cached_prompt_tokens: c.cached_prompt_tokens,
        cache_snapshot_bytes: c.cache_snapshot_bytes,
        // SAFETY: the caller guarantees the error range.
        error: unsafe { c.error.get() }?,
    })
}

fn response_to_c(response: &Response) -> GufoTpResponse {
    GufoTpResponse {
        sequence: response.sequence,
        instruction_index: response.instruction_index,
        draft_tokens: response.draft_tokens,
        draft_accepted_tokens: response.draft_accepted_tokens,
        cache_snapshot_bytes: response.cache_snapshot_bytes,
        tokens: slice_pointer(&response.tokens),
        token_count: response.tokens.len(),
        error: GufoTpText::new(response.error),
        cached_prompt_tokens: response.cached_prompt_tokens,
        kind: response.kind,
    }
}

// ---- Validation without a channel ----

/// Checks a command against the protocol's rules, as sealing it would.
///
/// # Safety
/// `command` and every range in it are valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_validate_command(
    command: *const GufoTpCommand,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees the command and its ranges.
        let Some(command) = unsafe { command.as_ref() }.and_then(|c| unsafe { command_from_c(c) })
        else {
            return internal();
        };
        command::validate(&command)?;
        Ok(GufoTpStatus::Ok)
    })
}

/// Checks a response against the protocol's rules, as sealing it would.
///
/// # Safety
/// `response` and every range in it are valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_validate_response(
    response: *const GufoTpResponse,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees the response and its ranges.
        let Some(response) =
            unsafe { response.as_ref() }.and_then(|c| unsafe { response_from_c(c) })
        else {
            return internal();
        };
        response::validate(&response)?;
        Ok(GufoTpStatus::Ok)
    })
}

// ---- Sealing ----

/// Seals one frame and hands it to `frame` in one call.
///
/// # Safety
/// `sealer` is live and used by one call at a time.
unsafe fn seal(
    sealer: *mut GufoTpSealer,
    kind: Kind,
    sequence: u64,
    frame: GufoTpSink,
    encode: impl FnOnce(&mut crate::wire::Writer) -> Result<(), Error>,
) -> Result<GufoTpStatus, Error> {
    // SAFETY: the caller guarantees a live, unshared sealer.
    let Some(sealer) = (unsafe { sealer.as_mut() }) else { return internal() };
    let bytes = sealer.0.seal(kind, sequence, encode)?;
    Ok(if frame.send(&bytes) { GufoTpStatus::Ok } else { GufoTpStatus::Stopped })
}

/// Seals this rank's configuration.
///
/// # Safety
/// `sealer` is live and unshared; `value` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_seal_config(
    sealer: *mut GufoTpSealer,
    value: *const GufoTpConfig,
    frame: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a readable value.
        let Some(value) = (unsafe { value.as_ref() }) else { return internal() };
        // SAFETY: the caller guarantees the sealer.
        unsafe { seal(sealer, Kind::Hello, 0, frame, |out| config::encode(value, out)) }
    })
}

/// Validates and seals a command.
///
/// # Safety
/// `sealer` is live and unshared; `value` and its ranges are readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_seal_command(
    sealer: *mut GufoTpSealer,
    value: *const GufoTpCommand,
    frame: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees the command and its ranges.
        let Some(value) = unsafe { value.as_ref() }.and_then(|c| unsafe { command_from_c(c) })
        else {
            return internal();
        };
        // SAFETY: the caller guarantees the sealer.
        unsafe {
            seal(sealer, Kind::Command, value.sequence, frame, |out| command::encode(&value, out))
        }
    })
}

/// Validates and seals a response.
///
/// # Safety
/// `sealer` is live and unshared; `value` and its ranges are readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_seal_response(
    sealer: *mut GufoTpSealer,
    value: *const GufoTpResponse,
    frame: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees the response and its ranges.
        let Some(value) = unsafe { value.as_ref() }.and_then(|c| unsafe { response_from_c(c) })
        else {
            return internal();
        };
        // SAFETY: the caller guarantees the sealer.
        unsafe {
            seal(sealer, Kind::Response, value.sequence, frame, |out| response::encode(&value, out))
        }
    })
}

/// Seals a bulk frame; `header.bytes` must equal `len`.
///
/// # Safety
/// `sealer` is live and unshared; `header` is readable and `payload` points
/// to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_seal_bulk(
    sealer: *mut GufoTpSealer,
    header: *const GufoTpBulkHeader,
    payload: *const u8,
    len: usize,
    frame: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees the header and payload.
        let (Some(header), Some(payload)) =
            (unsafe { header.as_ref() }, unsafe { input(payload, len) })
        else {
            return internal();
        };
        // SAFETY: the caller guarantees the sealer.
        unsafe { seal(sealer, Kind::Bulk, 0, frame, |out| bulk::encode(header, payload, out)) }
    })
}

/// Seals a receive queue's description.
///
/// # Safety
/// `sealer` is live and unshared; `value` is readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_seal_link(
    sealer: *mut GufoTpSealer,
    value: *const GufoTpLinkInfo,
    frame: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a readable value.
        let Some(value) = (unsafe { value.as_ref() }) else { return internal() };
        // SAFETY: the caller guarantees the sealer.
        unsafe { seal(sealer, Kind::Link, 0, frame, |out| link::encode(value, out)) }
    })
}

// ---- Opening ----

/// Reads a frame's 24-byte header, which must be of `kind` (1 hello, 2
/// command, 3 response, 4 bulk, 5 link); reports its sequence and how many
/// bytes follow it.
///
/// # Safety
/// `opener` is live and unshared; `header` points to `len` readable bytes;
/// `sequence` and `body_bytes` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_header(
    opener: *mut GufoTpOpener,
    header: *const u8,
    len: usize,
    kind: u16,
    sequence: *mut u64,
    body_bytes: *mut usize,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees each pointer.
        let (Some(opener), Some(header), Some(sequence), Some(body_bytes), Some(kind)) = (
            unsafe { opener.as_mut() },
            unsafe { input(header, len) },
            unsafe { sequence.as_mut() },
            unsafe { body_bytes.as_mut() },
            Kind::from_u16(kind),
        ) else {
            return internal();
        };
        let (decoded, body) = opener.0.header(header, kind)?;
        (*sequence, *body_bytes) = (decoded.sequence, body);
        Ok(GufoTpStatus::Ok)
    })
}

/// Checks the tag of the frame whose header came last and decodes its
/// payload with `decode`; a refused payload ends the channel.
///
/// # Safety
/// `opener` is live and unshared; `body` points to `len` readable bytes.
unsafe fn open(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    decode: impl FnOnce(&[u8], u64) -> Result<GufoTpStatus, Error>,
) -> Result<GufoTpStatus, Error> {
    // SAFETY: the caller guarantees the opener and the body.
    let (Some(opener), Some(body)) = (unsafe { opener.as_mut() }, unsafe { input(body, len) })
    else {
        return internal();
    };
    let (header, payload) = opener.0.body(body)?;
    // The counter has moved past this frame, so the channel ends unless its
    // payload decodes, also when `decode` panics and `run` catches it.
    let mut pending = RefuseUnlessDecoded(&mut opener.0, true);
    let result = decode(payload, header.sequence);
    pending.1 = !matches!(result, Ok(GufoTpStatus::Ok));
    result
}

/// Refuses the opener when dropped while still armed.
struct RefuseUnlessDecoded<'a>(&'a mut Opener, bool);

impl Drop for RefuseUnlessDecoded<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.refuse();
        }
    }
}

/// Opens a configuration frame into `out`.
///
/// # Safety
/// As `gufo_tp_open_header`; `body` points to `len` readable bytes and `out`
/// is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_config(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    out: *mut GufoTpConfig,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a writable output.
        let Some(out) = (unsafe { out.as_mut() }) else { return internal() };
        // SAFETY: the caller guarantees the opener and the body.
        unsafe {
            open(opener, body, len, |payload, sequence| {
                if sequence != 0 {
                    return Err(Error::invalid("TP control hello sequence is invalid"));
                }
                *out = config::decode(payload)?;
                Ok(GufoTpStatus::Ok)
            })
        }
    })
}

/// Opens and validates a command frame, handing the command to `accept`.
///
/// # Safety
/// As `gufo_tp_open_config`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_command(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    accept: GufoTpCommandSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        let Some(deliver) = accept.accept else { return internal() };
        // SAFETY: the caller guarantees the opener and the body.
        unsafe {
            open(opener, body, len, |payload, sequence| {
                let command = command::decode(payload, sequence)?;
                let mut tools = Vec::new();
                let view = command_to_c(&command, &mut tools);
                // SAFETY: the view borrows `command` and `tools`, which live
                // across the call.
                Ok(if deliver(accept.context, &view) == 0 {
                    GufoTpStatus::Ok
                } else {
                    GufoTpStatus::Stopped
                })
            })
        }
    })
}

/// Opens and validates a response frame, handing the response to `accept`.
///
/// # Safety
/// As `gufo_tp_open_config`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_response(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    accept: GufoTpResponseSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        let Some(deliver) = accept.accept else { return internal() };
        // SAFETY: the caller guarantees the opener and the body.
        unsafe {
            open(opener, body, len, |payload, sequence| {
                let response = response::decode(payload, sequence)?;
                let view = response_to_c(&response);
                // SAFETY: the view borrows `response`, which lives across the
                // call.
                Ok(if deliver(accept.context, &view) == 0 {
                    GufoTpStatus::Ok
                } else {
                    GufoTpStatus::Stopped
                })
            })
        }
    })
}

/// Opens a bulk frame: its header into `header`, its payload to `payload`
/// (called once, also for an empty payload).
///
/// # Safety
/// As `gufo_tp_open_config`; `header` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_bulk(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    header: *mut GufoTpBulkHeader,
    payload: GufoTpSink,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a writable header.
        let Some(header) = (unsafe { header.as_mut() }) else { return internal() };
        // SAFETY: the caller guarantees the opener and the body.
        unsafe {
            open(opener, body, len, |frame, _| {
                let (decoded, bytes) = bulk::decode(frame)?;
                *header = decoded;
                Ok(if payload.send(bytes) { GufoTpStatus::Ok } else { GufoTpStatus::Stopped })
            })
        }
    })
}

/// Opens a receive queue's description into `out`.
///
/// # Safety
/// As `gufo_tp_open_config`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_tp_open_link(
    opener: *mut GufoTpOpener,
    body: *const u8,
    len: usize,
    out: *mut GufoTpLinkInfo,
    error: GufoTpSink,
) -> GufoTpStatus {
    run(error, || {
        // SAFETY: the caller guarantees a writable output.
        let Some(out) = (unsafe { out.as_mut() }) else { return internal() };
        // SAFETY: the caller guarantees the opener and the body.
        unsafe {
            open(opener, body, len, |payload, _| {
                *out = link::decode(payload)?;
                Ok(GufoTpStatus::Ok)
            })
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::HEADER_BYTES;

    #[test]
    fn a_panic_while_decoding_ends_the_channel() {
        let token = [7u8; 32];
        let mut zero = Handshake::new(Channel::Control, 0, &token, [1; 32]).unwrap();
        let mut one = Handshake::new(Channel::Control, 1, &token, [2; 32]).unwrap();
        one.peer_hello(&zero.hello()).unwrap();
        zero.peer_hello(&one.hello()).unwrap();
        zero.check_proof(&one.proof().unwrap()).unwrap();
        one.check_proof(&zero.proof().unwrap()).unwrap();
        let (mut sealer, _) = zero.finish().unwrap();
        let (_, opener) = one.finish().unwrap();
        let mut opener = GufoTpOpener(opener);
        let mut frames = (0..2u64).map(|sequence| {
            sealer
                .seal(Kind::Command, sequence, |out| {
                    out.bytes(b"payload");
                    Ok(())
                })
                .unwrap()
        });
        let (first, second) = (frames.next().unwrap(), frames.next().unwrap());
        opener.0.header(&first[..HEADER_BYTES], Kind::Command).unwrap();
        let body = &first[HEADER_BYTES..];
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: the opener is live and `body` is a live slice.
            unsafe { open(&mut opener, body.as_ptr(), body.len(), |_, _| panic!("decoder bug")) }
        }));
        assert!(caught.is_err());
        assert!(matches!(
            opener.0.header(&second[..HEADER_BYTES], Kind::Command),
            Err(Error::State(_))
        ));
    }
}
