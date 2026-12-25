//! The C interface; `include/gufo/json_grammar.h` documents it.
#![allow(unsafe_code)]

use std::borrow::Cow;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

use gufo_ffi::{Text, export_free, guard, guard_or};

use crate::chars::Chars;
use crate::envelope::{Calls, Tool};
use crate::error::{Failure, Result};
use crate::grammar::Grammar;
use crate::masks::{Masks, SLOTS};
use crate::matcher::{self, Stack, Stacks, WhitespaceStyle};
use crate::reasoning::Phase;
use crate::regex::UnicodeSets;
use crate::syntax::{TaggedArguments, ToolSyntax, ValueSyntax};
use crate::tools::{self, ArgumentSyntax};
use crate::vocabulary::Vocabulary;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoJsonStatus {
    Complete = 0,
    Rejected = 1,
    Empty = 2,
    Argument = 3,
    Unreadable = 4,
    Runtime = 5,
    Range = 6,
    NoMemory = 7,
    Stopped = 8,
    Invalid = 9,
    Internal = 10,
}

pub type GufoJsonBytesFn = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);
pub type GufoJsonPieceFn =
    unsafe extern "C" fn(context: *mut c_void, token: u32, text: *mut Text, stop: *mut u8) -> c_int;
pub type GufoJsonRangeFn = unsafe extern "C" fn(sink: *mut c_void, first: u32, last: u32);
pub type GufoJsonStringFn =
    unsafe extern "C" fn(sink: *mut c_void, codepoints: *const u32, len: usize);
pub type GufoJsonSetFn = unsafe extern "C" fn(
    context: *mut c_void,
    pattern: *const u8,
    len: usize,
    add: GufoJsonRangeFn,
    add_string: GufoJsonStringFn,
    sink: *mut c_void,
) -> c_int;

const SET_RESOLVED: c_int = 0;
const SET_REJECTED: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoJsonCalls {
    context: *mut c_void,
    error: Option<GufoJsonBytesFn>,
    sets: Option<GufoJsonSetFn>,
}

pub struct GufoJsonGrammar(Arc<Grammar>);
pub struct GufoJsonState(Stacks);
pub struct GufoJsonVocabulary(Vocabulary);
pub struct GufoJsonMasks(Masks);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoJsonToolSyntax {
    open: Text,
    name_prefix: Text,
    name_suffix: Text,
    repeat_prefix: Text,
    repeat_suffix: Text,
    close: Text,
    call_separator: Text,
    block_close: Text,
    name_delimiters: Text,
    string_open: Text,
    string_close: Text,
    parameter_open: Text,
    raw_value_open: Text,
    typed_value_open: Text,
    value_close: Text,
    parameter_separator: Text,
    value_close_prefix: Text,
    value_close_suffix: Text,
    xml_item: Text,
    bare_keys: u8,
    whitespace: u8,
    sorted_keys: u8,
    any_order_root: u8,
    keyword_root: u8,
    tagged: u8,
    reasoning_header: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoJsonTool {
    name: Text,
    arguments: *const GufoJsonGrammar,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoJsonGrammarInfo {
    id: *const c_void,
    prompt: Text,
    stop_only_when_complete: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoJsonWhitespace {
    after_open: Text,
    before_close: Text,
    after_colon: Text,
    after_comma: Text,
}

export_free! {
    /// Frees a grammar any `gufo_json_grammar_*` function handed out.
    gufo_json_grammar_free(GufoJsonGrammar)
}
export_free! {
    /// Frees a state any `gufo_json_*` function handed out.
    gufo_json_state_free(GufoJsonState)
}
export_free! {
    /// Frees a vocabulary from `gufo_json_vocabulary_new`.
    gufo_json_vocabulary_free(GufoJsonVocabulary)
}
export_free! {
    /// Frees masks from `gufo_json_masks_new`.
    gufo_json_masks_free(GufoJsonMasks)
}

/// Why a call has no result.
enum Refusal {
    /// The caller broke the interface's contract.
    Invalid,
    Failed(Failure),
}

impl From<Failure> for Refusal {
    fn from(failure: Failure) -> Self {
        Self::Failed(failure)
    }
}

type Answer<T> = std::result::Result<T, Refusal>;

fn valid<T>(value: Option<T>) -> Answer<T> {
    value.ok_or(Refusal::Invalid)
}

impl GufoJsonCalls {
    /// Runs `call` with the callbacks and reports how it ended.
    ///
    /// # Safety
    /// `calls` is null or points to callbacks that may be called with their
    /// context until this returns.
    unsafe fn run(calls: *const Self, call: impl FnOnce(&Self) -> Answer<()>) -> GufoJsonStatus {
        // SAFETY: the caller guarantees a readable value or null.
        let Some(calls) = (unsafe { calls.as_ref() }) else { return GufoJsonStatus::Invalid };
        guard(GufoJsonStatus::Internal, || match call(calls) {
            Ok(()) => GufoJsonStatus::Complete,
            Err(Refusal::Invalid) => GufoJsonStatus::Invalid,
            Err(Refusal::Failed(failure)) => calls.report(&failure),
        })
    }

    fn report(&self, failure: &Failure) -> GufoJsonStatus {
        let (status, reason) = match failure {
            Failure::Rejected(reason) => (GufoJsonStatus::Rejected, reason.as_str()),
            Failure::Empty(reason) => (GufoJsonStatus::Empty, reason.as_str()),
            Failure::Argument(message) => (GufoJsonStatus::Argument, *message),
            Failure::Unreadable(message) => (GufoJsonStatus::Unreadable, message.as_str()),
            Failure::Runtime(message) => (GufoJsonStatus::Runtime, *message),
            Failure::Range => return GufoJsonStatus::Range,
            Failure::NoMemory => return GufoJsonStatus::NoMemory,
            Failure::Stopped => return GufoJsonStatus::Stopped,
        };
        self.write(self.error, reason.as_bytes());
        status
    }

    fn write(&self, write: Option<GufoJsonBytesFn>, bytes: &[u8]) {
        if let Some(write) = write {
            // SAFETY: `run`'s caller allows calling the callbacks with their
            // context; `bytes` lives until the call returns.
            unsafe { write(self.context, bytes.as_ptr(), bytes.len()) };
        }
    }
}

/// Collects a set the caller reports.
#[derive(Default)]
struct SetSink {
    chars: Chars,
    failed: bool,
}

unsafe extern "C" fn add_range(sink: *mut c_void, first: u32, last: u32) {
    // SAFETY: `resolve` passes its live `SetSink`, which nothing else borrows
    // during the callback.
    let sink = unsafe { &mut *sink.cast::<SetSink>() };
    let added = guard(false, || {
        sink.chars.add(first, last);
        true
    });
    sink.failed |= !added;
}

unsafe extern "C" fn add_string(sink: *mut c_void, codepoints: *const u32, len: usize) {
    // SAFETY: as in `add_range`.
    let sink = unsafe { &mut *sink.cast::<SetSink>() };
    // SAFETY: the callback passes `len` readable codepoints.
    let string = unsafe { gufo_ffi::input(codepoints, len) };
    let added = guard(false, || string.map(|string| sink.chars.add_string(string)).is_some());
    sink.failed |= !added;
}

impl UnicodeSets for GufoJsonCalls {
    fn resolve(&self, pattern: &str) -> Result<Option<Chars>> {
        let sets = self.sets.ok_or(Failure::Stopped)?;
        let mut sink = SetSink::default();
        // SAFETY: `run`'s caller allows calling `sets` with its context;
        // `pattern` and `sink` live until it returns.
        let status = unsafe {
            sets(
                self.context,
                pattern.as_ptr(),
                pattern.len(),
                add_range,
                add_string,
                std::ptr::from_mut(&mut sink).cast(),
            )
        };
        match status {
            SET_RESOLVED if !sink.failed => Ok(Some(sink.chars)),
            SET_REJECTED => Ok(None),
            _ => Err(Failure::Stopped),
        }
    }
}

/// Copies a text of the caller.
///
/// # Safety
/// `text` points to `len` readable bytes, or `len` is 0.
unsafe fn copy(text: Text) -> Answer<Vec<u8>> {
    // SAFETY: the caller guarantees `len` readable bytes.
    valid(unsafe { text.get() }).map(<[u8]>::to_vec)
}

impl GufoJsonToolSyntax {
    /// # Safety
    /// `syntax` is null or points to a syntax whose texts are readable.
    unsafe fn read(syntax: *const Self) -> Answer<Option<ToolSyntax>> {
        // SAFETY: the caller guarantees a readable value or null.
        let Some(syntax) = (unsafe { syntax.as_ref() }) else { return Ok(None) };
        // SAFETY: the caller guarantees that the texts are readable.
        let copy = |text| unsafe { copy(text) };
        let tagged = TaggedArguments {
            parameter_open: copy(syntax.parameter_open)?,
            raw_value_open: copy(syntax.raw_value_open)?,
            typed_value_open: copy(syntax.typed_value_open)?,
            value_close: copy(syntax.value_close)?,
            parameter_separator: copy(syntax.parameter_separator)?,
            value_close_prefix: copy(syntax.value_close_prefix)?,
            value_close_suffix: copy(syntax.value_close_suffix)?,
            xml_item: copy(syntax.xml_item)?,
        };
        Ok(Some(ToolSyntax {
            open: copy(syntax.open)?,
            name_prefix: copy(syntax.name_prefix)?,
            name_suffix: copy(syntax.name_suffix)?,
            repeat_prefix: copy(syntax.repeat_prefix)?,
            repeat_suffix: copy(syntax.repeat_suffix)?,
            close: copy(syntax.close)?,
            call_separator: copy(syntax.call_separator)?,
            block_close: copy(syntax.block_close)?,
            name_delimiters: copy(syntax.name_delimiters)?,
            values: ValueSyntax {
                string_open: copy(syntax.string_open)?,
                string_close: copy(syntax.string_close)?,
                bare_keys: syntax.bare_keys != 0,
                whitespace: syntax.whitespace != 0,
                sorted_keys: syntax.sorted_keys != 0,
                any_order_root: syntax.any_order_root != 0,
                keyword_root: syntax.keyword_root != 0,
            },
            tagged: (syntax.tagged != 0).then_some(tagged),
            reasoning_header: syntax.reasoning_header != 0,
        }))
    }
}

/// Hands `value` to the caller.
///
/// # Safety
/// `out` is null or writable.
unsafe fn hand_out<T>(out: *mut *mut T, value: T) -> Answer<()> {
    // SAFETY: the caller guarantees a writable place or null.
    let out = valid(unsafe { out.as_mut() })?;
    let handle = gufo_ffi::try_box(value);
    if handle.is_null() {
        return Err(Failure::NoMemory.into());
    }
    *out = handle;
    Ok(())
}

/// Hands out a state, or null for one without continuations.
///
/// # Safety
/// `out` is null or writable.
unsafe fn hand_out_state(out: *mut *mut GufoJsonState, state: Stacks) -> Answer<()> {
    if state.is_empty() {
        return valid((!out.is_null()).then_some(()));
    }
    // SAFETY: the caller guarantees a writable place or null.
    unsafe { hand_out(out, GufoJsonState(state)) }
}

/// The schema's text. JSON over HTTP is valid UTF-8; what a caller built itself reads as with
/// U+FFFD in place of what is not.
fn schema_text(schema: Option<&[u8]>) -> Answer<Cow<'_, str>> {
    valid(schema.map(String::from_utf8_lossy))
}

/// The stacks of a state; none for null.
///
/// # Safety
/// `state` is null or a live handle.
unsafe fn stacks<'a>(state: *const GufoJsonState) -> &'a [Stack] {
    // SAFETY: the caller guarantees a live handle or null.
    unsafe { state.as_ref() }.map_or(&[], |state| &state.0)
}

/// The work that all schemas of one request may take together.
#[unsafe(no_mangle)]
pub extern "C" fn gufo_json_request_work() -> u64 {
    crate::work::MAX_REQUEST
}

/// # Safety
/// `schema` and `calls` are readable as documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_response(
    schema: Text,
    strict: u8,
    open_objects: u8,
    work: *mut u64,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |calls: &GufoJsonCalls| {
        // SAFETY: the caller guarantees readable text.
        let schema = schema_text(unsafe { schema.get() })?;
        // SAFETY: the caller guarantees that `work` is null or writable.
        let work = unsafe { work.as_mut() };
        let grammar = tools::response(&schema, strict != 0, open_objects != 0, work, calls)?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `calls` is readable as documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_object(
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    // SAFETY: the caller guarantees that `out` is writable.
    let call = |_: &GufoJsonCalls| unsafe { hand_out(out, GufoJsonGrammar(tools::object()?)) };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `schema`, `syntax` and `calls` are readable as documented; `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_arguments(
    schema: Text,
    strict: u8,
    syntax: *const GufoJsonToolSyntax,
    work: *mut u64,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |calls: &GufoJsonCalls| {
        // SAFETY: the caller guarantees readable text.
        let schema = schema_text(unsafe { schema.get() })?;
        // SAFETY: the caller guarantees a readable syntax or null.
        let syntax = unsafe { GufoJsonToolSyntax::read(syntax) }?;
        // SAFETY: the caller guarantees that `work` is null or writable.
        let work = unsafe { work.as_mut() };
        let grammar = tools::arguments(&schema, strict != 0, syntax.as_ref(), work, calls)?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `syntax` and `calls` are readable as documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_open_arguments(
    syntax: *const GufoJsonToolSyntax,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |calls: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a readable syntax or null.
        let syntax = unsafe { GufoJsonToolSyntax::read(syntax) }?;
        let grammar = match &syntax {
            None => tools::object()?,
            Some(syntax) => tools::open_arguments(&ArgumentSyntax::of(Some(syntax))?, calls)?,
        };
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `answer` is null or a live handle; `tools` points to `count` tools with
/// readable names and live grammars; `syntax` and `calls` are readable as
/// documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_with_tools(
    answer: *const GufoJsonGrammar,
    tools: *const GufoJsonTool,
    count: usize,
    required: u8,
    parallel: u8,
    syntax: *const GufoJsonToolSyntax,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a live handle or null.
        let answer = unsafe { answer.as_ref() }.map(|answer| Arc::clone(&answer.0));
        // SAFETY: the caller guarantees `count` readable tools.
        let tools = valid(unsafe { gufo_ffi::input(tools, count) })?
            .iter()
            .map(|tool| {
                // SAFETY: the caller guarantees live grammars.
                let arguments = valid(unsafe { tool.arguments.as_ref() })?;
                // SAFETY: the caller guarantees readable names.
                let name = unsafe { copy(tool.name) }?;
                Ok(Tool { name, arguments: Arc::clone(&arguments.0) })
            })
            .collect::<Answer<Vec<Tool>>>()?;
        // SAFETY: the caller guarantees a readable syntax or null.
        let syntax = unsafe { GufoJsonToolSyntax::read(syntax) }?;
        let calls = Calls { required: required != 0, parallel: parallel != 0 };
        let Some(grammar) = tools::with_tools(answer, tools, calls, syntax)? else {
            return Ok(());
        };
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `syntax`, `end` and `calls` are readable as documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_without_tools(
    syntax: *const GufoJsonToolSyntax,
    end: Text,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a readable syntax or null.
        let syntax = unsafe { GufoJsonToolSyntax::read(syntax) }?;
        // SAFETY: the caller guarantees readable text.
        let grammar = tools::without_tools(syntax, unsafe { copy(end) }?)?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `answer` is null or a live handle; the texts and `calls` are readable as
/// documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_with_reasoning(
    answer: *const GufoJsonGrammar,
    close: Text,
    open: Text,
    strict: usize,
    open_required: u8,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonGrammar,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a live handle or null.
        let answer = valid(unsafe { answer.as_ref() })?;
        // SAFETY: the caller guarantees readable texts.
        let (close, open) = unsafe { (copy(close)?, copy(open)?) };
        let phase = Phase { close, open, strict, open_required: open_required != 0 };
        let grammar = tools::with_reasoning(Arc::clone(&answer.0), phase)?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonGrammar(grammar)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `grammar` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_info(
    grammar: *const GufoJsonGrammar,
) -> GufoJsonGrammarInfo {
    // SAFETY: the caller guarantees a live handle or null.
    match unsafe { grammar.as_ref() } {
        Some(GufoJsonGrammar(grammar)) => GufoJsonGrammarInfo {
            id: Arc::as_ptr(grammar).cast(),
            prompt: Text::new(grammar.prompt.as_bytes()),
            stop_only_when_complete: u8::from(grammar.stop_only_when_complete),
        },
        None => GufoJsonGrammarInfo {
            id: std::ptr::null(),
            prompt: Text::EMPTY,
            stop_only_when_complete: 0,
        },
    }
}

/// # Safety
/// `grammar` is null or a live handle; `write` may be called with the context
/// of `calls`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_grammar_describe(
    grammar: *const GufoJsonGrammar,
    write: Option<GufoJsonBytesFn>,
    calls: *const GufoJsonCalls,
) -> GufoJsonStatus {
    let call = |calls: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a live handle or null.
        let grammar = valid(unsafe { grammar.as_ref() })?;
        calls.write(write, grammar.0.describe()?.as_bytes());
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `reference` and `calls` are readable as documented; `segment` may be called
/// with `context`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_reference(
    reference: Text,
    segment: Option<GufoJsonBytesFn>,
    context: *mut c_void,
    calls: *const GufoJsonCalls,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees readable text.
        let reference = schema_text(unsafe { reference.get() })?;
        let segments = GufoJsonCalls { context, error: None, sets: None };
        for decoded in crate::json::pointer_segments(&reference)? {
            segments.write(segment, decoded?.as_bytes());
        }
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `grammar` is null or a live handle; `calls` is readable as documented;
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_start(
    grammar: *const GufoJsonGrammar,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonState,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a live handle or null.
        let grammar = valid(unsafe { grammar.as_ref() })?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out_state(out, matcher::start(&grammar.0)?.0) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// The handles are null or live; `calls` is readable as documented; `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_advance(
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    byte: u8,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonState,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (grammar, state) = unsafe { (valid(grammar.as_ref())?, stacks(state)) };
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out_state(out, matcher::advance(&grammar.0, state, byte)?) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// Both are null or live handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_equal(
    a: *const GufoJsonState,
    b: *const GufoJsonState,
) -> u8 {
    // SAFETY: the caller guarantees live handles or null.
    let (a, b) = unsafe { (stacks(a), stacks(b)) };
    u8::from(a == b)
}

/// # Safety
/// `state` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_complete(state: *const GufoJsonState) -> u8 {
    // SAFETY: the caller guarantees a live handle or null.
    u8::from(matcher::is_complete(unsafe { stacks(state) }))
}

/// # Safety
/// Both are null or live handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_in_reasoning(
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
) -> u8 {
    // SAFETY: the caller guarantees live handles or null.
    let (grammar, state) = unsafe { (grammar.as_ref(), stacks(state)) };
    guard(0, || u8::from(grammar.is_some_and(|grammar| matcher::in_reasoning(&grammar.0, state))))
}

/// # Safety
/// The handles are null or live; `style` is null or readable with its texts;
/// `write` may be called with the context of `calls`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_forced_prefix(
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    max_bytes: usize,
    style: *const GufoJsonWhitespace,
    previous_byte: u8,
    write: Option<GufoJsonBytesFn>,
    calls: *const GufoJsonCalls,
) -> GufoJsonStatus {
    let call = |calls: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (grammar, state) = unsafe { (valid(grammar.as_ref())?, stacks(state)) };
        // SAFETY: the caller guarantees a readable style or null.
        let style = unsafe { style.as_ref() }.map(|style| {
            // Null data is a place that was not seen.
            let read = |text: Text| {
                if text.data.is_null() {
                    return None;
                }
                // SAFETY: the caller guarantees readable texts.
                unsafe { text.get() }
            };
            WhitespaceStyle {
                after_open: read(style.after_open),
                before_close: read(style.before_close),
                after_colon: read(style.after_colon),
                after_comma: read(style.after_comma),
            }
        });
        let forced =
            matcher::forced_prefix(&grammar.0, state, max_bytes, style.as_ref(), previous_byte)?;
        if !forced.is_empty() {
            calls.write(write, &forced);
        }
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `read` is null or may be called with `context` until this returns, and
/// hands out text that is readable until its next call; `calls` is readable as
/// documented; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_new(
    count: u32,
    read: Option<GufoJsonPieceFn>,
    context: *mut c_void,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonVocabulary,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        let read = valid(read)?;
        let vocabulary = Vocabulary::new(count, |token| {
            let (mut text, mut stop) = (Text { data: std::ptr::null(), len: 0 }, 0);
            // SAFETY: the caller allows this call; both places are writable.
            if unsafe { read(context, token, &mut text, &mut stop) } != 0 {
                return Err(Failure::Stopped);
            }
            // SAFETY: the text is readable until the next call.
            let text = unsafe { text.get() }.ok_or(Failure::Stopped)?;
            Ok((text.into(), stop != 0))
        })?;
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonVocabulary(vocabulary)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `vocabulary` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_text(
    vocabulary: *const GufoJsonVocabulary,
    token: u32,
) -> Text {
    // SAFETY: the caller guarantees a live handle or null.
    unsafe { vocabulary.as_ref() }
        .map_or(Text::EMPTY, |vocabulary| Text::new(vocabulary.0.text(token)))
}

/// # Safety
/// The handles are null or live; `bytes` points to `count` writable bytes,
/// `words` is null or points to a writable word per 32 of them, `restricts` is
/// null or writable; `calls` is readable as documented.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_mask(
    vocabulary: *const GufoJsonVocabulary,
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    bytes: *mut u8,
    count: usize,
    words: *mut u32,
    restricts: *mut u8,
    calls: *const GufoJsonCalls,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (vocabulary, grammar, state) =
            unsafe { (valid(vocabulary.as_ref())?, valid(grammar.as_ref())?, stacks(state)) };
        // SAFETY: the caller guarantees `count` writable bytes.
        let bytes = valid(unsafe { gufo_ffi::output(bytes, count) })?;
        if bytes.len() != vocabulary.0.len() {
            return Err(Refusal::Invalid);
        }
        bytes.fill(0);
        vocabulary.0.mask(&grammar.0, state, bytes)?;
        if words.is_null() {
            return Ok(());
        }
        // SAFETY: the caller guarantees a writable word per 32 bytes.
        let words = valid(unsafe { gufo_ffi::output(words, count.div_ceil(32)) })?;
        for (word, bytes) in words.iter_mut().zip(bytes.chunks(32)) {
            *word = bytes
                .iter()
                .enumerate()
                .fold(0, |word, (bit, &allowed)| word | u32::from(allowed) << bit);
        }
        // SAFETY: the caller guarantees a writable byte or null.
        if let Some(restricts) = unsafe { restricts.as_mut() } {
            *restricts = u8::from(bytes.contains(&0));
        }
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// The handles are null or live; `calls` is readable as documented; `allowed`
/// is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_allows(
    vocabulary: *const GufoJsonVocabulary,
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    token: u32,
    calls: *const GufoJsonCalls,
    allowed: *mut u8,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (vocabulary, grammar, state) =
            unsafe { (valid(vocabulary.as_ref())?, valid(grammar.as_ref())?, stacks(state)) };
        // SAFETY: the caller guarantees a writable byte.
        *valid(unsafe { allowed.as_mut() })? =
            u8::from(vocabulary.0.allows(&grammar.0, state, token)?);
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// The handles are null or live; `calls` is readable as documented; `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_accept(
    vocabulary: *const GufoJsonVocabulary,
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    token: u32,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonState,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (vocabulary, grammar, state) =
            unsafe { (valid(vocabulary.as_ref())?, valid(grammar.as_ref())?, stacks(state)) };
        match vocabulary.0.accept(&grammar.0, state, token)? {
            // SAFETY: the caller guarantees that `out` is writable.
            Some(next) => unsafe { hand_out_state(out, next) },
            None => Ok(()),
        }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// The handles are null or live; `bytes` and `calls` are readable as
/// documented; `tokens` points to `capacity` writable values and `count` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_vocabulary_tokenize(
    vocabulary: *const GufoJsonVocabulary,
    grammar: *const GufoJsonGrammar,
    state: *const GufoJsonState,
    bytes: Text,
    tokens: *mut u32,
    capacity: usize,
    calls: *const GufoJsonCalls,
    count: *mut usize,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (vocabulary, grammar, state) =
            unsafe { (valid(vocabulary.as_ref())?, valid(grammar.as_ref())?, stacks(state)) };
        // SAFETY: the caller guarantees readable text and writable output.
        let (bytes, tokens, count) = unsafe {
            (
                valid(bytes.get())?,
                valid(gufo_ffi::output(tokens, capacity))?,
                valid(count.as_mut())?,
            )
        };
        let found = vocabulary.0.tokenize_forced_prefix(&grammar.0, state, bytes, tokens.len())?;
        tokens[..found.len()].copy_from_slice(&found);
        *count = found.len();
        Ok(())
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// The handles are null or live; `calls` is readable as documented; `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_state_mask_key(
    grammar: *const GufoJsonGrammar,
    vocabulary: *const GufoJsonVocabulary,
    state: *const GufoJsonState,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonState,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees live handles or null.
        let (vocabulary, grammar, state) =
            unsafe { (valid(vocabulary.as_ref())?, valid(grammar.as_ref())?, stacks(state)) };
        let key = matcher::canonical(&grammar.0, state, vocabulary.0.max_token_bytes());
        let key = key.into_owned();
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out_state(out, key) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `initial` is null or a live handle; `calls` is readable as documented;
/// `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_masks_new(
    initial: *const GufoJsonState,
    calls: *const GufoJsonCalls,
    out: *mut *mut GufoJsonMasks,
) -> GufoJsonStatus {
    let call = |_: &GufoJsonCalls| {
        // SAFETY: the caller guarantees a live handle or null.
        let masks = Masks::new(unsafe { stacks(initial) }.to_vec());
        // SAFETY: the caller guarantees that `out` is writable.
        unsafe { hand_out(out, GufoJsonMasks(masks)) }
    };
    // SAFETY: the caller guarantees valid callbacks.
    unsafe { GufoJsonCalls::run(calls, call) }
}

/// # Safety
/// `masks` is null or a live handle no other thread uses; the others are null
/// or live handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_masks_find(
    masks: *mut GufoJsonMasks,
    grammar: *const GufoJsonGrammar,
    vocabulary: *const GufoJsonVocabulary,
    state: *const GufoJsonState,
) -> usize {
    // SAFETY: the caller guarantees a handle of its own.
    let masks = unsafe { masks.as_mut() };
    // SAFETY: the caller guarantees live handles or null.
    let (grammar, vocabulary, state) =
        unsafe { (grammar.as_ref(), vocabulary.as_ref(), stacks(state)) };
    guard_or(SLOTS, || {
        let token_bytes = vocabulary?.0.max_token_bytes();
        masks?.0.find(&matcher::canonical(&grammar?.0, state, token_bytes))
    })
}

/// # Safety
/// `masks` is null or a live handle no other thread uses; `key` is null or a
/// live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_json_masks_insert(
    masks: *mut GufoJsonMasks,
    key: *const GufoJsonState,
) -> usize {
    // SAFETY: the caller guarantees a handle of its own and a live key.
    let (masks, key) = unsafe { (masks.as_mut(), stacks(key)) };
    guard_or(SLOTS, || Some(masks?.0.insert(key.to_vec())))
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn record(context: *mut c_void, data: *const u8, len: usize) {
        // SAFETY: the test passes a live `Vec` and readable bytes.
        unsafe {
            *context.cast::<Vec<u8>>() = std::slice::from_raw_parts(data, len).to_vec();
        }
    }

    #[test]
    fn missing_inputs_are_refused() {
        let mut error = Vec::<u8>::new();
        let calls =
            GufoJsonCalls { context: (&raw mut error).cast(), error: Some(record), sets: None };
        let mut grammar = std::ptr::null_mut();
        let mut state = std::ptr::null_mut();
        let none = Text { data: std::ptr::null(), len: 1 };
        let schema = Text::new(b"[]");
        // SAFETY: null is refused or stands for nothing; the rest is live.
        unsafe {
            let response = |schema, calls, out| {
                gufo_json_grammar_response(schema, 0, 0, std::ptr::null_mut(), calls, out)
            };
            assert_eq!(response(none, &calls, &mut grammar), GufoJsonStatus::Invalid);
            assert_eq!(response(schema, std::ptr::null(), &mut grammar), GufoJsonStatus::Invalid);
            assert!(grammar.is_null() && error.is_empty());
            assert_eq!(response(schema, &calls, &mut grammar), GufoJsonStatus::Rejected);
            assert!(grammar.is_null());
            assert_eq!(error, b"the root must have type object, or be an anyOf of objects");
            let start = gufo_json_state_start(std::ptr::null(), &calls, &mut state);
            assert_eq!(start, GufoJsonStatus::Invalid);
            assert_eq!(
                gufo_json_grammar_object(&calls, std::ptr::null_mut()),
                GufoJsonStatus::Invalid
            );
            assert_eq!(gufo_json_grammar_object(&calls, &mut grammar), GufoJsonStatus::Complete);
            // The empty state goes nowhere.
            let next = gufo_json_state_advance(grammar, std::ptr::null(), b'{', &calls, &mut state);
            assert_eq!((next, state.is_null()), (GufoJsonStatus::Complete, true));
            assert_eq!(gufo_json_state_complete(std::ptr::null()), 0);
            assert_eq!(gufo_json_masks_insert(std::ptr::null_mut(), std::ptr::null()), SLOTS);
            gufo_json_grammar_free(grammar);
        }
    }
}
