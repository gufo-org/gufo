use gufo_ffi::Text;
use gufo_program_model::GufoCliTextEngine;
use std::sync::atomic::{AtomicUsize, Ordering};

use gufo_text_backend::{Budget, Chat, Code, GufoTextModel, Model, Refusal, Run, Source};
use gufo_text_scheduler::{GufoSchedulerNumbers, GufoSchedulerSession, GufoSchedulerStats};

use super::*;

/// Answers with what it was asked; the prompt `fail` fails.
struct Echo;

struct Reply(String);

impl Run for Reply {
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        if let Some(listener) = listener {
            assert!(listener.start());
            for piece in [&b"half "[..], b"\xff"] {
                assert!(listener.piece(piece, None));
            }
        }
        if self.0.starts_with("fail") {
            return Err(Stop::Generation(Refusal::new(Code::DeviceLost, "lost")));
        }
        Ok(generated(&self.0))
    }
    fn cancel(&self) {}
}

fn generated(text: &str) -> Generated {
    let numbers = GufoSchedulerNumbers {
        prompt_tokens: 1,
        cached_prompt_tokens: 14,
        completion_tokens: 2,
        prefill_ms: 3.0,
        decode_ms: 4.0,
        draft_rounds: 5,
        draft_tokens: 6,
        draft_accepted_tokens: 7,
        lookup_tokens: 8,
        lookup_accepted_tokens: 9,
        ..GufoSchedulerNumbers::default()
    };
    Generated { text: text.as_bytes().to_vec(), numbers, ..Generated::default() }
}

fn asked(caller: Caller<'_>, completion: &Completion<'_>, start: Start) -> String {
    assert!(matches!(completion.sampling, Sampling::Own(_)));
    assert!(completion.stops.is_empty() && completion.lora.is_empty());
    assert!(completion.logprobs.is_none() && !start.return_progress);
    let flags = [
        (completion.cache_prompt, " cache"),
        (completion.cache_persist, " persist"),
        (completion.cache_capture, " capture"),
        (completion.ignore_eos, " endless"),
        (start.observe, " observed"),
    ];
    let set: String = flags.iter().filter(|(set, _)| *set).map(|(_, name)| *name).collect();
    let prompt = String::from_utf8_lossy(completion.prompt);
    format!("{prompt} by {} up to {}{set}", caller.client, start.max_tokens)
}

impl Source for Echo {
    fn start_chat(
        &self,
        caller: Caller<'_>,
        chat: &Arc<Chat>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        assert!(start.observe && !start.return_progress);
        let text = String::from_utf8_lossy(chat.reasoning().0).into_owned();
        Ok(Box::new(Reply(format!("{text} by {} up to {}", caller.client, start.max_tokens))))
    }
    fn start_completion(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        if completion.prompt == b"refuse" {
            return Err(Stop::Invalid(b"refused".to_vec()));
        }
        Ok(Box::new(Reply(asked(caller, completion, start))))
    }
    fn complete(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Generated, Stop> {
        Ok(generated(&asked(caller, completion, start)))
    }
    fn sessions(&self) -> Vec<GufoSchedulerSession> {
        Vec::new()
    }
    fn speculative(&self) -> bool {
        false
    }
    fn stats(&self) -> GufoSchedulerStats {
        unreachable!("the commands ask for no counters")
    }
    fn prompt_budget(&self) -> Option<Budget> {
        None
    }
    fn device_lost(&self) -> bool {
        false
    }
}

/// Callbacks of any argument types that the commands do not call.
macro_rules! uncalled {
    ($($name:ident($($argument:ident)*))*) => {
        $(#[allow(clippy::too_many_arguments)]
        unsafe extern "C" fn $name<$($argument,)* R>($(_: $argument),*) -> R {
            std::process::abort()
        })*
    };
}

uncalled! {
    uncalled_1(A)
    uncalled_2(A B)
    uncalled_3(A B C)
    uncalled_4(A B C D)
    uncalled_5(A B C D E)
    uncalled_6(A B C D E F)
    uncalled_7(A B C D E F G)
    uncalled_8(A B C D E F G H)
}

/// Reports neither tokens nor a failure.
unsafe extern "C" fn mute<A, B, C, D>(_: A, _: B, _: C, _: D) -> bool {
    false
}

/// A conversation of the tests: its text.
pub(crate) fn conversation(text: &[u8]) -> *mut GufoTextModelChat {
    Box::into_raw(Box::new(text.to_vec())).cast()
}

unsafe extern "C" fn release_chat(chat: *mut GufoTextModelChat) {
    // SAFETY: `conversation` made it, and it is released once.
    drop(unsafe { Box::from_raw(chat.cast::<Vec<u8>>()) });
}

unsafe extern "C" fn reasoning(chat: *const GufoTextModelChat, open: *mut Text, close: *mut Text) {
    // SAFETY: a live conversation and the out parameters of the call.
    unsafe {
        *open = Text::new(&*chat.cast::<Vec<u8>>());
        *close = Text::new(b")");
    }
}

/// A backend that answers with what it was asked.
pub(crate) fn echo() -> Backend {
    let table = GufoTextModel {
        context: std::ptr::null_mut(),
        served: uncalled_3,
        ready: uncalled_1,
        shared_state: uncalled_2,
        host_shortfall: uncalled_2,
        list_lora: uncalled_3,
        replace_lora: uncalled_4,
        check_sampling: uncalled_3,
        decode_chat: uncalled_8,
        count_chat: uncalled_5,
        render_chat: uncalled_4,
        chat_parse: uncalled_1,
        parse_failure: uncalled_2,
        prepare_chat: uncalled_7,
        prepare_completion: uncalled_6,
        trace_start: uncalled_6,
        trace_end: uncalled_5,
        lane_end: uncalled_5,
        lane_failure: uncalled_2,
        tokenize: mute,
        release_chat,
        chat_reasoning: reasoning,
        tp_begin: None,
        tp_finish: None,
    };
    // SAFETY: the functions are valid for good.
    Backend::new(unsafe { Model::new(table) }, Echo)
}

static FLUSHED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn flushed() {
    FLUSHED.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "C" fn no_flush() {}

fn engine(backend: &Backend, flush_output: FlushOutput) -> Engine<'_> {
    let engine = GufoCliTextEngine { backend, sampling: std::ptr::null(), max_tokens: 12 };
    // SAFETY: the backend outlives the engine, and nothing reads the options.
    unsafe { Engine::new(&engine, flush_output) }
}

fn text(answer: &Answer) -> &str {
    std::str::from_utf8(&answer.text).unwrap()
}

#[test]
fn a_conversation_is_answered_as_it_comes() {
    let backend = echo();
    let engine = engine(&backend, no_flush);
    let mut heard = Vec::new();
    // SAFETY: a conversation of the backend's model, given away.
    let answer = unsafe {
        engine.chat(conversation(b"hi"), no_facts(), &mut |piece| heard.push(piece.to_vec()))
    };
    let expected = Answer {
        prompt_tokens: 1,
        cached_prompt_tokens: 14,
        completion_tokens: 2,
        prefill_ms: 3.0,
        decode_ms: 4.0,
        draft_rounds: 5,
        draft_tokens: 6,
        draft_accepted_tokens: 7,
        lookup_tokens: 8,
        lookup_accepted_tokens: 9,
        text: b"hi by anonymous up to 12".to_vec(),
        reasoning_open: b"hi".to_vec(),
        reasoning_close: b")".to_vec(),
    };
    assert_eq!(answer, Ok(expected));
    assert_eq!(heard, [&b"half "[..], b"\xff"]);
    // SAFETY: as above.
    let failed = unsafe { engine.chat(conversation(b"fail"), no_facts(), &mut |_| {}) };
    assert_eq!(failed, Err(b"lost".to_vec()));
}

#[test]
fn a_raw_prompt_uses_the_cache_and_a_benchmark_only_if_asked() {
    let backend = echo();
    let engine = engine(&backend, no_flush);
    let mut pieces = 0;
    let answer = engine.complete(b"p", &mut |_| pieces += 1).unwrap();
    assert_eq!(text(&answer), "p by anonymous up to 12 cache persist capture observed");
    assert_eq!((pieces, &answer.reasoning_close[..]), (2, &b""[..]));
    // An empty prompt has its answer at once.
    let mut heard = Vec::new();
    let answer = engine.complete(b"", &mut |piece| heard.extend_from_slice(piece)).unwrap();
    assert_eq!(text(&answer), " by anonymous up to 12 cache persist capture");
    assert_eq!(heard, answer.text);
    for (reuse, capture, flags) in [
        (false, false, " endless"),
        (true, false, " cache endless"),
        (false, true, " capture endless"),
        (true, true, " cache capture endless"),
    ] {
        let run = engine.measure(b"p", 7, Cache { reuse, capture }).unwrap();
        assert_eq!(text(&run), format!("p by bench up to 7{flags}"));
    }
    let refused = engine.measure(b"refuse", 1, Cache::default());
    assert_eq!(refused, Err(b"refused".to_vec()));
}

#[test]
fn what_the_model_printed_comes_before_a_piece_and_a_failure() {
    let backend = echo();
    let engine = engine(&backend, flushed);
    let count = || FLUSHED.load(Ordering::Relaxed);
    engine.complete(b"p", &mut |_| assert!(count() > 0)).unwrap();
    assert_eq!(count(), 2);
    assert_eq!(engine.complete(b"fail", &mut |_| {}), Err(b"lost".to_vec()));
    assert_eq!(count(), 5);
    assert_eq!(engine.count_tokens(b"x"), Err(b"the text model did not answer".to_vec()));
    assert_eq!(count(), 6);
}

#[test]
fn a_failure_has_the_message_of_its_exception() {
    let rejected = Stop::Rejected { status: 400, code: "c".into(), text: b"r".to_vec() };
    for (stop, expected) in [
        (rejected, &b"r"[..]),
        (Stop::TooLong { message: b"long".to_vec(), sizes: Some((2, 1)) }, b"long"),
        (Stop::Invalid(b"i".to_vec()), b"i"),
        (Stop::Threw(b"\xff".to_vec()), b"\xff"),
        (Stop::Unknown, b"unknown error"),
    ] {
        assert_eq!(message(stop), expected);
    }
}
