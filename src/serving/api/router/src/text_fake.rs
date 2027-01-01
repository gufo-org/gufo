//! A small text model for the route tests: C callbacks for its facts and
//! prompts, and a source whose requests end as their text says.

use gufo_chat_request::{GufoChatApi, GufoChatReasoning, GufoChatSampling};
use gufo_ffi::Text;
use gufo_ffi::testing::pause_refusal;
use gufo_generation_parse::GufoGenerationConfig;
use gufo_model_record::{GufoModelRecord, GufoModelSettings, ModelRecord};
use gufo_serve_host::ServedNames;
use gufo_text_backend::{
    Backend, Budget, Caller, Chat, Completion, Generated, GufoTextModel, GufoTextModelAdapter,
    GufoTextModelCaller, GufoTextModelCancel, GufoTextModelChat, GufoTextModelChatFacts,
    GufoTextModelCompletion, GufoTextModelFailure, GufoTextModelLane, GufoTextModelLaneEnd,
    GufoTextModelLora, GufoTextModelOut, GufoTextModelSharedState, Model, Run, Source, Start, Stop,
};
use gufo_text_scheduler::{GufoSchedulerEvent, GufoSchedulerSession, GufoSchedulerStats};
use std::ffi::c_void;
use std::sync::{Arc, LazyLock};

/// The served model, whose sampling results differ by the thinking mode.
pub static SERVED: LazyLock<Arc<ModelRecord>> = LazyLock::new(|| {
    let sampling = |top_k, temperature| GufoChatSampling {
        top_k,
        temperature,
        seed: -1,
        repeat_last_n: 64,
        ..GufoChatSampling::default()
    };
    Arc::new(ModelRecord {
        names: ServedNames::new([b"m".to_vec(), b"alias".to_vec()]),
        path: b"/models/m".to_vec(),
        version: Vec::new(),
        ftype: b"Q5_K mixed".to_vec(),
        settings: GufoModelSettings {
            context: 4096,
            images: true,
            lora_count: 300,
            max_tokens: 77,
            reasoning: GufoChatReasoning {
                enabled: 0,
                effort: -1,
                preserve_thinking: -1,
                has_budget: 0,
                budget_tokens: 0,
            },
            sampling: [sampling(1, 0.1), sampling(2, 0.7), sampling(3, 0.3)],
        },
    })
});

fn view(text: &[u8]) -> Text {
    Text::new(text)
}

#[allow(unsafe_code)]
fn failed(out: *const GufoTextModelOut, kind: u32, message: &[u8]) -> bool {
    let failure = GufoTextModelFailure {
        kind,
        message: view(message),
        status: 400,
        code: view(b"some_code"),
        error: 0,
        has_required_bytes: true,
        has_remaining_bytes: false,
        required_bytes: 7,
        remaining_bytes: 0,
        has_sizes: false,
        prompt_tokens: 0,
        max_prompt_tokens: 0,
    };
    // SAFETY: the backend's own sink, valid during the call.
    unsafe { ((*out).failed)((*out).out, &raw const failure) };
    false
}

const REJECTED: u32 = 2;
const INVALID: u32 = 4;
const GENERATION: u32 = 5;
const THREW: u32 = 6;

/// The text decides how a call ends, and comes back as the message.
fn end_as_told(text: &[u8], out: *const GufoTextModelOut) -> bool {
    match text.first() {
        Some(b'I') => failed(out, INVALID, text),
        Some(b'G') => failed(out, GENERATION, text),
        Some(b'R') => failed(out, REJECTED, text),
        _ => true,
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn served(
    _: *mut c_void,
    record: *mut *const GufoModelRecord,
    _: *const GufoTextModelOut,
) -> bool {
    // SAFETY: the backend's own variable, which takes this reference.
    unsafe { *record = Arc::into_raw(Arc::clone(&SERVED)) };
    true
}

#[allow(unsafe_code)]
pub unsafe extern "C" fn no_record(
    _: *mut c_void,
    _: *mut *const GufoModelRecord,
    out: *const GufoTextModelOut,
) -> bool {
    failed(out, THREW, b"no record")
}

#[allow(unsafe_code)]
unsafe extern "C" fn ready(_: *mut c_void) -> bool {
    true
}

#[allow(unsafe_code)]
unsafe extern "C" fn shared_state(_: *mut c_void, state: *mut GufoTextModelSharedState) -> bool {
    // SAFETY: the backend's own variable.
    unsafe { (*state).max_prompt_tokens = 9 };
    true
}

#[allow(unsafe_code)]
unsafe extern "C" fn host_shortfall(_: *mut c_void, _: *mut usize) -> bool {
    false
}

#[allow(unsafe_code)]
unsafe extern "C" fn list_lora(
    _: *mut c_void,
    adapter: unsafe extern "C" fn(*mut c_void, *const GufoTextModelAdapter),
    out: *const GufoTextModelOut,
) -> bool {
    let long = [b'p'; 2_000];
    let listing = GufoTextModelAdapter {
        id: 1,
        path: view(&long),
        scale: 0.5,
        task_name: view(b""),
        prompt_prefix: view(&long),
        steering: view(b"ablation"),
    };
    // SAFETY: the backend's own sink.
    unsafe { adapter((*out).out, &raw const listing) };
    true
}

#[allow(unsafe_code)]
unsafe extern "C" fn replace_lora(
    _: *mut c_void,
    _: *const GufoTextModelLora,
    count: usize,
    out: *const GufoTextModelOut,
) -> bool {
    count == 200 || failed(out, INVALID, &[b'I'; 2_000])
}

#[allow(unsafe_code)]
unsafe extern "C" fn check_sampling(
    _: *mut c_void,
    options: *const GufoChatSampling,
    out: *const GufoTextModelOut,
) -> bool {
    // SAFETY: the router passes the options of the request it reads.
    let allowed = unsafe { (*options).seed != 13 };
    allowed || failed(out, REJECTED, &[b'R'; 2_000])
}

#[allow(unsafe_code)]
unsafe extern "C" fn tokenize(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    _: Text,
    out: *const GufoTextModelOut,
) -> bool {
    let tokens = [4_000_000_000_u32; 2_000];
    // SAFETY: the backend's own sink.
    unsafe { ((*out).tokens)((*out).out, tokens.as_ptr(), tokens.len()) };
    true
}

/// What the replies read of a conversation; the tests set it for theirs.
pub struct Conversation {
    pub facts: fn(&[u8]) -> GufoTextModelChatFacts,
    pub parse: fn() -> *const GufoGenerationConfig,
}

thread_local! {
    pub static CONVERSATION: std::cell::Cell<Conversation> =
        const { std::cell::Cell::new(PLAIN) };
}

pub const NO_FACTS: GufoTextModelChatFacts = GufoTextModelChatFacts {
    model: Text::EMPTY,
    has_model: false,
    has_max_tokens: false,
    max_tokens: 0,
    stream: false,
    include_usage: false,
    return_progress: false,
    cache_persist: false,
    parallel_tool_calls: false,
    has_logprobs: false,
    top_logprobs: 0,
    tool_choice: 0,
    forced_tool: Text::EMPTY,
    tools: std::ptr::null(),
    tool_count: 0,
    namespaces: std::ptr::null(),
    namespace_count: 0,
    stops: std::ptr::null(),
    stop_count: 0,
};

const PLAIN: Conversation = Conversation { facts: |_| NO_FACTS, parse: std::ptr::null };

fn conversation<T>(read: impl FnOnce(&Conversation) -> T) -> T {
    let kept = CONVERSATION.replace(PLAIN);
    let result = read(&kept);
    CONVERSATION.set(kept);
    result
}

/// The conversation is its body.
#[allow(unsafe_code)]
unsafe extern "C" fn decode_chat(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    _: GufoChatApi,
    body: Text,
    _: usize,
    chat: *mut *mut GufoTextModelChat,
    facts: *mut GufoTextModelChatFacts,
    out: *const GufoTextModelOut,
) -> bool {
    // SAFETY: the backend's own values.
    let body = unsafe { body.get() }.unwrap();
    if body.first() == Some(&b'R') {
        return end_as_told(body, out);
    }
    // The model's own memory, in C++, is not what these tests refuse.
    pause_refusal(true);
    let kept = Box::into_raw(Box::new(body.to_vec()));
    pause_refusal(false);
    // SAFETY: as above.
    unsafe {
        *chat = kept.cast();
        *facts = conversation(|kept| (kept.facts)(body));
    }
    true
}

#[allow(unsafe_code)]
unsafe extern "C" fn release_chat(chat: *mut GufoTextModelChat) {
    // SAFETY: `decode_chat` made it.
    drop(unsafe { Box::from_raw(chat.cast::<Vec<u8>>()) });
}

#[allow(unsafe_code)]
fn body<'a>(chat: *const GufoTextModelChat) -> &'a [u8] {
    // SAFETY: `decode_chat` made it, and it is live during the call.
    unsafe { &*chat.cast::<Vec<u8>>() }
}

#[allow(unsafe_code)]
unsafe extern "C" fn count_chat(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    chat: *const GufoTextModelChat,
    _: *mut usize,
    out: *const GufoTextModelOut,
) -> bool {
    end_as_told(body(chat), out)
}

#[allow(unsafe_code)]
unsafe extern "C" fn render_chat(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    chat: *const GufoTextModelChat,
    out: *const GufoTextModelOut,
) -> bool {
    let body = body(chat);
    // SAFETY: the backend's own sink.
    unsafe { ((*out).text)((*out).out, view(body)) };
    end_as_told(body, out)
}

#[allow(unsafe_code)]
unsafe extern "C" fn chat_parse(_: *const GufoTextModelChat) -> *const GufoGenerationConfig {
    conversation(|kept| (kept.parse)())
}

#[allow(unsafe_code)]
unsafe extern "C" fn chat_reasoning(_: *const GufoTextModelChat, _: *mut Text, _: *mut Text) {}

#[allow(unsafe_code)]
unsafe extern "C" fn parse_failure(
    _: *const GufoTextModelChat,
    out: *const GufoTextModelOut,
) -> bool {
    failed(out, THREW, b"the parser stopped")
}

// The source below runs the requests, so none gets a lane.

#[allow(unsafe_code)]
unsafe extern "C" fn prepare_chat(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    _: *mut GufoTextModelChat,
    _: bool,
    _: GufoTextModelCancel,
    _: *mut GufoTextModelLane,
    _: *const GufoTextModelOut,
) -> bool {
    false
}

#[allow(unsafe_code)]
unsafe extern "C" fn prepare_completion(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    _: *const GufoTextModelCompletion,
    _: GufoTextModelCancel,
    _: *mut GufoTextModelLane,
    _: *const GufoTextModelOut,
) -> bool {
    false
}

#[allow(unsafe_code)]
unsafe extern "C" fn trace_start(
    _: *mut c_void,
    _: *const GufoTextModelCaller,
    _: *mut c_void,
    _: u64,
    _: usize,
    _: usize,
) {
}

#[allow(unsafe_code)]
unsafe extern "C" fn trace_end(
    _: *mut c_void,
    _: *const GufoSchedulerEvent,
    _: bool,
    _: *const usize,
    _: usize,
) {
}

#[allow(unsafe_code)]
unsafe extern "C" fn lane_end(
    _: *mut c_void,
    _: *mut c_void,
    _: *const GufoSchedulerEvent,
    _: *mut GufoTextModelLaneEnd,
    _: *const GufoTextModelOut,
) -> bool {
    false
}

#[allow(unsafe_code)]
unsafe extern "C" fn lane_failure(_: *mut c_void, _: *const GufoTextModelOut) {}

pub fn table() -> GufoTextModel {
    // Made here, so that no test refuses its memory.
    LazyLock::force(&SERVED);
    GufoTextModel {
        context: std::ptr::null_mut(),
        served,
        ready,
        shared_state,
        host_shortfall,
        list_lora,
        replace_lora,
        check_sampling,
        tokenize,
        decode_chat,
        release_chat,
        count_chat,
        render_chat,
        chat_parse,
        chat_reasoning,
        parse_failure,
        prepare_chat,
        prepare_completion,
        trace_start,
        trace_end,
        lane_end,
        lane_failure,
        tp_begin: None,
        tp_finish: None,
    }
}

pub type StartRun = fn(&[u8], Start) -> Result<Box<dyn Run>, Stop>;
pub type Complete = fn(&[u8], Start) -> Result<Generated, Stop>;

/// Runs a request by its prompt; a conversation has none.
pub struct Fake {
    pub start: StartRun,
    pub complete: Complete,
}

impl Source for Fake {
    fn start_chat(&self, _: Caller<'_>, _: &Arc<Chat>, start: Start) -> Result<Box<dyn Run>, Stop> {
        (self.start)(b"", start)
    }

    fn start_completion(
        &self,
        _: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        (self.start)(completion.prompt, start)
    }

    fn complete(
        &self,
        _: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Generated, Stop> {
        (self.complete)(completion.prompt, start)
    }

    fn sessions(&self) -> Vec<GufoSchedulerSession> {
        vec![GufoSchedulerSession::default(); 2]
    }

    fn speculative(&self) -> bool {
        false
    }

    fn stats(&self) -> GufoSchedulerStats {
        GufoSchedulerStats::default()
    }

    fn prompt_budget(&self) -> Option<Budget> {
        None
    }

    fn device_lost(&self) -> bool {
        false
    }
}

/// A backend for the rest of the test process.
pub fn backend(model: GufoTextModel, source: Fake) -> &'static Backend {
    // SAFETY: the callbacks are static and do not use their context.
    #[allow(unsafe_code)]
    let model = unsafe { Model::new(model) };
    Box::leak(Box::new(Backend::new(model, source)))
}
