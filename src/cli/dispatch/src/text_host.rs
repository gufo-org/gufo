//! The model of `gufo prompt`, `gufo chat` and `gufo bench`, over the host's
//! callbacks (`GufoCliTextHost`).

use std::ffi::c_void;

use crate::abi::{GufoCliBytes, flush};
use crate::bench::{self, GufoCliBenchRequest};
use crate::prompt::{self, GufoCliTextRequest, TextCommand};
use crate::text_run::{Answer, Cache, Failure, Loading, Model, Provider, Role, Workload};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextWorkload {
    pub prompts: *const usize,
    pub prompt_count: usize,
    pub generations: *const usize,
    pub generation_count: usize,
    pub depths: *const usize,
    pub depth_count: usize,
    pub repetitions: usize,
    pub prefill_unit: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextProvider {
    pub directory: bool,
    pub known: bool,
    pub id: GufoCliBytes,
    pub has_runner: bool,
    pub has_driver: bool,
    pub measures_concurrency: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextAnswer {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub lookup_tokens: usize,
    pub lookup_accepted_tokens: usize,
    pub text: GufoCliBytes,
    pub reasoning_open: GufoCliBytes,
    pub reasoning_close: GufoCliBytes,
}

pub type GufoCliTextResultFn =
    Option<unsafe extern "C" fn(context: *mut c_void, text: GufoCliBytes)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliTextHost {
    pub create_text: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *const GufoCliTextRequest,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> *mut c_void,
    >,
    pub create_bench: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const GufoCliBenchRequest,
            *mut GufoCliTextWorkload,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> *mut c_void,
    >,
    pub open: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut GufoCliTextProvider,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub prepare: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            bool,
            GufoCliBytes,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> i32,
    >,
    pub drive: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub has_engine: Option<unsafe extern "C" fn() -> bool>,
    pub load: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, GufoCliTextResultFn) -> i32>,
    pub message: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i32,
            GufoCliBytes,
            GufoCliBytes,
            bool,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub chat: Option<
        unsafe extern "C" fn(
            *mut c_void,
            bool,
            *mut GufoCliTextAnswer,
            *mut c_void,
            GufoCliTextResultFn,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub complete: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *mut GufoCliTextAnswer,
            *mut c_void,
            GufoCliTextResultFn,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub measure: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            usize,
            bool,
            bool,
            *mut GufoCliTextAnswer,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub count_tokens: Option<
        unsafe extern "C" fn(
            *mut c_void,
            GufoCliBytes,
            *mut usize,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> bool,
    >,
    pub free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub native: Option<unsafe extern "C" fn(GufoCliBytes, *mut c_void, GufoCliTextResultFn)>,
}

impl GufoCliTextHost {
    pub(crate) fn complete(&self) -> bool {
        self.create_text.is_some()
            && self.create_bench.is_some()
            && self.open.is_some()
            && self.prepare.is_some()
            && self.drive.is_some()
            && self.has_engine.is_some()
            && self.load.is_some()
            && self.message.is_some()
            && self.chat.is_some()
            && self.complete.is_some()
            && self.measure.is_some()
            && self.count_tokens.is_some()
            && self.free.is_some()
            && self.native.is_some()
    }
}

/// What a call reports: the pieces of an answer, then its result.
struct Listener<'a> {
    on_text: &'a mut dyn FnMut(&[u8]),
    result: Vec<u8>,
}

/// # Safety
/// `context` is the `Listener` the call lends; the text is readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn hear(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, text) = unsafe { (&mut *context.cast::<Listener<'_>>(), text.get()) };
    (listener.on_text)(text.unwrap_or_default());
}

/// # Safety
/// As `hear`.
#[allow(unsafe_code)]
unsafe extern "C" fn keep(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (listener, text) = unsafe { (&mut *context.cast::<Listener<'_>>(), text.get()) };
    listener.result = text.unwrap_or_default().to_vec();
}

fn listen<T>(on_text: &mut dyn FnMut(&[u8]), call: impl FnOnce(*mut c_void) -> T) -> (T, Vec<u8>) {
    flush();
    let mut listener = Listener { on_text, result: Vec::new() };
    let value = call((&raw mut listener).cast());
    (value, listener.result)
}

/// The value of `call`, and the result it gives `keep`.
fn kept<T>(call: impl FnOnce(*mut c_void) -> T) -> (T, Vec<u8>) {
    listen(&mut |_| {}, call)
}

fn checked((ok, message): (bool, Vec<u8>)) -> Result<(), Vec<u8>> {
    if ok { Ok(()) } else { Err(message) }
}

const NO_ANSWER: GufoCliTextAnswer = GufoCliTextAnswer {
    prompt_tokens: 0,
    cached_prompt_tokens: 0,
    completion_tokens: 0,
    prefill_ms: 0.0,
    decode_ms: 0.0,
    draft_rounds: 0,
    draft_tokens: 0,
    draft_accepted_tokens: 0,
    lookup_tokens: 0,
    lookup_accepted_tokens: 0,
    text: GufoCliBytes::EMPTY,
    reasoning_open: GufoCliBytes::EMPTY,
    reasoning_close: GufoCliBytes::EMPTY,
};

/// # Safety
/// The texts of `answer` are readable.
#[allow(unsafe_code)]
unsafe fn owned(answer: &GufoCliTextAnswer) -> Answer {
    // SAFETY: as the caller guarantees.
    let text = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default().to_vec();
    Answer {
        prompt_tokens: answer.prompt_tokens,
        cached_prompt_tokens: answer.cached_prompt_tokens,
        completion_tokens: answer.completion_tokens,
        prefill_ms: answer.prefill_ms,
        decode_ms: answer.decode_ms,
        draft_rounds: answer.draft_rounds,
        draft_tokens: answer.draft_tokens,
        draft_accepted_tokens: answer.draft_accepted_tokens,
        lookup_tokens: answer.lookup_tokens,
        lookup_accepted_tokens: answer.lookup_accepted_tokens,
        text: text(answer.text),
        reasoning_open: text(answer.reasoning_open),
        reasoning_close: text(answer.reasoning_close),
    }
}

/// The model over a complete table; owns what a `create` returned.
pub(crate) struct HostModel<'a> {
    table: &'a GufoCliTextHost,
    registry: *mut c_void,
    model: *mut c_void,
}

const COMPLETE: &str = "checked by run_command_line";

#[allow(unsafe_code)]
impl<'a> HostModel<'a> {
    /// # Safety
    /// The table is complete; its functions may be called with `registry`,
    /// which outlives the model.
    pub(crate) unsafe fn new(table: &'a GufoCliTextHost, registry: *mut c_void) -> Self {
        Self { table, registry, model: std::ptr::null_mut() }
    }

    fn created(&mut self, (model, message): (*mut c_void, Vec<u8>)) -> Result<(), Vec<u8>> {
        self.model = model;
        checked((!model.is_null(), message))
    }
}

#[allow(unsafe_code)]
impl Drop for HostModel<'_> {
    fn drop(&mut self) {
        if !self.model.is_null() {
            flush();
            let free = self.table.free.expect(COMPLETE);
            // SAFETY: a `create` returned the model, which is freed once.
            unsafe { free(self.model) }
        }
    }
}

// In every call below, the table and the model are as `new` and `created`
// require, and the arguments outlive the call.
#[allow(unsafe_code)]
impl Model for HostModel<'_> {
    fn create_text(
        &mut self,
        command: TextCommand,
        request: &prompt::Request,
    ) -> Result<(), Vec<u8>> {
        let create = self.table.create_text.expect(COMPLETE);
        let command = GufoCliBytes::new(command.name());
        let made = request.with_ffi(|request| {
            // SAFETY: see above.
            kept(|context| unsafe { create(self.registry, command, request, context, Some(keep)) })
        });
        self.created(made)
    }

    fn create_bench(&mut self, request: &bench::Request) -> Result<Workload, Vec<u8>> {
        let create = self.table.create_bench.expect(COMPLETE);
        let mut workload = GufoCliTextWorkload {
            prompts: std::ptr::null(),
            prompt_count: 0,
            generations: std::ptr::null(),
            generation_count: 0,
            depths: std::ptr::null(),
            depth_count: 0,
            repetitions: 0,
            prefill_unit: 0,
        };
        let made = request.with_ffi(|request| {
            // SAFETY: see above.
            kept(|context| unsafe {
                create(self.registry, request, &raw mut workload, context, Some(keep))
            })
        });
        self.created(made)?;
        // SAFETY: the lists stay readable until the model is freed.
        let list =
            |data, count| unsafe { gufo_ffi::input(data, count) }.unwrap_or_default().to_vec();
        Ok(Workload {
            prompts: list(workload.prompts, workload.prompt_count),
            generations: list(workload.generations, workload.generation_count),
            depths: list(workload.depths, workload.depth_count),
            repetitions: workload.repetitions,
            prefill_unit: workload.prefill_unit,
        })
    }

    fn native(&self, text: &[u8]) -> Vec<u8> {
        let native = self.table.native.expect(COMPLETE);
        // SAFETY: see above.
        kept(|context| unsafe { native(GufoCliBytes::new(text), context, Some(keep)) }).1
    }

    fn open(&mut self) -> Result<Provider, Vec<u8>> {
        let open = self.table.open.expect(COMPLETE);
        let mut provider = GufoCliTextProvider {
            directory: false,
            known: false,
            id: GufoCliBytes::EMPTY,
            has_runner: false,
            has_driver: false,
            measures_concurrency: false,
        };
        // SAFETY: see above.
        checked(kept(|context| unsafe {
            open(self.model, &raw mut provider, context, Some(keep))
        }))?;
        Ok(Provider {
            directory: provider.directory,
            known: provider.known,
            // SAFETY: readable until the model is freed.
            id: unsafe { provider.id.get() }.unwrap_or_default().to_vec(),
            has_runner: provider.has_runner,
            has_driver: provider.has_driver,
            measures_concurrency: provider.measures_concurrency,
        })
    }

    fn prepare(&mut self, backend: &[u8], driver: bool, prompt: &[u8]) -> Result<(), Failure> {
        let prepare = self.table.prepare.expect(COMPLETE);
        let (backend, prompt) = (GufoCliBytes::new(backend), GufoCliBytes::new(prompt));
        // SAFETY: see above.
        let (code, message) = kept(|context| unsafe {
            prepare(self.model, backend, driver, prompt, context, Some(keep))
        });
        if code == 0 { Ok(()) } else { Err((code, message)) }
    }

    fn drive(&mut self) -> i32 {
        let drive = self.table.drive.expect(COMPLETE);
        flush();
        // SAFETY: see above.
        unsafe { drive(self.model) }
    }

    fn has_engine(&self) -> bool {
        // SAFETY: see above.
        unsafe { self.table.has_engine.expect(COMPLETE)() }
    }

    fn load(&mut self) -> Result<Vec<u8>, Loading> {
        let load = self.table.load.expect(COMPLETE);
        // SAFETY: see above.
        match kept(|context| unsafe { load(self.model, context, Some(keep)) }) {
            (0, id) => Ok(id),
            (1, message) => Err(Loading::Refused(message)),
            (_, message) => Err(Loading::Failed(message)),
        }
    }

    fn message(
        &mut self,
        role: Role,
        content: &[u8],
        thought: &[u8],
        with_images: bool,
    ) -> Result<(), Vec<u8>> {
        let message = self.table.message.expect(COMPLETE);
        let (content, thought) = (GufoCliBytes::new(content), GufoCliBytes::new(thought));
        // SAFETY: see above.
        checked(kept(|context| unsafe {
            message(self.model, role as i32, content, thought, with_images, context, Some(keep))
        }))
    }

    fn chat(&mut self, streamed: bool, on_text: &mut dyn FnMut(&[u8])) -> Result<Answer, Vec<u8>> {
        let chat = self.table.chat.expect(COMPLETE);
        let mut answer = NO_ANSWER;
        // SAFETY: see above.
        checked(listen(on_text, |context| unsafe {
            chat(self.model, streamed, &raw mut answer, context, Some(hear), Some(keep))
        }))?;
        // SAFETY: readable until the next call.
        Ok(unsafe { owned(&answer) })
    }

    fn complete(
        &mut self,
        prompt: &[u8],
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<Answer, Vec<u8>> {
        let complete = self.table.complete.expect(COMPLETE);
        let (mut answer, prompt) = (NO_ANSWER, GufoCliBytes::new(prompt));
        // SAFETY: see above.
        checked(listen(on_text, |context| unsafe {
            complete(self.model, prompt, &raw mut answer, context, Some(hear), Some(keep))
        }))?;
        // SAFETY: readable until the next call.
        Ok(unsafe { owned(&answer) })
    }

    fn measure(&mut self, prompt: &[u8], tokens: usize, cache: Cache) -> Result<Answer, Vec<u8>> {
        let Cache { reuse, capture } = cache;
        let measure = self.table.measure.expect(COMPLETE);
        let (mut answer, prompt) = (NO_ANSWER, GufoCliBytes::new(prompt));
        // SAFETY: see above.
        checked(kept(|context| unsafe {
            measure(
                self.model,
                prompt,
                tokens,
                reuse,
                capture,
                &raw mut answer,
                context,
                Some(keep),
            )
        }))?;
        // SAFETY: readable until the next call.
        Ok(unsafe { owned(&answer) })
    }

    fn count_tokens(&self, text: &[u8]) -> Result<usize, Vec<u8>> {
        let count_tokens = self.table.count_tokens.expect(COMPLETE);
        let mut count = 0;
        // SAFETY: see above.
        checked(kept(|context| unsafe {
            let text = GufoCliBytes::new(text);
            count_tokens(self.model, text, &raw mut count, context, Some(keep))
        }))?;
        Ok(count)
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
#[path = "text_host_tests.rs"]
pub(crate) mod tests;
