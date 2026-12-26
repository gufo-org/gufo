//! The model of `gufo prompt`, `gufo chat` and `gufo bench`, over the host's
//! callbacks (`GufoCliTextHost`) until it is loaded.

use std::ffi::c_void;

use gufo_text_backend::{Backend, GufoTextModelChat, GufoTextModelChatFacts};

use crate::abi::{GufoCliBytes, flush};
use crate::bench::{self, GufoCliBenchRequest};
use crate::prompt::{self, GufoCliTextRequest, TextCommand};
use crate::text_engine::{Engine, FlushOutput, no_facts};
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
pub struct GufoCliTextEngine {
    pub backend: *const Backend,
    pub sampling: *const c_void,
    pub max_tokens: usize,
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
    pub load: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut GufoCliTextEngine,
            *mut c_void,
            GufoCliTextResultFn,
        ) -> i32,
    >,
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
    pub conversation: Option<
        unsafe extern "C" fn(*const c_void, *mut GufoTextModelChatFacts) -> *mut GufoTextModelChat,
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
            && self.conversation.is_some()
            && self.free.is_some()
            && self.native.is_some()
    }
}

/// # Safety
/// `context` is the `Vec` the call lends; the text is readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn keep(context: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (result, text) = unsafe { (&mut *context.cast::<Vec<u8>>(), text.get()) };
    *result = text.unwrap_or_default().to_vec();
}

/// The value of `call`, and the result it gives `keep`.
fn kept<T>(call: impl FnOnce(*mut c_void) -> T) -> (T, Vec<u8>) {
    flush();
    let mut result = Vec::new();
    let value = call((&raw mut result).cast());
    (value, result)
}

fn checked((ok, message): (bool, Vec<u8>)) -> Result<(), Vec<u8>> {
    if ok { Ok(()) } else { Err(message) }
}

/// The model over a complete table; owns what a `create` returned.
pub(crate) struct HostModel<'a> {
    table: &'a GufoCliTextHost,
    registry: *mut c_void,
    model: *mut c_void,
    /// Set once the model is loaded.
    engine: Option<Engine<'a>>,
    flush_output: FlushOutput,
}

const COMPLETE: &str = "checked by run_command_line";

#[allow(unsafe_code)]
impl<'a> HostModel<'a> {
    /// # Safety
    /// The table is complete; its functions may be called with `registry`,
    /// which outlives the model, and `flush_output` may be called.
    pub(crate) unsafe fn new(
        table: &'a GufoCliTextHost,
        registry: *mut c_void,
        flush_output: FlushOutput,
    ) -> Self {
        Self { table, registry, model: std::ptr::null_mut(), engine: None, flush_output }
    }

    fn engine(&self) -> &Engine<'a> {
        self.engine.as_ref().expect("the commands load the model first")
    }

    fn created(&mut self, (model, message): (*mut c_void, Vec<u8>)) -> Result<(), Vec<u8>> {
        self.model = model;
        checked((!model.is_null(), message))
    }
}

#[allow(unsafe_code)]
impl Drop for HostModel<'_> {
    fn drop(&mut self) {
        self.engine = None;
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
        let mut engine = GufoCliTextEngine {
            backend: std::ptr::null(),
            sampling: std::ptr::null(),
            max_tokens: 0,
        };
        // SAFETY: see above.
        match kept(|context| unsafe { load(self.model, &raw mut engine, context, Some(keep)) }) {
            (0, id) => {
                // SAFETY: the engine lives until the model is freed, which
                // drops this first.
                self.engine = Some(unsafe { Engine::new(&engine, self.flush_output) });
                Ok(id)
            }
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

    fn chat(&mut self, on_text: &mut dyn FnMut(&[u8])) -> Result<Answer, Vec<u8>> {
        let conversation = self.table.conversation.expect(COMPLETE);
        flush();
        let mut facts = no_facts();
        // SAFETY: see above; the engine releases the conversation.
        unsafe {
            let chat = conversation(self.model, &raw mut facts);
            self.engine().chat(chat, facts, on_text)
        }
    }

    fn complete(
        &mut self,
        prompt: &[u8],
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<Answer, Vec<u8>> {
        flush();
        self.engine().complete(prompt, on_text)
    }

    fn measure(&mut self, prompt: &[u8], tokens: usize, cache: Cache) -> Result<Answer, Vec<u8>> {
        flush();
        self.engine().measure(prompt, tokens, cache)
    }

    fn count_tokens(&self, text: &[u8]) -> Result<usize, Vec<u8>> {
        flush();
        self.engine().count_tokens(text)
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
#[path = "text_host_tests.rs"]
pub(crate) mod tests;
