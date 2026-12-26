//! The answers of a loaded model to `gufo prompt`, `gufo chat` and
//! `gufo bench`: requests as the server makes them.

use gufo_program_model::GufoCliTextEngine;
use gufo_text_backend::{
    Backend, Caller, Completion, Generated, GufoTextModelCancel, GufoTextModelChat,
    GufoTextModelChatFacts, Listener, Logprob, OwnSampling, Sampling, Start, Stop,
};
use gufo_text_scheduler::Progress;
use std::sync::Arc;

use crate::text_run::{Answer, Cache};

/// `GufoCliHost::flush_output`: writes what C++ printed.
pub(crate) type FlushOutput = unsafe extern "C" fn();

/// A loaded model and the options of its command.
pub(crate) struct Engine<'a> {
    backend: &'a Backend,
    sampling: OwnSampling,
    max_tokens: usize,
    flush_output: FlushOutput,
}

/// Prints the pieces of an answer, each after what the model printed.
struct Printer<'a> {
    on_text: &'a mut dyn FnMut(&[u8]),
    flush_output: FlushOutput,
}

#[allow(unsafe_code)]
fn flush_host(flush_output: FlushOutput) {
    // SAFETY: `Engine::new` got a function that may be called.
    unsafe { flush_output() }
}

impl Listener for Printer<'_> {
    fn start(&mut self) -> bool {
        true
    }
    fn piece(&mut self, text: &[u8], _: Option<&[Logprob]>) -> bool {
        flush_host(self.flush_output);
        (self.on_text)(text);
        true
    }
    fn progress(&mut self, _: Progress) -> bool {
        true
    }
}

/// The message of the exception that C++ callers got.
fn message(stop: Stop) -> Vec<u8> {
    match stop {
        Stop::Missing => b"the model cannot do this".to_vec(),
        Stop::Rejected { text, .. } | Stop::Invalid(text) | Stop::Threw(text) => text,
        Stop::TooLong { message, .. } => message,
        Stop::Generation(refusal) => refusal.message,
        Stop::Unknown => b"unknown error".to_vec(),
    }
}

fn answer(generated: Generated) -> Answer {
    let numbers = &generated.numbers;
    Answer {
        prompt_tokens: numbers.prompt_tokens,
        cached_prompt_tokens: numbers.cached_prompt_tokens,
        completion_tokens: numbers.completion_tokens,
        prefill_ms: numbers.prefill_ms,
        decode_ms: numbers.decode_ms,
        draft_rounds: numbers.draft_rounds,
        draft_tokens: numbers.draft_tokens,
        draft_accepted_tokens: numbers.draft_accepted_tokens,
        lookup_tokens: numbers.lookup_tokens,
        lookup_accepted_tokens: numbers.lookup_accepted_tokens,
        text: generated.text,
        reasoning_open: Vec::new(),
        reasoning_close: Vec::new(),
    }
}

const ANONYMOUS: Caller<'static> = Caller { id: "", client: "anonymous" };
const BENCH: Caller<'static> = Caller { id: "", client: "bench" };

/// The facts of a conversation without any.
#[allow(unsafe_code)]
pub(crate) fn no_facts() -> GufoTextModelChatFacts {
    // SAFETY: all zeros is a value of each member: no pointer, false or 0.
    unsafe { std::mem::zeroed() }
}

fn start(max_tokens: usize) -> Start {
    Start { max_tokens, observe: false, return_progress: false, cancel: GufoTextModelCancel::NONE }
}

#[allow(unsafe_code)]
impl<'a> Engine<'a> {
    /// # Safety
    /// The backend and the sampling options of `engine` live for `'a`;
    /// `flush_output` may be called during it.
    pub(crate) unsafe fn new(engine: &GufoCliTextEngine, flush_output: FlushOutput) -> Self {
        // SAFETY: as the caller guarantees.
        let (backend, sampling) = unsafe { (&*engine.backend, OwnSampling::new(engine.sampling)) };
        Self { backend, sampling, max_tokens: engine.max_tokens, flush_output }
    }

    /// The reason a call failed, after what the model printed.
    fn failed(&self, stop: Stop) -> Vec<u8> {
        flush_host(self.flush_output);
        message(stop)
    }

    /// Answers `conversation`.
    ///
    /// # Safety
    /// `conversation` is a chat of this model, which this call takes, and
    /// `facts` are its own.
    pub(crate) unsafe fn chat(
        &self,
        conversation: *mut GufoTextModelChat,
        facts: GufoTextModelChatFacts,
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<Answer, Vec<u8>> {
        // SAFETY: as the caller guarantees.
        let chat = unsafe { self.backend.model.chat(conversation, facts) };
        let chat = Arc::new(chat);
        let start = Start { observe: true, ..start(self.max_tokens) };
        let mut printer = Printer { on_text, flush_output: self.flush_output };
        let ended = self
            .backend
            .source()
            .start_chat(ANONYMOUS, &chat, start)
            .and_then(|run| run.run(Some(&mut printer)));
        let generated = ended.map_err(|stop| self.failed(stop))?;
        let (open, close) = chat.reasoning();
        Ok(Answer {
            reasoning_open: open.to_vec(),
            reasoning_close: close.to_vec(),
            ..answer(generated)
        })
    }

    /// Continues `prompt` without a chat template.
    pub(crate) fn complete(
        &self,
        prompt: &[u8],
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<Answer, Vec<u8>> {
        let completion = Completion {
            cache_prompt: true,
            cache_persist: true,
            cache_capture: true,
            ..self.completion(prompt)
        };
        if prompt.is_empty() {
            // It may have no tokens, which `start_completion` refuses.
            let source = self.backend.source();
            let ended = source.complete(ANONYMOUS, &completion, start(self.max_tokens));
            let generated = ended.map_err(|stop| self.failed(stop))?;
            flush_host(self.flush_output);
            if !generated.text.is_empty() {
                on_text(&generated.text);
            }
            return Ok(answer(generated));
        }
        let start = Start { observe: true, ..start(self.max_tokens) };
        let mut printer = Printer { on_text, flush_output: self.flush_output };
        self.run(ANONYMOUS, &completion, start, Some(&mut printer))
    }

    /// One run of `gufo bench`: `tokens` tokens, past an end of text, that
    /// nobody reads.
    pub(crate) fn measure(
        &self,
        prompt: &[u8],
        tokens: usize,
        cache: Cache,
    ) -> Result<Answer, Vec<u8>> {
        let completion = Completion {
            cache_prompt: cache.reuse,
            cache_capture: cache.capture,
            ignore_eos: true,
            ..self.completion(prompt)
        };
        self.run(BENCH, &completion, start(tokens), None)
    }

    pub(crate) fn count_tokens(&self, text: &[u8]) -> Result<usize, Vec<u8>> {
        let tokens = self.backend.model.tokenize(ANONYMOUS, text);
        tokens.map(|tokens| tokens.len()).map_err(|stop| self.failed(stop))
    }

    fn completion<'c>(&'c self, prompt: &'c [u8]) -> Completion<'c> {
        Completion {
            prompt,
            sampling: Sampling::Own(&self.sampling),
            stops: &[],
            lora: &[],
            cache_prompt: false,
            cache_persist: false,
            cache_capture: false,
            ignore_eos: false,
            logprobs: None,
        }
    }

    fn run(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
        listener: Option<&mut dyn Listener>,
    ) -> Result<Answer, Vec<u8>> {
        let ended = self
            .backend
            .source()
            .start_completion(caller, completion, start)
            .and_then(|run| run.run(listener));
        ended.map(answer).map_err(|stop| self.failed(stop))
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
#[path = "text_engine_tests.rs"]
pub(crate) mod tests;
