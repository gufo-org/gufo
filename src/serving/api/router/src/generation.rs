//! One started request of the text model as safe calls.

use crate::ffi::{
    GufoApiCancel, GufoApiGenerated, GufoApiGenerationEvents, GufoApiLogprob, GufoApiStarted,
    GufoApiTextRunner, GufoApiTokenLogprobs, GufoApiToolNamespace,
};
use crate::host::{Raised, bytes, view};
use crate::json::Json;
use crate::text_model::{Caller, Refusal, Stop, TextModel, silent};
use gufo_chat_request::completion::Completion;
use gufo_chat_response::{Metrics, read_metrics};
use gufo_ffi::guard;
use gufo_generation_parse::config::Unsatisfied;
use gufo_generation_parse::{Error, GufoGeneration, Sink, parse_whole};
use gufo_http_server::GufoHttpSliceView;
use gufo_model_record::ModelRecord;
use std::ffi::c_void;

/// How far the prompt is.
#[derive(Clone, Copy)]
pub struct Progress {
    pub total: usize,
    pub cached: usize,
    pub processed: usize,
    pub time_ms: i64,
}

impl Progress {
    pub fn write(&self, json: &mut Json) {
        json.key("total").count(self.total);
        json.key("cache").count(self.cached);
        json.key("processed").count(self.processed);
        json.key("time_ms").number(self.time_ms as f64);
    }
}

/// Hears the model write. Each answers whether to go on.
pub trait Listener {
    /// At most once, before the others: the request runs, or waits for long.
    fn start(&mut self) -> bool;
    /// `logprobs`: the chosen token first, then the alternatives.
    fn piece(&mut self, text: &[u8], logprobs: Option<&[GufoApiLogprob]>) -> bool;
    fn progress(&mut self, progress: Progress) -> bool;
}

struct Hears<'l>(&'l mut dyn Listener);

/// Calls the listener that `Generation::run` lent as `call`.
#[allow(unsafe_code)]
fn heard(call: *mut c_void, tell: impl FnOnce(&mut dyn Listener) -> bool) -> bool {
    guard(false, || {
        // SAFETY: `run` pairs the callbacks with a `Hears` that outlives it
        // and that nothing else uses meanwhile.
        unsafe { call.cast::<Hears<'_>>().as_mut() }.is_some_and(|hears| tell(hears.0))
    })
}

extern "C" fn on_start(call: *mut c_void) -> bool {
    heard(call, |listener| listener.start())
}

#[allow(unsafe_code)]
extern "C" fn on_piece(
    call: *mut c_void,
    text: GufoHttpSliceView,
    logprobs: *const GufoApiTokenLogprobs,
) -> bool {
    heard(call, |listener| {
        // SAFETY: valid during the callback, or null.
        let logprobs = unsafe { logprobs.as_ref() }.map(entries);
        listener.piece(bytes(&text), logprobs)
    })
}

extern "C" fn on_progress(
    call: *mut c_void,
    total: usize,
    cached: usize,
    processed: usize,
    time_ms: i64,
) -> bool {
    heard(call, |listener| listener.progress(Progress { total, cached, processed, time_ms }))
}

/// A token's probabilities.
#[allow(unsafe_code)]
pub fn entries(token: &GufoApiTokenLogprobs) -> &[GufoApiLogprob] {
    // SAFETY: the interface's contract: `len` entries, as valid as `token`.
    unsafe { gufo_ffi::input(token.entries, token.len) }.unwrap_or_default()
}

/// What the model wrote.
pub struct Generated<'g>(&'g GufoApiGenerated);

#[allow(unsafe_code)]
impl<'g> Generated<'g> {
    pub fn text(&self) -> &'g [u8] {
        bytes(&self.0.text)
    }

    pub fn stop_sequence(&self) -> &'g [u8] {
        bytes(&self.0.stop_sequence)
    }

    pub fn log_details(&self) -> &'g [u8] {
        bytes(&self.0.log_details)
    }

    pub fn logprobs(&self) -> &'g [GufoApiTokenLogprobs] {
        // SAFETY: the interface's contract.
        unsafe { gufo_ffi::input(self.0.logprobs, self.0.logprobs_len) }.unwrap_or_default()
    }

    /// A completion's token counts as JSON.
    pub fn usage(&self) -> &'g [u8] {
        bytes(&self.0.usage)
    }

    pub fn metrics(&self) -> Option<Metrics> {
        // SAFETY: the interface's contract.
        unsafe { read_metrics(self.0.metrics) }
    }

    pub fn finish_reason(&self) -> gufo_chat_response::GufoChatFinishReason {
        self.0.finish_reason
    }

    pub fn cancelled(&self) -> bool {
        self.0.cancelled
    }
}

/// A request that the model has admitted.
pub struct Generation<'a> {
    runner: &'a GufoApiTextRunner,
    pub started: GufoApiStarted,
    generated: std::cell::OnceCell<GufoApiGenerated>,
}

impl Drop for Generation<'_> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if let Some(release) = self.runner.release {
            // SAFETY: the generation is this value's own, released once.
            unsafe { release(self.started.generation) };
        }
    }
}

#[allow(unsafe_code)]
impl<'a> Generation<'a> {
    /// Reads a chat body of `api`, one of `GUFO_API_BODY_*`, and starts it.
    pub fn start_chat(
        model: TextModel<'a>,
        caller: Caller<'_>,
        api: u32,
        body: &[u8],
        cancel: GufoApiCancel,
    ) -> Result<Self, Stop> {
        let runner = model.runner();
        let start = runner.start_chat.ok_or_else(silent)?;
        let mut started = GufoApiStarted::NONE;
        TextModel::ended(|ended, out| {
            let caller = caller.views();
            // SAFETY: `TextModel::new` requires the context valid; the views
            // and `started` outlive the call.
            unsafe {
                start(
                    runner.context,
                    &raw const caller,
                    api,
                    view(body),
                    cancel,
                    &raw mut started,
                    ended,
                    out,
                );
            }
        })?;
        Self::of(runner, started)
    }

    pub fn start_completion(
        model: TextModel<'a>,
        caller: Caller<'_>,
        request: &Completion,
        served: &ModelRecord,
        cancel: GufoApiCancel,
    ) -> Result<Self, Stop> {
        let runner = model.runner();
        let start = runner.start_completion.ok_or_else(silent)?;
        let mut started = GufoApiStarted::NONE;
        TextModel::lend(request, served, |request| {
            TextModel::ended(|ended, out| {
                let caller = caller.views();
                // SAFETY: as in `start_chat`.
                unsafe {
                    start(
                        runner.context,
                        &raw const caller,
                        std::ptr::from_ref(request),
                        cancel,
                        &raw mut started,
                        ended,
                        out,
                    );
                }
            })
        })?;
        Self::of(runner, started)
    }

    fn of(runner: &'a GufoApiTextRunner, started: GufoApiStarted) -> Result<Self, Stop> {
        if started.generation.is_null() {
            return Err(silent());
        }
        Ok(Self { runner, started, generated: std::cell::OnceCell::new() })
    }

    pub fn model(&self) -> &[u8] {
        bytes(&self.started.model)
    }

    pub fn forced_tool(&self) -> &[u8] {
        bytes(&self.started.forced_tool)
    }

    /// The declared tools as JSON.
    pub fn tools(&self) -> &[GufoHttpSliceView] {
        // SAFETY: valid until the release.
        unsafe { gufo_ffi::input(self.started.tools, self.started.tools_len) }.unwrap_or_default()
    }

    pub fn namespaces(&self) -> &[GufoApiToolNamespace] {
        let started = &self.started;
        // SAFETY: valid until the release.
        unsafe { gufo_ffi::input(started.namespaces, started.namespaces_len) }.unwrap_or_default()
    }

    /// How many alternatives the client asked for, `None` for no
    /// probabilities.
    pub fn logprobs(&self) -> Option<u32> {
        self.started.has_logprobs.then_some(self.started.top_logprobs)
    }

    /// Runs the request to its end, once.
    pub fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated<'_>, Stop> {
        let run = self.runner.run.ok_or_else(silent)?;
        let mut generated = GufoApiGenerated::NONE;
        let mut hears = listener.map(Hears);
        let events = hears.as_mut().map(|hears| GufoApiGenerationEvents {
            call: std::ptr::from_mut(hears).cast(),
            start: Some(on_start),
            piece: Some(on_piece),
            progress: self.started.return_progress.then_some(on_progress),
        });
        TextModel::ended(|ended, out| {
            let events = events.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
            // SAFETY: the generation is alive; the events and `generated`
            // outlive the call.
            unsafe { run(self.started.generation, events, &raw mut generated, ended, out) };
        })?;
        Ok(Generated(self.generated.get_or_init(|| generated)))
    }

    /// Counts the result in the server's metrics.
    pub fn record(&self) {
        if let Some(record) = self.runner.record {
            // SAFETY: the generation is alive.
            unsafe { record(self.started.generation) };
        }
    }

    /// Ends the request early, also while it runs.
    pub fn cancel(&self) {
        if let Some(cancel) = self.runner.cancel {
            // SAFETY: the generation is alive.
            unsafe { cancel(self.started.generation) };
        }
    }

    /// The parser of the text, which must not outlive this value.
    pub fn parser(&self) -> Result<Parser<'_>, Stop> {
        // SAFETY: valid until the release, which `Parser` cannot outlive.
        let parser =
            unsafe { self.started.parse.as_ref() }.ok_or_else(silent).and_then(|config| {
                // SAFETY: as above.
                unsafe { GufoGeneration::from_config(config) }.map_err(|e| self.parse_stop(e))
            })?;
        Ok(Parser { parser, generation: self })
    }

    /// Reports the final parse of a whole text.
    pub fn parse(&self, text: &[u8], enforce: bool, sink: &mut dyn Sink) -> Result<(), Stop> {
        // SAFETY: valid until the release.
        let config = unsafe { self.started.parse.as_ref() }.ok_or_else(silent)?;
        // SAFETY: as above.
        unsafe { parse_whole(config, text, enforce, sink) }.map_err(|error| self.parse_stop(error))
    }

    fn parse_stop(&self, error: Error) -> Stop {
        let threw = |message: &[u8]| Stop::Threw(Raised(message.to_vec()));
        match error {
            Error::ToolChoiceUnsatisfied(reason) => Stop::Generation(Refusal {
                status: 502,
                code: "tool_choice_unsatisfied".to_owned(),
                message: match reason {
                    Unsatisfied::NotCompleted => {
                        b"model did not complete a declared tool call".to_vec()
                    }
                    Unsatisfied::NotProduced => {
                        b"model did not produce a declared tool call".to_vec()
                    }
                },
                retryable: false,
                required_bytes: None,
                remaining_bytes: None,
            }),
            Error::UnsafeStream => threw(b"streamed tool call did not complete safely"),
            Error::NoMemory => Stop::Threw(crate::memory::no_memory()),
            Error::Internal => threw(b"generation parser failed"),
            Error::Stopped => {
                let Some(failure) = self.runner.parse_failure else { return silent() };
                TextModel::ended(|ended, out| {
                    // SAFETY: the generation is alive.
                    unsafe { failure(self.started.generation, ended, out) };
                })
                .err()
                .unwrap_or_else(silent)
            }
        }
    }
}

/// Splits the text into reasoning, content and tool calls as it comes.
pub struct Parser<'g> {
    parser: GufoGeneration,
    generation: &'g Generation<'g>,
}

/// A sink that knows whether it stopped the parser itself.
pub trait Output: Sink {
    fn stopped(&self) -> bool;
}

impl Parser<'_> {
    /// False when `output` stopped the parser.
    fn ended(&self, result: Result<(), Error>, output: &dyn Output) -> Result<bool, Stop> {
        match result {
            Ok(()) => Ok(true),
            Err(Error::Stopped) if output.stopped() => Ok(false),
            Err(error) => Err(self.generation.parse_stop(error)),
        }
    }

    pub fn feed(&mut self, text: &[u8], output: &mut impl Output) -> Result<bool, Stop> {
        let result = self.parser.feed(text, output);
        self.ended(result, output)
    }

    pub fn finish(&mut self, interrupted: bool, output: &mut impl Output) -> Result<bool, Stop> {
        let result = self.parser.finish(!interrupted, interrupted, output);
        self.ended(result, output)
    }
}
