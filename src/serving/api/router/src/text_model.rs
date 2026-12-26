//! The calls of `GufoApiTextRunner` as safe calls.

use crate::ffi::{
    GUFO_API_END_GENERATION, GUFO_API_END_INVALID, GUFO_API_END_MISSING, GUFO_API_END_OK,
    GUFO_API_END_REJECTED, GUFO_API_END_STREAMS, GUFO_API_END_THREW, GUFO_API_END_TOO_LONG,
    GufoApiCaller, GufoApiCancel, GufoApiCompleted, GufoApiCompletion, GufoApiLora,
    GufoApiLoraListing, GufoApiTextEnded, GufoApiTextEndedFn, GufoApiTextRunner,
};
use crate::host::{Raised, ask, bytes, view};
use crate::memory::{copy, no_memory};
use gufo_chat_request::GufoChatSampling;
use gufo_chat_request::completion::Completion;
use gufo_ffi::guard;
use gufo_model_record::ModelRecord;
use std::ffi::c_void;
use std::sync::Arc;

/// Why the scheduler refused or stopped a request.
#[derive(Debug)]
pub struct Refusal {
    pub status: u16,
    pub code: String,
    pub message: Vec<u8>,
    pub retryable: bool,
    pub required_bytes: Option<u64>,
    pub remaining_bytes: Option<u64>,
}

/// How a call ended without a result.
#[derive(Debug)]
pub enum Stop {
    Missing,
    Streams,
    /// The reply's body, or the message about a sampling option.
    Rejected {
        status: u16,
        code: String,
        text: Vec<u8>,
    },
    TooLong(Vec<u8>),
    Invalid(Vec<u8>),
    Generation(Refusal),
    Threw(Raised),
    /// An exception without a message.
    Unknown,
}

impl From<Raised> for Stop {
    fn from(raised: Raised) -> Self {
        Self::Threw(raised)
    }
}

impl Stop {
    /// `None` when the call ended well.
    fn of(ended: &GufoApiTextEnded) -> Option<Self> {
        let text = || copy(bytes(&ended.text));
        let status = u16::try_from(ended.status).unwrap_or(500);
        // One of the server's own short names.
        let code = || String::from_utf8_lossy(bytes(&ended.code)).into_owned();
        let stop = match ended.end {
            GUFO_API_END_OK => return None,
            GUFO_API_END_MISSING => Ok(Self::Missing),
            GUFO_API_END_STREAMS => Ok(Self::Streams),
            GUFO_API_END_REJECTED => {
                text().map(|text| Self::Rejected { status, code: code(), text })
            }
            GUFO_API_END_TOO_LONG => text().map(Self::TooLong),
            GUFO_API_END_INVALID => text().map(Self::Invalid),
            GUFO_API_END_GENERATION => text().map(|message| {
                Self::Generation(Refusal {
                    status,
                    code: code(),
                    message,
                    retryable: ended.retryable,
                    required_bytes: ended.has_required_bytes.then_some(ended.required_bytes),
                    remaining_bytes: ended.has_remaining_bytes.then_some(ended.remaining_bytes),
                })
            }),
            GUFO_API_END_THREW => text().map(|text| Self::Threw(Raised(text))),
            _ => Ok(Self::Unknown),
        };
        Some(stop.unwrap_or_else(Self::Threw))
    }
}

/// What the callbacks of one call reach through `out`. `value` reads a result
/// or an adapter of type `V` while its views are valid.
struct Out<'f, T, V> {
    value: &'f mut dyn FnMut(&V),
    read: &'f mut dyn FnMut(&GufoApiTextEnded) -> Result<T, Raised>,
    result: Option<Result<T, Stop>>,
}

#[allow(unsafe_code)]
extern "C" fn on_value<T, V>(out: *mut c_void, value: *const V) {
    guard((), || {
        // SAFETY: `TextModel::run` pairs this function with an `Out<T, V>`;
        // the value is valid during the callback.
        let (out, value) = unsafe { (out.cast::<Out<'_, T, V>>().as_mut(), value.as_ref()) };
        if let (Some(out), Some(value)) = (out, value) {
            (out.value)(value);
        }
    });
}

#[allow(unsafe_code)]
extern "C" fn on_end<T, V>(out: *mut c_void, ended: *const GufoApiTextEnded) {
    guard((), || {
        // SAFETY: as for `on_value`.
        let (out, ended) = unsafe { (out.cast::<Out<'_, T, V>>().as_mut(), ended.as_ref()) };
        if let (Some(out), Some(ended)) = (out, ended) {
            out.result = Some(match Stop::of(ended) {
                None => (out.read)(ended).map_err(Stop::Threw),
                Some(stop) => Err(stop),
            });
        }
    });
}

/// A runner that did not say how its call ended.
pub fn silent() -> Stop {
    Stop::Threw(Raised(b"the text model did not answer".to_vec()))
}

#[derive(Clone, Copy)]
pub struct TextModel<'a> {
    runner: &'a GufoApiTextRunner,
}

/// Whose request it is.
#[derive(Clone, Copy)]
pub struct Caller<'a> {
    pub id: &'a str,
    pub client: &'a str,
}

impl Caller<'_> {
    pub fn views(self) -> GufoApiCaller {
        GufoApiCaller { request_id: view(self.id.as_bytes()), client: view(self.client.as_bytes()) }
    }
}

fn no_value<V>(_: &V) {}

#[allow(unsafe_code)]
impl<'a> TextModel<'a> {
    /// `None` without a text model.
    ///
    /// # Safety
    /// The callbacks and their context must stay valid for `'a`, for
    /// concurrent calls from any thread.
    pub unsafe fn new(runner: &'a GufoApiTextRunner) -> Option<Self> {
        (!runner.context.is_null()).then_some(Self { runner })
    }

    pub fn runner(self) -> &'a GufoApiTextRunner {
        self.runner
    }

    /// Runs a call that ends without a value.
    pub fn ended(call: impl FnOnce(GufoApiTextEndedFn, *mut c_void)) -> Result<(), Stop> {
        Self::run(&mut no_value::<()>, &mut |_| Ok(()), call)
    }

    /// The record of the model as it is now.
    pub fn served(self) -> Result<Arc<ModelRecord>, Raised> {
        let mut record = std::ptr::null();
        if let Some(call) = self.runner.served {
            // The sink only reports errors here, so there is nothing to visit.
            ask(&mut (), |error, out| {
                // SAFETY: `new` requires the context valid; the sink matches
                // `out`.
                unsafe { call(self.runner.context, &raw mut record, error, out) }
            })?;
        }
        // SAFETY: the callback gives this reference away.
        unsafe { gufo_model_record::take(record) }
            .ok_or_else(|| Raised(b"the text model has no record".to_vec()))
    }

    /// Runs a callback of the table. `read` makes the result while the views
    /// of its end are valid.
    fn run<T, V>(
        value: &mut dyn FnMut(&V),
        read: &mut dyn FnMut(&GufoApiTextEnded) -> Result<T, Raised>,
        call: impl FnOnce(GufoApiTextEndedFn, *mut c_void),
    ) -> Result<T, Stop> {
        let mut out = Out { value, read, result: None };
        call(on_end::<T, V>, (&raw mut out).cast());
        out.result.unwrap_or_else(|| Err(silent()))
    }

    pub fn check_sampling(self, options: &GufoChatSampling) -> Result<(), Stop> {
        let call = self.runner.check_sampling.ok_or_else(silent)?;
        Self::run(&mut no_value::<()>, &mut |_| Ok(()), |ended, out| {
            // SAFETY: as for `served`; the options outlive the call.
            unsafe { call(self.runner.context, options, ended, out) };
        })
    }

    /// Lends `request` to `call` as the C interface names it. Without a limit
    /// of its own it gets the server's.
    pub fn lend<T>(
        request: &Completion,
        served: &ModelRecord,
        call: impl FnOnce(&GufoApiCompletion) -> Result<T, Stop>,
    ) -> Result<T, Stop> {
        // At most four, so not sized by the request.
        let stops: Vec<_> = request.stops.iter().map(|stop| view(stop.as_bytes())).collect();
        let lora = adapters(&request.lora)?;
        let streaming = &request.streaming;
        call(&GufoApiCompletion {
            prompt: view(request.prompt.as_bytes()),
            max_tokens: match request.max_tokens {
                None | Some(0) => served.settings.max_tokens,
                Some(limit) => limit as usize,
            },
            sampling: &raw const request.sampling,
            stops: stops.as_ptr(),
            stops_len: stops.len(),
            lora: lora.as_ptr(),
            lora_len: lora.len(),
            cache_prompt: request.cache_prompt,
            cache_persist: request.cache_persist,
            cache_capture: request.cache_capture,
            stream: streaming.stream,
            return_progress: streaming.return_progress,
            ignore_eos: streaming.ignore_eos,
            has_logprobs: streaming.logprobs.is_some(),
            top_logprobs: streaming.logprobs.unwrap_or(0),
        })
    }

    /// `read` makes the answer while the result's views are valid.
    pub fn complete<T>(
        self,
        caller: Caller<'_>,
        request: &Completion,
        served: &ModelRecord,
        cancel: GufoApiCancel,
        read: impl FnOnce(&GufoApiCompleted) -> Result<T, Raised>,
    ) -> Result<T, Stop> {
        let call = self.runner.complete.ok_or_else(silent)?;
        Self::lend(request, served, |completion| {
            let caller = caller.views();
            let (mut read, mut answer) = (Some(read), None);
            let stopped = Self::run(
                &mut |completed: &GufoApiCompleted| {
                    answer = read.take().map(|read| read(completed));
                },
                &mut |_| Ok(()),
                |ended, out| {
                    let completed = on_value::<(), GufoApiCompleted>;
                    // SAFETY: as for `served`; the request and what it names
                    // outlive the call.
                    unsafe {
                        call(
                            self.runner.context,
                            &raw const caller,
                            std::ptr::from_ref(completion),
                            cancel,
                            completed,
                            ended,
                            out,
                        );
                    }
                },
            );
            match (answer, stopped) {
                (Some(answer), _) => answer.map_err(Stop::Threw),
                (None, Err(stop)) => Err(stop),
                (None, Ok(())) => Err(silent()),
            }
        })
    }

    /// `read` gets the text's tokens.
    pub fn tokenize<T>(
        self,
        caller: Caller<'_>,
        text: &str,
        mut read: impl FnMut(&[u32]) -> Result<T, Raised>,
    ) -> Result<T, Stop> {
        let call = self.runner.tokenize.ok_or_else(silent)?;
        Self::run(
            &mut no_value::<()>,
            &mut |ended| {
                let count = usize::try_from(ended.count).unwrap_or(0);
                // SAFETY: the callback's contract: `count` tokens.
                read(unsafe { gufo_ffi::input(ended.tokens, count) }.unwrap_or_default())
            },
            |ended, out| {
                let (caller, text) = (caller.views(), view(text.as_bytes()));
                // SAFETY: as for `served`; the views outlive the call.
                unsafe { call(self.runner.context, &raw const caller, text, ended, out) };
            },
        )
    }

    /// Reads a chat body and uses its prompt as `chat_use`, one of
    /// `GUFO_API_CHAT_*`; `read` gets the rendered prompt and its token count.
    pub fn chat<T>(
        self,
        caller: Caller<'_>,
        chat_use: u32,
        body: &[u8],
        mut read: impl FnMut(&[u8], u64) -> Result<T, Raised>,
    ) -> Result<T, Stop> {
        let call = self.runner.chat.ok_or_else(silent)?;
        Self::run(
            &mut no_value::<()>,
            &mut |ended| read(bytes(&ended.text), ended.count),
            |ended, out| {
                let (context, caller) = (self.runner.context, caller.views());
                // SAFETY: as for `tokenize`.
                unsafe { call(context, &raw const caller, chat_use, view(body), ended, out) };
            },
        )
    }

    pub fn list_lora(self, adapter: &mut dyn FnMut(&GufoApiLoraListing)) -> Result<(), Stop> {
        let call = self.runner.list_lora.ok_or_else(silent)?;
        Self::run(adapter, &mut |_| Ok(()), |ended, out| {
            // SAFETY: as for `served`.
            unsafe { call(self.runner.context, on_value::<(), GufoApiLoraListing>, ended, out) };
        })
    }

    pub fn replace_lora(self, entries: &[(u32, f32)]) -> Result<(), Stop> {
        let call = self.runner.replace_lora.ok_or_else(silent)?;
        let lora = adapters(entries)?;
        Self::run(&mut no_value::<()>, &mut |_| Ok(()), |ended, out| {
            // SAFETY: as for `served`; the list outlives the call.
            unsafe { call(self.runner.context, lora.as_ptr(), lora.len(), ended, out) };
        })
    }
}

fn adapters(entries: &[(u32, f32)]) -> Result<Vec<GufoApiLora>, Raised> {
    let mut lora = Vec::new();
    lora.try_reserve_exact(entries.len()).map_err(|_| no_memory())?;
    lora.extend(entries.iter().map(|&(id, scale)| GufoApiLora { id, scale }));
    Ok(lora)
}
