//! The models behind the embedding, rerank and decision routes: their Rust
//! services, and the C++ runners those admit requests to.

use crate::ffi::{
    GUFO_API_PART_AUDIO, GUFO_API_PART_IMAGE, GUFO_API_PART_VIDEO, GUFO_API_RUN_CANCELLED,
    GUFO_API_RUN_DEVICE_LOST, GUFO_API_RUN_FAILED, GUFO_API_RUN_INVALID,
    GUFO_API_RUN_INVALID_AUDIO, GUFO_API_RUN_INVALID_VIDEO, GUFO_API_RUN_OK, GUFO_API_RUN_TOO_LONG,
    GUFO_API_RUN_UNSUPPORTED, GufoApiCancel, GufoApiFloats, GufoApiInputs, GufoApiModelRunner,
    GufoApiReport,
};
use crate::host::{Raised, ask, bytes, view};
use crate::memory::{copy, no_memory};
use gufo_embed::{Outcome, Parts, Report, Request, RunnerOutcome, Service};
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_http_server::{GufoHttpBytesSink, GufoHttpSliceView};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;

/// Why a request has no result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Cancelled,
    TooLong,
    Invalid,
    InvalidAudio,
    InvalidVideo,
    Unsupported,
    Failed,
    DeviceLost,
}

/// A refused request.
pub struct Refused {
    pub why: Refusal,
    /// The input that is too long.
    pub failed_index: usize,
    pub message: Vec<u8>,
}

/// The slice behind a pointer that C++ passed; empty when null.
///
/// # Safety
/// `data` must be null or valid for `len` items while the borrow lives.
#[allow(unsafe_code)]
unsafe fn items<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if data.is_null() {
        return &[];
    }
    // SAFETY: the caller guarantees the range.
    unsafe { std::slice::from_raw_parts(data, len) }
}

/// What a runner answered, in the memory of the request's inputs.
pub struct Results<'a> {
    values: &'a [GufoApiFloats],
    pub token_counts: &'a [usize],
}

#[allow(unsafe_code)]
impl<'a> Results<'a> {
    /// One embedding per input, or the scores of all documents as one entry.
    pub fn values(&self) -> impl Iterator<Item = &'a [f32]> + use<'a> {
        // SAFETY: api.h keeps the arrays with the inputs, which `'a` borrows.
        self.values.iter().map(|floats| unsafe { items(floats.data, floats.len) })
    }
}

/// The embedding or the rerank model of the server.
#[derive(Clone, Copy)]
pub struct Model<'a> {
    runner: &'a GufoApiModelRunner,
    pub service: &'a Service,
}

/// The inputs of a request; C++ holds them, so each value is copied once.
pub struct Inputs<'a> {
    runner: &'a GufoApiModelRunner,
    handle: *mut GufoApiInputs,
    pub count: usize,
    parts: Parts,
}

#[allow(unsafe_code)]
impl Drop for Inputs<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.runner.inputs_free {
            // SAFETY: `handle` came from `inputs_new` and is freed once.
            unsafe { free(self.handle) };
        }
    }
}

#[allow(unsafe_code)]
impl Inputs<'_> {
    pub fn add_input(&mut self) -> Result<(), Raised> {
        // SAFETY: `handle` is live.
        let added = self.runner.add_input.map(|add| unsafe { add(self.handle) });
        self.count += 1;
        if added == Some(0) { Ok(()) } else { Err(no_memory()) }
    }

    /// Appends a part of a `GUFO_API_PART_*` kind to the last input.
    pub fn add_part(&mut self, kind: u32, prefix: &str, value: &[u8]) -> Result<(), Raised> {
        match kind {
            GUFO_API_PART_IMAGE => self.parts.image += 1,
            GUFO_API_PART_AUDIO => self.parts.audio += 1,
            GUFO_API_PART_VIDEO => self.parts.video += 1,
            _ => self.parts.text += 1,
        }
        // SAFETY: `handle` is live and the views outlive the call.
        let added = self
            .runner
            .add_part
            .map(|add| unsafe { add(self.handle, kind, view(prefix.as_bytes()), view(value)) });
        if added == Some(0) { Ok(()) } else { Err(no_memory()) }
    }
}

/// One request to a runner, as the service sees it.
struct Run<F> {
    inputs: usize,
    parts: Parts,
    truncate_to: usize,
    cancel: GufoApiCancel,
    /// Calls the runner, which fills the report.
    call: F,
    report: Cell<Option<GufoApiReport>>,
    raised: RefCell<Option<Raised>>,
    /// The service's reason, which replaces the runner's.
    error: RefCell<Option<Result<Vec<u8>, Raised>>>,
}

#[allow(unsafe_code)]
impl<F> Request for Run<F>
where
    F: Fn(*mut GufoApiReport, GufoHttpBytesSink, *mut c_void) -> i32,
{
    fn inputs(&self) -> usize {
        self.inputs
    }

    fn parts(&self) -> Parts {
        self.parts
    }

    fn truncate_to(&self) -> usize {
        self.truncate_to
    }

    fn cancelled(&self) -> Result<bool, gufo_embed::Raised> {
        Ok(self.cancel.cancelled.is_some_and(|cancelled| cancelled(self.cancel.context) != 0))
    }

    fn run(&self) -> Result<Report<'_>, gufo_embed::Raised> {
        let mut report = GufoApiReport {
            status: GUFO_API_RUN_FAILED,
            device_lost: false,
            queue_ms: -1.0,
            failed_index: 0,
            message: GufoHttpSliceView { data: std::ptr::null(), len: 0 },
            values: std::ptr::null(),
            values_len: 0,
            token_counts: std::ptr::null(),
            token_counts_len: 0,
        };
        match ask(&mut (), |error, out| (self.call)(&raw mut report, error, out)) {
            Ok(true) => {}
            Ok(false) => {
                *self.raised.borrow_mut() = Some(Raised(b"no model runner".to_vec()));
                return Err(gufo_embed::Raised);
            }
            Err(raised) => {
                *self.raised.borrow_mut() = Some(raised);
                return Err(gufo_embed::Raised);
            }
        }
        self.report.set(Some(report));
        // SAFETY: api.h keeps the arrays with the inputs, which `call` borrows.
        let (values, token_counts) = unsafe {
            (
                items(report.values, report.values_len),
                items(report.token_counts, report.token_counts_len),
            )
        };
        // SAFETY: as above, for each vector.
        let slices = values.iter().map(|floats| unsafe { items(floats.data, floats.len) });
        let mut vectors = Vec::new();
        if vectors.try_reserve_exact(values.len()).is_err() {
            *self.raised.borrow_mut() = Some(no_memory());
            return Err(gufo_embed::Raised);
        }
        vectors.extend(slices);
        Ok(Report {
            outcome: match report.status {
                GUFO_API_RUN_OK => RunnerOutcome::Ok,
                GUFO_API_RUN_CANCELLED => RunnerOutcome::Cancelled,
                GUFO_API_RUN_TOO_LONG
                | GUFO_API_RUN_INVALID
                | GUFO_API_RUN_INVALID_AUDIO
                | GUFO_API_RUN_INVALID_VIDEO
                | GUFO_API_RUN_UNSUPPORTED => RunnerOutcome::Invalid,
                GUFO_API_RUN_DEVICE_LOST => RunnerOutcome::DeviceLost,
                _ => RunnerOutcome::Failed,
            },
            device_lost: report.device_lost,
            queue_ms: report.queue_ms,
            token_counts,
            vectors,
        })
    }

    fn set_error(&self, message: &[u8]) {
        *self.error.borrow_mut() = Some(copy(message));
    }
}

// SAFETY (every call below): `Host::new` requires a valid table, whose
// callbacks may run while the service is ready.
#[allow(unsafe_code)]
impl<'a> Model<'a> {
    /// `None` without a service.
    ///
    /// # Safety
    /// The table's pointers and callbacks must be valid for `'a`.
    pub unsafe fn new(runner: &'a GufoApiModelRunner) -> Option<Self> {
        // SAFETY: the caller guarantees the service.
        let service = unsafe { runner.service.as_ref() }?.service();
        Some(Self { runner, service })
    }

    pub fn id(self) -> &'a [u8] {
        &self.service.names().primary
    }

    pub fn backend(self) -> &'a [u8] {
        bytes(&self.runner.backend)
    }

    /// A list with room for `expected` inputs; it takes more.
    pub fn inputs(self, expected: usize) -> Result<Inputs<'a>, Raised> {
        // SAFETY: see the impl.
        match self.runner.inputs_new.map(|new| unsafe { new(expected) }) {
            Some(handle) if !handle.is_null() => {
                Ok(Inputs { runner: self.runner, handle, count: 0, parts: Parts::default() })
            }
            _ => Err(no_memory()),
        }
    }

    /// Has the service run `call`, whose report lives in `inputs`. `count` is
    /// the number of results the service requires.
    fn run<'i>(
        self,
        inputs: &'i Inputs<'_>,
        count: usize,
        truncate_to: usize,
        cancel: GufoApiCancel,
        call: impl Fn(*mut GufoApiReport, GufoHttpBytesSink, *mut c_void) -> i32,
    ) -> Result<Result<Results<'i>, Refused>, Raised> {
        let request = Run {
            inputs: count,
            parts: inputs.parts,
            truncate_to,
            cancel,
            call,
            report: Cell::new(None),
            raised: RefCell::new(None),
            error: RefCell::new(None),
        };
        let outcome = self.service.run(&request);
        let report = request.report.get();
        let why = match outcome {
            Outcome::Ok => {
                let Some(report) = report else {
                    return Ok(Ok(Results { values: &[], token_counts: &[] }));
                };
                // SAFETY: api.h keeps the arrays with `inputs`.
                return Ok(Ok(unsafe {
                    Results {
                        values: items(report.values, report.values_len),
                        token_counts: items(report.token_counts, report.token_counts_len),
                    }
                }));
            }
            Outcome::Raised => {
                return Err(request.raised.take().unwrap_or_else(|| Raised(Vec::new())));
            }
            Outcome::Cancelled => Refusal::Cancelled,
            Outcome::DeviceLost => Refusal::DeviceLost,
            Outcome::Failed => Refusal::Failed,
            Outcome::Invalid => match report.map(|report| report.status) {
                Some(GUFO_API_RUN_TOO_LONG) => Refusal::TooLong,
                Some(GUFO_API_RUN_INVALID_AUDIO) => Refusal::InvalidAudio,
                Some(GUFO_API_RUN_INVALID_VIDEO) => Refusal::InvalidVideo,
                Some(GUFO_API_RUN_UNSUPPORTED) => Refusal::Unsupported,
                _ => Refusal::Invalid,
            },
        };
        let reason = request.error.take();
        Ok(Err(Refused {
            why,
            failed_index: report.map_or(0, |report| report.failed_index),
            message: match (reason, report) {
                (Some(reason), _) => reason?,
                (None, Some(report)) => copy(bytes(&report.message))?,
                (None, None) => Vec::new(),
            },
        }))
    }

    pub fn embed<'i>(
        self,
        inputs: &'i mut Inputs<'_>,
        options: &GufoEmbeddingOptions,
        cancel: GufoApiCancel,
    ) -> Result<Result<Results<'i>, Refused>, Raised> {
        let inputs = &*inputs;
        let truncate_to = usize::try_from(options.dimensions).unwrap_or(usize::MAX);
        self.run(inputs, inputs.count, truncate_to, cancel, |report, error, out| {
            // SAFETY: see the impl; `inputs` is live.
            self.runner.embed.map_or(0, |embed| unsafe {
                embed(self.runner.context, inputs.handle, options, cancel, report, error, out)
            })
        })
    }

    /// Scores every input after the first against the first.
    pub fn rerank<'i>(
        self,
        inputs: &'i mut Inputs<'_>,
        instruction: &str,
        truncate: bool,
        cancel: GufoApiCancel,
    ) -> Result<Result<Results<'i>, Refused>, Raised> {
        let inputs = &*inputs;
        let instruction = view(instruction.as_bytes());
        self.run(inputs, inputs.count.saturating_sub(1), 0, cancel, |report, error, out| {
            // SAFETY: see the impl; `inputs` is live.
            self.runner.rerank.map_or(0, |rerank| unsafe {
                rerank(
                    self.runner.context,
                    inputs.handle,
                    instruction,
                    truncate,
                    cancel,
                    report,
                    error,
                    out,
                )
            })
        })
    }
}
