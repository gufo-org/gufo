//! Safe calls into the C++ model side.
//!
//! Every wrapper here relies on one contract, which `gufo_scheduler_new`
//! states: the table's functions are callable with its context while the
//! scheduler lives, and those that take only a lane while the lane lives.

use crate::abi::{self, *};
use crate::log::Level;
use std::any::Any;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

/// Why a work unit did not end well.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// The host threw; the lane keeps the exception.
    Host,
    /// The scheduler ends the request.
    Reason(GufoSchedulerReason),
}

/// The C++ side of one request, released with it.
pub struct Lane {
    raw: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: the host serializes nothing itself; as with the C++ object this
// replaces, the worker alone uses a lane until the request's terminal state is
// published under the output lock, and the consumer alone afterwards. The
// cancellation check may run on any thread by contract.
#[allow(unsafe_code)]
unsafe impl Send for Lane {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Lane {}

impl Lane {
    /// Takes over `raw`, which `host` releases.
    pub fn new(host: &GufoSchedulerHost, raw: *mut c_void) -> Self {
        Self { raw, release: host.release }
    }
}

impl Drop for Lane {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the lane is live and nothing uses it afterwards.
        unsafe { (self.release)(self.raw) }
    }
}

/// Logprobs a lane keeps until it is released.
#[derive(Clone, Copy)]
pub struct Logprobs(pub *const c_void);

// SAFETY: they do not change once kept, and are read only through the host.
#[allow(unsafe_code)]
unsafe impl Send for Logprobs {}

impl Logprobs {
    pub const NONE: Self = Self(std::ptr::null());

    pub fn is_none(self) -> bool {
        self.0.is_null()
    }
}

/// The options, whose pointers only `gufo_scheduler_new` reads.
pub struct Settings(GufoSchedulerOptions);

// SAFETY: plain values once the pointers are out of use.
#[allow(unsafe_code)]
unsafe impl Send for Settings {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Settings {}

impl Settings {
    pub fn new(options: GufoSchedulerOptions) -> Self {
        Self(options)
    }
}

impl std::ops::Deref for Settings {
    type Target = GufoSchedulerOptions;

    fn deref(&self) -> &GufoSchedulerOptions {
        &self.0
    }
}

/// The function table, copied from the caller.
pub struct Host(GufoSchedulerHost);

// SAFETY: the table is constant, and its functions may be called from the
// worker thread and the submitting threads by contract.
#[allow(unsafe_code)]
unsafe impl Send for Host {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Host {}

fn status(value: i32) -> Result<bool, Failure> {
    if value == abi::FAILED { Err(Failure::Host) } else { Ok(value == abi::YES) }
}

/// A decode round lent to a host call.
struct LentRound<'a> {
    run: &'a mut dyn FnMut() -> bool,
    panic: Option<Box<dyn Any + Send>>,
}

/// Runs the round for C, which no panic may cross. After a panic no further
/// round runs: the worker's state is not to be trusted.
#[allow(unsafe_code)]
unsafe extern "C" fn run_round(context: *mut c_void) -> bool {
    // SAFETY: `with_round` passes this context, exclusively borrowed for the
    // host call that runs this callback on its own thread.
    let round = unsafe { &mut *context.cast::<LentRound>() };
    if round.panic.is_some() {
        return false;
    }
    match catch_unwind(AssertUnwindSafe(|| (round.run)())) {
        Ok(ran) => ran,
        Err(panic) => {
            round.panic = Some(panic);
            false
        }
    }
}

/// Lends `run` to a host call. A panic in it goes on once the call is back.
fn with_round<T>(
    run: Option<&mut dyn FnMut() -> bool>,
    call: impl FnOnce(GufoSchedulerRound) -> T,
) -> T {
    let Some(run) = run else {
        return call(GufoSchedulerRound { run: None, context: std::ptr::null_mut() });
    };
    let mut round = LentRound { run, panic: None };
    let lent = &raw mut round;
    let result = call(GufoSchedulerRound { run: Some(run_round), context: lent.cast() });
    if let Some(panic) = round.panic {
        resume_unwind(panic);
    }
    result
}

/// What `Host::admit` needs beyond the lane.
pub struct Admit<'a> {
    pub watch: *mut crate::request::Watch,
    pub waited_checkpoint: u64,
    pub beside_after_us: i64,
    pub round: Option<&'a mut dyn FnMut() -> bool>,
}

#[allow(unsafe_code)]
impl Host {
    pub fn new(table: GufoSchedulerHost) -> Self {
        Self(table)
    }

    pub fn lane(&self, raw: *mut c_void) -> Lane {
        Lane::new(&self.0, raw)
    }

    pub fn cancelled(&self, lane: &Lane, watching: bool) -> Result<bool, Failure> {
        // SAFETY: the module's contract, here and in every call below.
        status(unsafe { (self.0.cancelled)(lane.raw, watching) })
    }

    pub fn fail(&self, lane: &Lane, reason: GufoSchedulerReason) {
        // SAFETY: as above.
        unsafe { (self.0.fail)(lane.raw, reason) }
    }

    /// What the kept exception says when the device no longer works.
    pub fn device_error(&self, lane: &Lane) -> Option<String> {
        let mut reason = GufoSchedulerBytes::EMPTY;
        // SAFETY: as above; the reason lives until the next call.
        unsafe {
            if (self.0.device_usable)(self.0.context, lane.raw, &raw mut reason) {
                return None;
            }
            Some(reason.str_lossy().unwrap_or_default().into_owned())
        }
    }

    /// The new prompt length and the longest one the state holds, when the
    /// prompt changed.
    pub fn align_prompt(&self, lane: &Lane) -> Result<Option<(usize, usize)>, Failure> {
        let (mut tokens, mut longest) = (0, 0);
        // SAFETY: as above, with writable outputs.
        let changed = status(unsafe {
            (self.0.align_prompt)(self.0.context, lane.raw, &raw mut tokens, &raw mut longest)
        })?;
        Ok(changed.then_some((tokens, longest)))
    }

    pub fn shared_tokens(&self, lane: &Lane, resident: &Lane) -> Result<usize, Failure> {
        let mut tokens = 0;
        // SAFETY: as above, with a writable output.
        status(unsafe { (self.0.shared_tokens)(lane.raw, resident.raw, &raw mut tokens) })?;
        Ok(tokens)
    }

    pub fn cached_tokens(&self, lane: &Lane) -> Result<usize, Failure> {
        let mut tokens = 0;
        // SAFETY: as above.
        status(unsafe { (self.0.cached_tokens)(self.0.context, lane.raw, &raw mut tokens) })?;
        Ok(tokens)
    }

    pub fn share_checkpoint(&self, lane: &Lane, tokens: usize) -> Result<usize, Failure> {
        let mut position = 0;
        // SAFETY: as above.
        status(unsafe { (self.0.share_checkpoint)(lane.raw, tokens, &raw mut position) })?;
        Ok(position)
    }

    pub fn pending_publication(
        &self,
        lane: &Lane,
        checkpoint: u64,
    ) -> Result<Option<GufoSchedulerPublication>, Failure> {
        let mut publication = GufoSchedulerPublication::default();
        // SAFETY: as above.
        let pending = status(unsafe {
            (self.0.pending_publication)(self.0.context, lane.raw, checkpoint, &raw mut publication)
        })?;
        Ok(pending.then_some(publication))
    }

    pub fn warm_disk(&self, lane: &Lane, beside_after_us: i64) -> Result<bool, Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.warm_disk)(self.0.context, lane.raw, beside_after_us) })
    }

    pub fn disk_warm(&self, lane: &Lane) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.disk_warm)(lane.raw) }
    }

    pub fn reserve_state(&self, lane: &Lane, token_limit: usize) -> Result<bool, Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.reserve_state)(self.0.context, lane.raw, token_limit) })
    }

    pub fn extend_state(
        &self,
        lane: &Lane,
        generated: usize,
        token_limit: usize,
    ) -> Result<bool, Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.extend_state)(self.0.context, lane.raw, generated, token_limit) })
    }

    pub fn state_bytes(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.state_bytes)(self.0.context) }
    }

    /// `None` when the request was cancelled meanwhile.
    pub fn admit(
        &self,
        lane: &Lane,
        admit: Admit<'_>,
    ) -> Result<Option<GufoSchedulerAdmission>, Failure> {
        let mut admission = GufoSchedulerAdmission::default();
        let admitted = with_round(admit.round, |round| {
            let options = GufoSchedulerAdmit {
                watch: admit.watch,
                waited_checkpoint: admit.waited_checkpoint,
                beside_after_us: admit.beside_after_us,
                round,
            };
            // SAFETY: as above; the options live for the call, whose callee
            // takes over the watch.
            status(unsafe {
                (self.0.admit)(self.0.context, lane.raw, &raw const options, &raw mut admission)
            })
        })?;
        Ok(admitted.then_some(admission))
    }

    pub fn prepare_batch(&self, lane: &Lane) -> Result<(), Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.prepare_batch)(lane.raw) }).map(drop)
    }

    pub fn prefill(
        &self,
        lane: &Lane,
        max_tokens: usize,
        layer_groups: usize,
        round: Option<&mut dyn FnMut() -> bool>,
    ) -> Result<GufoSchedulerPrefill, Failure> {
        let mut prefill = GufoSchedulerPrefill::default();
        with_round(round, |round| {
            // SAFETY: as above.
            status(unsafe {
                (self.0.prefill)(lane.raw, max_tokens, layer_groups, round, &raw mut prefill)
            })
        })?;
        Ok(prefill)
    }

    pub fn observe_prefill(&self, tokens: usize, depth: usize, milliseconds: f64, alone: bool) {
        // SAFETY: as above.
        unsafe { (self.0.observe_prefill)(self.0.context, tokens, depth, milliseconds, alone) }
    }

    pub fn decide(
        &self,
        decision: GufoSchedulerDecision,
        prefilling: &[GufoSchedulerPrompt],
        decoding: &[GufoSchedulerDecoder],
        flags: QueueFlags,
    ) -> GufoSchedulerWork {
        let queues = GufoSchedulerQueues {
            prefilling: prefilling.as_ptr(),
            prefilling_count: prefilling.len(),
            decoding: decoding.as_ptr(),
            decoding_count: decoding.len(),
            capturing: flags.capturing,
            forming_batch: flags.forming_batch,
            after_decode: flags.after_decode,
            admission_open: flags.admission_open,
        };
        let mut work = GufoSchedulerWork::default();
        // SAFETY: as above; the queues live for the call.
        unsafe {
            (self.0.decide)(self.0.context, decision, &raw const queues, &raw mut work);
        }
        work
    }

    /// Runs `step` for the rows, as one batch when there is more than one.
    pub fn decode(
        &self,
        step: GufoSchedulerStep,
        rows: &mut [Row],
        width: usize,
    ) -> Result<(), Failure> {
        // SAFETY: as above; `Row` has the layout of the C row.
        status(unsafe {
            (self.0.decode)(self.0.context, step, rows.as_mut_ptr().cast(), rows.len(), width)
        })
        .map(drop)
    }

    /// Keeps a token's logprobs; the bytes a queued piece with them costs.
    pub fn keep_logprobs(
        &self,
        lane: &Lane,
        logprobs: *const c_void,
    ) -> Result<(Logprobs, usize), Failure> {
        let (mut kept, mut bytes) = (std::ptr::null(), 0);
        // SAFETY: as above.
        status(unsafe {
            (self.0.keep_logprobs)(
                self.0.context,
                lane.raw,
                logprobs,
                &raw mut kept,
                &raw mut bytes,
            )
        })?;
        Ok((Logprobs(kept), bytes))
    }

    /// Whether the prompt snapshot is done or needs nothing more.
    pub fn snapshot_ready(&self, lane: &Lane, start: bool) -> Result<bool, Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.snapshot)(lane.raw, start) })
    }

    pub fn held_text(&self, lane: &Lane) -> Result<Vec<u8>, Failure> {
        let mut text = GufoSchedulerBytes::EMPTY;
        // SAFETY: as above; the text lives until the lane's next call.
        unsafe {
            status((self.0.held_text)(lane.raw, &raw mut text))?;
            Ok(text.get().unwrap_or_default().to_vec())
        }
    }

    pub fn decode_text(&self, lane: &Lane, tokens: &[u32]) -> Result<Vec<u8>, Failure> {
        let mut text = GufoSchedulerBytes::EMPTY;
        // SAFETY: as above; the text lives until the lane's next call.
        unsafe {
            status((self.0.decode_text)(
                self.0.context,
                lane.raw,
                tokens.as_ptr(),
                tokens.len(),
                &raw mut text,
            ))?;
            Ok(text.get().unwrap_or_default().to_vec())
        }
    }

    pub fn finish(
        &self,
        lane: &Lane,
        finish: GufoSchedulerFinish,
        numbers: &mut GufoSchedulerNumbers,
    ) -> Result<(), Failure> {
        // SAFETY: as above.
        status(unsafe { (self.0.finish)(lane.raw, finish, numbers) }).map(drop)
    }

    /// Adds a request to `/metrics`; `seconds` since it arrived when it
    /// succeeded.
    pub fn record(&self, lane: &Lane, numbers: &GufoSchedulerNumbers, seconds: Option<f64>) {
        // SAFETY: as above.
        unsafe { (self.0.record)(self.0.context, lane.raw, numbers, seconds.unwrap_or(-1.0)) }
    }

    pub fn same_adapters(&self, lane: &Lane, other: &Lane) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.same_adapters)(lane.raw, other.raw) }
    }

    pub fn same_decode_group(&self, lane: &Lane, other: &Lane) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.same_decode_group)(lane.raw, other.raw) }
    }

    pub fn idle(&self) {
        // SAFETY: as above.
        unsafe { (self.0.idle)(self.0.context) }
    }

    pub fn poll_device_lost(&self) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.poll_device_lost)(self.0.context) }
    }

    pub fn prompt_bytes_available(&self) -> Option<usize> {
        let mut bytes = 0;
        // SAFETY: as above.
        unsafe { (self.0.prompt_bytes_available)(self.0.context, &raw mut bytes) }.then_some(bytes)
    }

    pub fn log_enabled(&self, level: Level) -> bool {
        // SAFETY: as above.
        unsafe { (self.0.log_enabled)(level as u32) }
    }

    pub fn log(&self, level: Level, component: &str, message: &str) {
        // SAFETY: as above; the ranges live for the call.
        unsafe {
            (self.0.log)(
                level as u32,
                GufoSchedulerBytes::new(component.as_bytes()),
                GufoSchedulerBytes::new(message.as_bytes()),
            );
        }
    }
}

/// The queue facts of a decision beyond the queues themselves.
#[derive(Debug, Clone, Copy, Default)]
pub struct QueueFlags {
    pub capturing: bool,
    pub forming_batch: bool,
    pub after_decode: bool,
    pub admission_open: bool,
}

/// One request in a decode unit, and what the unit did for it. What it lends
/// lives until the lane's next decode call, so the worker reads each row
/// before it decodes the lane again.
#[repr(transparent)]
pub struct Row(GufoSchedulerRow);

impl Row {
    pub fn new(lane: &Arc<crate::request::Request>, max_tokens: usize) -> Self {
        Self(GufoSchedulerRow {
            lane: lane.lane.raw,
            max_tokens,
            tokens: std::ptr::null(),
            token_count: 0,
            draft_rounds: 0,
            draft_tokens: 0,
            draft_accepted_tokens: 0,
            lookup_tokens: 0,
            lookup_accepted_tokens: 0,
            width: 1,
            stop_logprobs: std::ptr::null(),
            stop_token: 0,
            stop: false,
            has_stop_token: false,
            batched: false,
            failed: false,
        })
    }

    pub fn tokens(&self) -> &[GufoSchedulerToken] {
        // SAFETY: the host lends `token_count` tokens until the lane's next
        // decode call; see `Row`.
        #[allow(unsafe_code)]
        unsafe { gufo_ffi::input(self.0.tokens, self.0.token_count) }.unwrap_or_default()
    }

    /// The token that ended the reply, when the runner names it, with its
    /// logprobs.
    pub fn stop(&self) -> Option<(Option<u32>, *const c_void)> {
        let token = self.0.has_stop_token.then_some(self.0.stop_token);
        self.0.stop.then_some((token, self.0.stop_logprobs))
    }

    pub fn step(&self) -> &GufoSchedulerRow {
        &self.0
    }
}

/// The text of a token in a row.
pub fn piece(token: &GufoSchedulerToken) -> &[u8] {
    // SAFETY: as for `Row::tokens`, whose slice `token` is from.
    #[allow(unsafe_code)]
    unsafe { token.piece.get() }.unwrap_or_default()
}
