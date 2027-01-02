//! The output channel of one request, from the worker to its consumer.

use crate::abi::*;
use crate::host::Logprobs;
use crate::request::{Job, Request};
use crate::sync::{lock, wait, wait_until};
use gufo_ffi::Text;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

pub struct Piece {
    pub text: Vec<u8>,
    pub logprobs: Logprobs,
    /// Characters still held after this piece, for the next token's offset.
    pub held: Option<usize>,
    pub cost: usize,
}

#[derive(Clone, Copy)]
pub struct Progress {
    pub total: usize,
    pub cached: usize,
    pub processed: usize,
    pub time_ms: i64,
}

/// The result of an ended request.
pub struct End {
    pub failed: bool,
    pub numbers: GufoSchedulerNumbers,
    pub text: Vec<u8>,
    pub tokens: Vec<u32>,
    pub piece_ends: Vec<usize>,
    pub stop_sequence: Vec<u8>,
}

impl End {
    /// As the C interface names it, valid as long as this value.
    pub fn event(&self) -> GufoSchedulerEvent {
        GufoSchedulerEvent {
            kind: EVENT_END,
            failed: self.failed,
            numbers: self.numbers,
            text: Text::within(&self.text),
            tokens: self.tokens.as_ptr(),
            token_count: self.tokens.len(),
            piece_ends: self.piece_ends.as_ptr(),
            piece_end_count: self.piece_ends.len(),
            stop_sequence: Text::within(&self.stop_sequence),
            ..GufoSchedulerEvent::empty()
        }
    }
}

#[derive(Default)]
pub struct Output {
    pub pieces: VecDeque<Piece>,
    /// Bytes `pieces` holds of the budgets, and the most it ever held.
    pub buffered: usize,
    pub high_water: usize,
    /// Set at admission for streams; the consumer reports its start once.
    admitted: bool,
    /// The latest unread progress.
    progress: Option<Progress>,
    pub end: Option<Box<End>>,
}

impl Job {
    /// Queues a piece for a stream; false when a buffer limit refuses it.
    pub fn publish_piece(&self, text: &[u8], logprobs: Logprobs, logprob_bytes: usize) -> bool {
        let request = &self.request;
        if !request.options.publish_pieces {
            return true;
        }
        // An empty piece still takes a place in the queue: at no cost, any
        // number could wait for a slow consumer.
        let cost = text.len().max(1) + logprob_bytes;
        let held = if logprobs.is_none() { None } else { self.stops.held_characters() };
        let piece = Piece { text: text.to_vec(), logprobs, held, cost };
        let common = &request.common;
        let limit = common.options.max_buffered_output_bytes_per_request;
        let refused = {
            let mut output = lock(&request.output);
            if cost > limit.saturating_sub(output.buffered) {
                Some(("request_buffer", output.buffered))
            } else if !common.output_budget.try_reserve(cost) {
                Some(("total_buffer", output.buffered))
            } else {
                output.buffered += cost;
                output.high_water = output.high_water.max(output.buffered);
                output.pieces.push_back(piece);
                None
            }
        };
        let Some((reason, buffered)) = refused else {
            request.changed.notify_one();
            return true;
        };
        // Which budget refused the piece is the question when a stream stalls.
        common.debug("scheduler", || {
            format!(
                "event=backpressure request={} reason={reason} buffered_bytes={buffered} \
                 piece_bytes={cost} request_limit_bytes={limit} total_bytes={} \
                 total_limit_bytes={}",
                request.id,
                common.output_budget.buffered(),
                common.output_budget.limit(),
            )
        });
        false
    }

    /// Lets a stream commit its response before prompt processing.
    pub fn publish_admission(&self) {
        if self.request.options.publish_pieces {
            lock(&self.request.output).admitted = true;
            self.request.changed.notify_one();
        }
    }

    /// Replaces unread progress, so a slow consumer holds at most one update.
    pub fn publish_progress(&mut self) {
        if !self.request.options.publish_progress {
            return;
        }
        let now = Instant::now();
        let start = *self.prefill_start.get_or_insert(now);
        let total = self.numbers.prompt_tokens;
        let cached = self.numbers.cached_prompt_tokens.min(total);
        let progress = Progress {
            total,
            cached,
            processed: (cached + self.numbers.prefill_tokens).min(total),
            time_ms: now
                .saturating_duration_since(start)
                .as_millis()
                .try_into()
                .unwrap_or(i64::MAX),
        };
        lock(&self.request.output).progress = Some(progress);
        self.request.changed.notify_one();
    }
}

/// What a request's consumer hears next.
pub enum Event {
    Start,
    Progress(Progress),
    Piece(Piece),
    End(Box<End>),
}

/// `GufoSchedulerRequest`: the client's side of a request.
pub struct Consumer {
    pub request: Arc<Request>,
    /// What the last event lends.
    piece: Vec<u8>,
    end: Option<Box<End>>,
}

impl Consumer {
    pub fn new(request: Arc<Request>) -> Self {
        Self { request, piece: Vec::new(), end: None }
    }

    /// Waits for what comes next. Nothing follows the end: a further call never
    /// returns.
    pub fn wait(&self, await_start: bool) -> Event {
        let request = &self.request;
        let ready = |output: &Output| {
            output.end.is_some()
                || (await_start && output.admitted)
                || output.progress.is_some()
                || !output.pieces.is_empty()
        };
        let mut output = lock(&request.output);
        loop {
            let mut due = false;
            if let (true, Some(deadline)) = (await_start, request.options.stream_start) {
                let (guard, woken) = wait_until(&request.changed, output, deadline, ready);
                output = guard;
                due = !woken;
            } else {
                while !ready(&output) {
                    output = wait(&request.changed, output);
                }
            }
            // Admission precedes progress and output, even when the request
            // also ended before the consumer woke.
            if await_start && (due || output.admitted) {
                return Event::Start;
            }
            if let Some(progress) = output.progress.take() {
                return Event::Progress(progress);
            }
            if let Some(piece) = output.pieces.pop_front() {
                output.buffered -= piece.cost;
                request.common.output_budget.release(piece.cost);
                return Event::Piece(piece);
            }
            if let Some(end) = output.end.take() {
                return Event::End(end);
            }
        }
    }

    /// Waits for what comes next. Nothing follows the end.
    pub fn next(&mut self, await_start: bool) -> GufoSchedulerEvent {
        let mut event = GufoSchedulerEvent::empty();
        if self.end.is_some() {
            return event;
        }
        match self.wait(await_start) {
            Event::Start => event.kind = EVENT_START,
            Event::Progress(progress) => {
                event.kind = EVENT_PROGRESS;
                event.total = progress.total;
                event.cached = progress.cached;
                event.processed = progress.processed;
                event.time_ms = progress.time_ms;
            }
            Event::Piece(piece) => {
                self.piece = piece.text;
                event.kind = EVENT_PIECE;
                event.text = Text::within(&self.piece);
                event.logprobs = piece.logprobs.0;
            }
            Event::End(end) => {
                event = self.end.insert(end).event();
            }
        }
        event
    }
}
