//! Rank 0's side of the responses: one reader routes results to the requests
//! that wait for them, and acknowledgements to the instruction awaiting one.

use crate::Result;
use crate::control::ControlChannel;
use gufo_tp_wire::response::{KIND_ACKNOWLEDGEMENT, Response};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

/// A response that outlives the frame it came in.
pub struct Reply {
    /// Everything but the error.
    response: Response<'static>,
    error: Vec<u8>,
}

impl Reply {
    /// The peer chooses the size of the response, so its memory may be refused.
    fn new(response: &Response) -> Result<Self> {
        fn copy<T: Copy>(items: &[T]) -> Result<Vec<T>> {
            let mut copied = Vec::new();
            copied
                .try_reserve_exact(items.len())
                .map_err(|_| "TP response does not fit in memory".to_owned())?;
            copied.extend_from_slice(items);
            Ok(copied)
        }
        Ok(Self {
            response: Response {
                sequence: response.sequence,
                kind: response.kind,
                instruction_index: response.instruction_index,
                tokens: Cow::Owned(copy(&response.tokens)?),
                draft_tokens: response.draft_tokens,
                draft_accepted_tokens: response.draft_accepted_tokens,
                cached_prompt_tokens: response.cached_prompt_tokens,
                cache_snapshot_bytes: response.cache_snapshot_bytes,
                error: &[],
            },
            error: copy(response.error)?,
        })
    }

    pub fn response(&self) -> Response<'_> {
        Response {
            tokens: Cow::Borrowed(&self.response.tokens),
            error: &self.error,
            ..self.response.clone()
        }
    }
}

/// A request whose result is awaited.
struct Pending {
    /// Tells this registration from a later one of the same sequence.
    id: u64,
    reply: Option<Reply>,
    changed: Arc<Condvar>,
}

/// The one instruction whose acknowledgement is awaited.
struct Acknowledgement {
    sequence: u64,
    index: u64,
    /// Rank 1's error text once it answered; empty for a success.
    answer: Option<String>,
}

#[derive(Default)]
struct State {
    pending: HashMap<u64, Pending>,
    registrations: u64,
    acknowledgement: Option<Acknowledgement>,
    /// Why the broker stopped.
    failure: Option<String>,
}

struct Shared {
    control: Arc<ControlChannel>,
    capacity: usize,
    state: Mutex<State>,
    acknowledged: Condvar,
}

pub struct ResponseBroker {
    shared: Arc<Shared>,
    reader: Mutex<Option<JoinHandle<()>>>,
}

fn describe(failure: &str) -> String {
    if failure.is_empty() { "TP response broker is stopped" } else { failure }.to_owned()
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records the first reason and wakes every waiter.
    fn fail(&self, state: &mut State, reason: impl FnOnce() -> String) {
        state.failure.get_or_insert_with(reason);
        self.acknowledged.notify_all();
        for pending in state.pending.values() {
            pending.changed.notify_all();
        }
    }

    /// Reads responses until the channel or the broker ends.
    fn read(&self) {
        loop {
            let mut reply = None;
            let received = gufo_ffi::guard(Err("internal failure".to_owned()), || {
                self.control.receive_response(|response| {
                    reply = Some(Reply::new(response));
                    true
                })
            });
            let routed = match (received, reply) {
                (Ok(()), Some(Ok(reply))) => self.route(reply),
                (received, reply) => {
                    let error = received.err().or(reply.and_then(Result::err)).unwrap_or_default();
                    self.fail(&mut self.state(), || {
                        format!("TP worker response receive failed: {error}")
                    });
                    return;
                }
            };
            if !routed {
                self.control.interrupt();
                return;
            }
        }
    }

    /// Hands a response to whoever awaits it; false once the broker stopped,
    /// also over a response that nobody awaits.
    fn route(&self, reply: Reply) -> bool {
        let mut state = self.state();
        if state.failure.is_some() {
            return false;
        }
        let State { pending, acknowledgement, .. } = &mut *state;
        let sequence = reply.response.sequence;
        let refused = if reply.response.kind == KIND_ACKNOWLEDGEMENT {
            match acknowledgement {
                Some(awaited)
                    if awaited.answer.is_none()
                        && awaited.sequence == sequence
                        && awaited.index == reply.response.instruction_index =>
                {
                    awaited.answer = Some(String::from_utf8_lossy(&reply.error).into_owned());
                    self.acknowledged.notify_all();
                    return true;
                }
                _ => "TP cache acknowledgement is unknown or duplicate".to_owned(),
            }
        } else if acknowledgement.as_ref().is_some_and(|awaited| awaited.sequence == sequence) {
            "TP final response arrived before cache acknowledgement was consumed".to_owned()
        } else {
            match pending.get_mut(&sequence) {
                Some(awaited) if awaited.reply.is_none() => {
                    awaited.reply = Some(reply);
                    awaited.changed.notify_all();
                    return true;
                }
                _ => format!("TP response sequence is unknown or duplicate: {sequence}"),
            }
        };
        self.fail(&mut state, || refused);
        false
    }
}

impl ResponseBroker {
    /// Routes at most `capacity` results at once. `control` is rank 0's.
    pub fn new(control: Arc<ControlChannel>, capacity: usize) -> Result<Self> {
        let shared = Arc::new(Shared {
            control,
            capacity,
            state: Mutex::default(),
            acknowledged: Condvar::new(),
        });
        let reading = Arc::clone(&shared);
        let reader = thread::Builder::new()
            .spawn(move || reading.read())
            .map_err(|error| format!("TP response reader cannot start: {error}"))?;
        Ok(Self { shared, reader: Mutex::new(Some(reader)) })
    }

    /// Awaits the acknowledgement of instruction `index`. Sequence 0 is a
    /// cache operation that belongs to no request.
    pub fn register_instruction(&self, sequence: u64, index: u64) -> Result<()> {
        let mut state = self.shared.state();
        if state.failure.is_some()
            || state.acknowledgement.is_some()
            || (sequence != 0 && !state.pending.contains_key(&sequence))
        {
            return Err(format!(
                "TP cache acknowledgement cannot be registered: {}",
                state.failure.as_deref().unwrap_or_default()
            ));
        }
        state.acknowledgement = Some(Acknowledgement { sequence, index, answer: None });
        Ok(())
    }

    /// Waits for the acknowledgement; rank 1's refusal is the error.
    pub fn wait_for_instruction(&self) -> Result<()> {
        let mut state = self.shared.state();
        if state.acknowledgement.is_none() {
            return Err("TP cache acknowledgement is not registered".to_owned());
        }
        loop {
            if let Some(failure) = state.failure.as_deref().map(describe) {
                state.acknowledgement = None;
                return Err(failure);
            }
            let awaited = &mut state.acknowledgement;
            if let Some(answer) = awaited.as_mut().and_then(|awaited| awaited.answer.take()) {
                *awaited = None;
                return if answer.is_empty() { Ok(()) } else { Err(answer) };
            }
            state = self.shared.acknowledged.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Withdraws the acknowledgement of an instruction that was never sent;
    /// stops the broker when one already arrived for it.
    pub fn cancel_instruction(&self) -> Result<()> {
        let mut state = self.shared.state();
        let Some(awaited) = state.acknowledgement.take() else {
            return Err("TP cache acknowledgement is not registered".to_owned());
        };
        if awaited.answer.is_none() {
            return Ok(());
        }
        self.stop_over(
            state,
            "TP cache acknowledgement arrived before its instruction was sent".to_owned(),
        )
    }

    pub fn register_response(&self, sequence: u64) -> Result<()> {
        let mut state = self.shared.state();
        if let Some(failure) = &state.failure {
            return Err(describe(failure));
        }
        if state.pending.len() >= self.shared.capacity {
            return Err("TP response broker capacity is exhausted".to_owned());
        }
        if state.pending.contains_key(&sequence) {
            return Err("TP response sequence is already registered".to_owned());
        }
        state.registrations += 1;
        let id = state.registrations;
        let pending = Pending { id, reply: None, changed: Arc::new(Condvar::new()) };
        state.pending.insert(sequence, pending);
        Ok(())
    }

    /// Withdraws a result whose command was never sent; stops the broker when
    /// it already arrived.
    pub fn cancel_response(&self, sequence: u64) -> Result<()> {
        let mut state = self.shared.state();
        match state.pending.get(&sequence) {
            None => Err("TP response sequence is not registered".to_owned()),
            Some(pending) if pending.reply.is_none() => {
                state.pending.remove(&sequence);
                Ok(())
            }
            Some(_) => self.stop_over(
                state,
                format!("TP response arrived before command send completed: {sequence}"),
            ),
        }
    }

    pub fn wait_for_response(&self, sequence: u64) -> Result<Reply> {
        let mut state = self.shared.state();
        let Some(pending) = state.pending.get(&sequence) else {
            return Err("TP response sequence is not registered".to_owned());
        };
        let (id, changed) = (pending.id, Arc::clone(&pending.changed));
        loop {
            let pending = state.pending.get(&sequence).filter(|pending| pending.id == id);
            let Some(pending) = pending else {
                return Err("TP response sequence was already consumed".to_owned());
            };
            let ready = pending.reply.is_some();
            if let Some(failure) = &state.failure {
                return Err(describe(failure));
            }
            if ready && let Some(reply) = state.pending.remove(&sequence).and_then(|p| p.reply) {
                // Another caller may wait for the same result.
                changed.notify_all();
                return Ok(reply);
            }
            state = changed.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Stops over a broken order of calls and answers.
    fn stop_over(&self, mut state: MutexGuard<State>, reason: String) -> Result<()> {
        self.shared.fail(&mut state, || reason.clone());
        drop(state);
        self.shared.control.interrupt();
        Err(reason)
    }

    /// Ends the broker and its channel; every wait and later call fails with
    /// the first reason. Returns once the reader ended, also when another
    /// caller already waits for that.
    pub fn fail_all(&self, reason: String) {
        self.shared.fail(&mut self.shared.state(), || reason);
        self.shared.control.interrupt();
        // Held over the join, so a second caller waits for it too.
        let mut reader = self.reader.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reader) = reader.take() {
            // The reader catches its panics.
            let _ = reader.join();
        }
    }

    /// Why the broker stopped, or `None` while it works.
    pub fn failure(&self) -> Option<String> {
        self.shared.state().failure.as_deref().map(describe)
    }
}

impl Drop for ResponseBroker {
    fn drop(&mut self) {
        self.fail_all("TP response broker destroyed".to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_ffi::testing::refuse_nth;

    #[test]
    fn a_response_that_does_not_fit_in_memory_is_refused() {
        let (tokens, error) = ([7; 1024], [b'e'; 4096]);
        let response = Response {
            sequence: 3,
            tokens: Cow::Borrowed(&tokens),
            error: &error,
            ..Response::default()
        };
        let copied = Reply::new(&response).expect("memory");
        assert!(copied.response() == response);
        for nth in 1..=2 {
            let (refused, met) = refuse_nth(nth, || Reply::new(&response));
            assert!(met);
            assert_eq!(refused.err().as_deref(), Some("TP response does not fit in memory"));
        }
        assert!(!refuse_nth(3, || Reply::new(&response).map(drop)).1);
    }
}
