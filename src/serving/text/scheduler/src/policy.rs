//! Which work unit runs next. The policy holds no request state: the worker
//! owns the queues and executes each decision.

use crate::abi::GufoSchedulerProfile;
use crate::prefill_rate::PrefillRate;

/// Longest a decoder should wait for one layer group of a prompt pass. The
/// group count follows from the measured pass time, up to the profile's
/// maximum and one group per unit of the pass's tokens. A pass within a unit
/// is split only by the time passes like it spent on a context as deep.
const TARGET_DECODER_WAIT_MS: f64 = 250.0;

/// Prompts prefill shortest remaining first, which minimises the mean time to
/// first token. A prompt that has waited while others prefilled this many
/// times its own remaining tokens goes before every shorter one, so a stream
/// of shorter prompts delays it by at most that much work.
const PREFILL_AGING: usize = 2;

#[derive(Debug, Clone, Copy, Default)]
pub struct Prompt {
    pub remaining_tokens: usize,
    /// Tokens already in its context: the depth its next pass attends over.
    pub position: usize,
    /// Prompt tokens other requests prefilled since it was admitted.
    pub waited_tokens: usize,
    /// Arrival order: a lower value arrived first and wins ties.
    pub arrival: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Decoder {
    /// Owed a step: it waited through a prefill unit since its last one.
    pub due: bool,
    /// Has produced at least one token.
    pub started: bool,
}

/// The resident requests at one decision, each queue in its service order.
#[derive(Debug, Clone, Copy)]
pub struct WorkQueues<'a> {
    pub prefilling: &'a [Prompt],
    pub decoding: &'a [Decoder],
    /// A request holds a session while its prompt snapshot completes.
    pub capturing: bool,
    /// Every resident request is being prepared for one batched multi-token
    /// decode plan.
    pub forming_batch: bool,
    /// No prefill unit has run beside decoders since the last decode.
    pub after_decode: bool,
    /// A free session would admit a request arriving during this unit.
    pub admission_open: bool,
}

/// Prefill one prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWork {
    /// Its index in `WorkQueues::prefilling` (`Policy::next_prefill`).
    pub request: usize,
    /// Decoders are runnable and wait for this unit.
    pub beside_decoders: bool,
    /// A short prompt or a pending capture waits for this unit.
    pub peer_waiting: bool,
    /// Prompt tokens this unit may consume; `None` leaves the whole remaining
    /// prompt to the runner.
    pub max_tokens: Option<usize>,
    /// Layer groups the pass is split into, with a decode round between groups
    /// (`Policy::between_groups`). One runs it unsplit.
    pub layer_groups: usize,
}

/// Decode one round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeWork {
    /// Requests the decode plan is chosen for.
    pub candidates: usize,
    /// Take only due requests, in queue order.
    pub due_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    Prefill(PrefillWork),
    Decode(DecodeWork),
}

pub struct Policy {
    profile: GufoSchedulerProfile,
    /// The runner can stop a prompt between passes and resume it. Without it,
    /// every prompt runs whole, in one unsplit pass.
    incremental_prefill: bool,
}

impl Policy {
    /// `None` for an incomplete profile.
    pub fn new(profile: GufoSchedulerProfile, incremental_prefill: bool) -> Option<Self> {
        let GufoSchedulerProfile {
            unit_tokens,
            pass_tokens,
            max_layer_groups,
            max_yield_decode_width,
            shared_pass_tokens: _,
        } = profile;
        let complete =
            ![unit_tokens, pass_tokens, max_layer_groups, max_yield_decode_width].contains(&0);
        complete.then_some(Self { profile, incremental_prefill })
    }

    fn short(&self, prompt: &Prompt) -> bool {
        prompt.remaining_tokens <= self.profile.unit_tokens
    }

    /// What one pass covers beside decoders.
    fn shared_pass_tokens(&self) -> usize {
        match self.profile.shared_pass_tokens {
            0 => self.profile.pass_tokens,
            shared => shared.min(self.profile.pass_tokens),
        }
    }

    fn layer_groups(&self, rate: &PrefillRate, prompt: &Prompt) -> usize {
        let profile = &self.profile;
        // A short remainder, such as a cached continuation, is a short pass:
        // each group adds a decode round to its time to first token, and a unit
        // of tokens is what one group may carry, so its tokens never split it.
        // Its context can: deep in a long one the pass reads every attention
        // row for those few tokens. A group carries at most the decoders' wait
        // of that time, once few-token passes measured it; until then it runs
        // unsplit.
        if self.short(prompt) {
            return rate.estimate_context(prompt.position).map_or(1, |context| {
                ((context / TARGET_DECODER_WAIT_MS).ceil() as usize)
                    .clamp(1, profile.max_layer_groups)
            });
        }
        let tokens = prompt.remaining_tokens.min(self.shared_pass_tokens());
        // Until a lone pass has been measured, assume a full pass needs the
        // most groups.
        let groups = match rate.estimate(tokens) {
            Some(pass) => pass / TARGET_DECODER_WAIT_MS,
            None => profile.max_layer_groups as f64 * tokens as f64 / profile.pass_tokens as f64,
        };
        // At most one group per unit of these tokens, which is how arXiv
        // 2510.08055 (section 4.4) sizes its groups: every group adds a decode
        // round to the prompt's time to first token. A dense model's full pass
        // saves too little over unit-sized passes to pay for more rounds; a
        // deep pass still gets groups no longer than a unit-sized pass at that
        // depth.
        let units = tokens.div_ceil(profile.unit_tokens);
        (groups.ceil() as usize).clamp(1, profile.max_layer_groups.min(units))
    }

    /// One decode step of the round between two layer groups of a pass, for
    /// `waiting` decoders that have not stepped in it yet: as many as the
    /// profile batches. The worker repeats it until each has stepped once.
    /// `None` without decoders.
    pub fn between_groups(&self, waiting: usize) -> Option<DecodeWork> {
        let candidates = waiting.min(self.profile.max_yield_decode_width);
        (candidates > 0).then_some(DecodeWork { candidates, due_only: false })
    }

    /// The prompt that prefills next, as an index into `prefilling`: one a unit
    /// finishes, the shortest first; then any aged one (`PREFILL_AGING`), the
    /// earliest arrival first; then the shortest remaining prompt. Ties go to
    /// the earlier arrival. Only the order of units changes with it, never how
    /// a unit is sized. `None` without prompts.
    pub fn next_prefill(&self, prefilling: &[Prompt]) -> Option<usize> {
        // A prompt one unit finishes costs its peers at most that unit and goes
        // first even ahead of an aged one, which would otherwise take every
        // unit in unit-sized passes while short peers wait. Sessions bound how
        // many such prompts can overtake.
        let rank = |&at: &usize| {
            let prompt = &prefilling[at];
            let remaining = prompt.remaining_tokens;
            if self.short(prompt) {
                (0, remaining, prompt.arrival)
            } else if prompt.waited_tokens >= PREFILL_AGING.saturating_mul(remaining) {
                (1, 0, prompt.arrival)
            } else {
                (2, remaining, prompt.arrival)
            }
        };
        (0..prefilling.len()).min_by_key(rank)
    }

    /// The next work unit; `None` without a resident request. `rate` is the
    /// recent prefill rate of passes that ran alone.
    pub fn next(&self, queues: &WorkQueues, rate: &PrefillRate) -> Option<Work> {
        let due = queues.decoding.iter().filter(|decoder| decoder.due).count();
        let decode = DecodeWork {
            candidates: if due > 0 { due } else { queues.decoding.len() },
            due_only: due > 0,
        };
        let Some(request) = self.next_prefill(queues.prefilling) else {
            return (decode.candidates > 0).then_some(Work::Decode(decode));
        };
        let prompt = &queues.prefilling[request];
        if !queues.decoding.is_empty() {
            // Give simultaneous new requests one bounded chunk to form their
            // first batch. Once decoding starts, every due decoder runs before
            // more prefill.
            let assemble_first_batch = queues.forming_batch
                && queues.after_decode
                && self.short(prompt)
                && !queues.decoding.iter().any(|decoder| decoder.started);
            if due > 0 && !assemble_first_batch {
                return Some(Work::Decode(decode));
            }
            // The runner keeps its efficient pass width and splits the pass by
            // layers, so decoders wait for one group, not one pass. One that
            // cannot stop a prompt mid-way runs all of it.
            let incremental = self.incremental_prefill;
            return Some(Work::Prefill(PrefillWork {
                request,
                beside_decoders: true,
                peer_waiting: false,
                max_tokens: incremental.then(|| self.shared_pass_tokens()),
                layer_groups: if incremental { self.layer_groups(rate, prompt) } else { 1 },
            }));
        }
        // Bound work for short waiting prefills and captures as well as
        // decoders. A long prefill alone keeps the profile's pass width while a
        // free session could admit an arrival, which then waits for one such
        // pass, not a wider one the runner takes when nobody can join (#470).
        // Otherwise it retains the runner's own widest pass.
        let short_peer = queues
            .prefilling
            .iter()
            .enumerate()
            .any(|(peer, prompt)| peer != request && self.short(prompt));
        let peer_waiting = queues.capturing || short_peer;
        let max_tokens = if !self.incremental_prefill {
            None
        } else if peer_waiting {
            Some(self.profile.unit_tokens)
        } else {
            queues.admission_open.then_some(self.profile.pass_tokens)
        };
        Some(Work::Prefill(PrefillWork {
            request,
            beside_decoders: false,
            peer_waiting,
            max_tokens,
            layer_groups: 1,
        }))
    }
}
