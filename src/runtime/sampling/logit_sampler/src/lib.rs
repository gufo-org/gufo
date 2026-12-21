//! The numeric core of the CPU token sampler: penalties, temperature,
//! top-k, top-p and min-p over full or compact logit rows, normalization,
//! draws and raw log probabilities. `src/runtime/sampling/sampling.cpp`
//! keeps the request state (history, penalty counts, grammar, reasoning
//! budget, RNG state) and calls the C interface in
//! `include/gufo/logit_sampler.h`.
//!
//! Every result is reproducible bit for bit on a given platform: each sum is
//! taken in token order, `exp` and `ln` come from the platform math library
//! (glibc's libm on Linux, the MSVC CRT on Windows, so results can differ
//! between them), and nothing is contracted into FMA (Rust never contracts;
//! the code uses no `mul_add`).
//! `tests/runtime/sampling/sampling_parity_test.cpp` checks the results
//! against bit patterns recorded from the C++ sampler this crate replaced.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]
// `!(a > b)` deliberately treats NaN as a failure.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod abi;
mod block;
mod build;
mod constrained;
mod draw;
mod greedy;
mod linear;
mod logprobs;
mod penalty;
mod rng;
mod row;
mod scratch;
mod selected;
mod softmax;
mod top_p;
mod types;
mod workers;

pub use abi::{
    GufoSamplingAllowed, GufoSamplingAllowsFn, GufoSamplingAppendFn, GufoSamplingMaskFn,
    GufoSamplingOutput,
};
pub use types::{
    GufoSamplingCandidate, GufoSamplingConfig, GufoSamplingLogprob, GufoSamplingPenalty,
    GufoSamplingProbability, GufoSamplingStatus,
};
