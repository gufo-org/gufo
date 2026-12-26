//! The `/metrics` series the scheduler updates itself.

use crate::abi::{GufoSchedulerMetrics, GufoSchedulerSlotMetrics};
use gufo_metrics::{Series, Value};
use std::ffi::c_void;

macro_rules! series {
    ($(#[$meta:meta])* $name:ident from $source:ident { $($field:ident),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy)]
        pub struct $name { $(pub $field: &'static Value),* }

        impl $name {
            /// `None` when a series is missing.
            ///
            /// # Safety
            /// Each pointer is null or a series of a registry that is never
            /// destroyed.
            #[allow(unsafe_code)]
            pub unsafe fn new(source: &$source) -> Option<Self> {
                // SAFETY: as the caller guarantees.
                Some(Self { $($field: unsafe { value(source.$field) }?),* })
            }
        }
    };
}

/// # Safety
/// `cell` is null or a series of a registry that is never destroyed.
#[allow(unsafe_code)]
unsafe fn value(cell: *const c_void) -> Option<&'static Value> {
    // SAFETY: as the caller guarantees.
    unsafe { cell.cast::<Series>().as_ref() }.map(|series| &series.value)
}

series! {
    /// Series of the whole process.
    Metrics from GufoSchedulerMetrics {
        device_lost,
        prompt_tokens,
        generated_tokens,
        draft_rounds,
        draft_tokens,
        draft_accepted_tokens,
        lookup_tokens,
        lookup_accepted_tokens,
        requests_processing,
        requests_deferred,
        queue_seconds,
        first_token_seconds,
        inter_token_seconds,
        logical_prompt_tokens,
        prefix_cache_queries,
        prefix_cache_hits,
        request_preemptions,
    }
}

series! {
    /// Series of one session.
    SlotMetrics from GufoSchedulerSlotMetrics {
        prompt_tokens,
        prefill_seconds,
        generated_tokens,
        decode_seconds,
        draft_tokens,
        draft_accepted_tokens,
    }
}
