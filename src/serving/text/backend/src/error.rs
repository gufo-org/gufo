//! How a call or a request ends without a result.

use crate::model::{
    GUFO_TEXT_MODEL_GENERATION, GUFO_TEXT_MODEL_INVALID, GUFO_TEXT_MODEL_MISSING,
    GUFO_TEXT_MODEL_REJECTED, GUFO_TEXT_MODEL_THREW, GUFO_TEXT_MODEL_TOO_LONG,
    GufoTextModelFailure,
};
use gufo_ffi::Text;

/// The scheduler's own errors, `GufoTextModelError`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    QueueFull,
    ClientQueueFull,
    DeadlineExceeded,
    OutputLimit,
    OutputBackpressure,
    SchedulerStopping,
    ToolChoiceUnsatisfied,
    InsufficientMemory,
    DeviceLost,
    /// The request can never fit in the shared session state (#715).
    InsufficientMemoryPermanent,
    /// A running request was stopped to let others continue when the shared
    /// session state ran out (#715).
    MemoryPressure,
}

impl Code {
    /// By their number in the C interface.
    pub const ALL: [Self; 11] = [
        Self::QueueFull,
        Self::ClientQueueFull,
        Self::DeadlineExceeded,
        Self::OutputLimit,
        Self::OutputBackpressure,
        Self::SchedulerStopping,
        Self::ToolChoiceUnsatisfied,
        Self::InsufficientMemory,
        Self::DeviceLost,
        Self::InsufficientMemoryPermanent,
        Self::MemoryPressure,
    ];

    /// The HTTP status.
    pub fn status(self) -> u16 {
        match self {
            Self::QueueFull | Self::ClientQueueFull => 429,
            Self::DeadlineExceeded => 408,
            Self::OutputLimit
            | Self::OutputBackpressure
            | Self::SchedulerStopping
            | Self::InsufficientMemory
            | Self::DeviceLost
            | Self::MemoryPressure => 503,
            Self::InsufficientMemoryPermanent => 507,
            Self::ToolChoiceUnsatisfied => 502,
        }
    }

    /// The stable name clients see.
    pub fn name(self) -> &'static str {
        match self {
            Self::QueueFull => "queue_full",
            Self::ClientQueueFull => "client_queue_full",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::OutputLimit => "output_limit",
            Self::OutputBackpressure => "output_backpressure",
            Self::SchedulerStopping => "scheduler_stopping",
            Self::ToolChoiceUnsatisfied => "tool_choice_unsatisfied",
            Self::InsufficientMemory => "insufficient_memory",
            Self::DeviceLost => "device_lost",
            Self::InsufficientMemoryPermanent => "insufficient_memory_permanent",
            Self::MemoryPressure => "memory_pressure",
        }
    }

    /// Whether the same request may succeed later.
    pub fn retryable(self) -> bool {
        !matches!(
            self,
            Self::OutputLimit
                | Self::ToolChoiceUnsatisfied
                | Self::DeviceLost
                | Self::InsufficientMemoryPermanent
        )
    }
}

/// What a client reads of a GPU context that can no longer execute work.
pub const DEVICE_LOST_MESSAGE: &str = "GPU context lost; restart required";

/// Why the scheduler refused or stopped a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub code: Code,
    pub message: Vec<u8>,
    pub required_bytes: Option<u64>,
    pub remaining_bytes: Option<u64>,
}

impl Refusal {
    pub fn new(code: Code, message: impl Into<Vec<u8>>) -> Self {
        Self { code, message: message.into(), required_bytes: None, remaining_bytes: None }
    }
}

/// How a call ended without a result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// The model cannot do this.
    Missing,
    /// The reply's body, or the message about a sampling option.
    Rejected {
        status: u16,
        code: String,
        text: Vec<u8>,
    },
    /// `sizes`: the prompt's tokens and the most the model takes.
    TooLong {
        message: Vec<u8>,
        sizes: Option<(u64, u64)>,
    },
    Invalid(Vec<u8>),
    Generation(Refusal),
    /// Another exception's message.
    Threw(Vec<u8>),
    /// An exception without a message.
    Unknown,
}

impl Stop {
    pub fn threw(message: &str) -> Self {
        Self::Threw(message.as_bytes().to_vec())
    }

    /// The error of a request that was admitted. Its prompt and options were
    /// checked before, so an exception about an argument or a length is about
    /// one that the server chose.
    pub(crate) fn admitted(self) -> Self {
        match self {
            Self::Invalid(message) | Self::TooLong { message, .. } => Self::Threw(message),
            stop => stop,
        }
    }

    /// Reads what a callback of the model reports.
    pub(crate) fn of(failure: &GufoTextModelFailure) -> Self {
        let Ok(message) = crate::calls::copy(text(failure.message)) else {
            return crate::calls::no_memory();
        };
        match failure.kind {
            GUFO_TEXT_MODEL_MISSING => Self::Missing,
            GUFO_TEXT_MODEL_REJECTED => Self::Rejected {
                status: u16::try_from(failure.status).unwrap_or(500),
                code: String::from_utf8_lossy(text(failure.code)).into_owned(),
                text: message,
            },
            GUFO_TEXT_MODEL_TOO_LONG => Self::TooLong {
                message,
                sizes: failure
                    .has_sizes
                    .then_some((failure.prompt_tokens, failure.max_prompt_tokens)),
            },
            GUFO_TEXT_MODEL_INVALID => Self::Invalid(message),
            GUFO_TEXT_MODEL_GENERATION => match Code::ALL.get(failure.error as usize) {
                Some(&code) => Self::Generation(Refusal {
                    code,
                    message,
                    required_bytes: failure.has_required_bytes.then_some(failure.required_bytes),
                    remaining_bytes: failure.has_remaining_bytes.then_some(failure.remaining_bytes),
                }),
                None => Self::Unknown,
            },
            GUFO_TEXT_MODEL_THREW => Self::Threw(message),
            _ => Self::Unknown,
        }
    }
}

/// A view that is valid during the callback.
#[allow(unsafe_code)]
fn text<'a>(view: Text) -> &'a [u8] {
    // SAFETY: the interface's contract: valid during the callback.
    unsafe { view.get() }.unwrap_or_default()
}
