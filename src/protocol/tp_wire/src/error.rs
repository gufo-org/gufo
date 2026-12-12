//! Why a frame or handshake step was refused.

/// A refused frame or handshake message. Every refusal ends the channel: the
/// two ranks no longer agree on what was sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The peer sent something the protocol does not allow, or a frame this
    /// rank was asked to send breaks the protocol's rules.
    Invalid(String),
    /// A tag or token proof did not match: the bytes were changed, replayed,
    /// reordered or dropped, or the peer does not hold the token.
    Authentication(&'static str),
    /// The channel already refused a frame, or a call came out of order.
    State(&'static str),
    /// A frame's buffer could not be allocated.
    Memory,
}

impl Error {
    pub fn invalid(message: &str) -> Self {
        Self::Invalid(message.to_owned())
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
            Self::Authentication(message) | Self::State(message) => message,
            Self::Memory => "TP frame buffer allocation failed",
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
