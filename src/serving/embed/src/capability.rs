//! What differs between the two services besides their metrics and checks:
//! the words users read.

/// Longest embedding input in tokens, `ext::kMaxInputTokens`.
pub const GUFO_EMBED_MAX_INPUT_TOKENS: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Capability {
    Embedding,
    Rerank,
}

impl Capability {
    /// `gufo serve <subcommand>`.
    pub(crate) fn subcommand(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Rerank => "rerank",
        }
    }

    /// `kind=` in the model load log.
    pub(crate) fn load_kind(self) -> &'static str {
        match self {
            Self::Embedding => "embedding_gemma2",
            Self::Rerank => "rerank",
        }
    }

    /// "Error loading <model>: ...".
    pub(crate) fn model_label(self) -> &'static str {
        match self {
            Self::Embedding => "EmbeddingGemma 2",
            Self::Rerank => "rerank model",
        }
    }

    /// "Error enabling <service>: ...".
    pub(crate) fn service_label(self) -> &'static str {
        match self {
            Self::Embedding => "EmbeddingGemma 2 service",
            Self::Rerank => "rerank service",
        }
    }

    pub(crate) fn cancelled(self) -> &'static str {
        match self {
            Self::Embedding => "embedding request cancelled",
            Self::Rerank => "rerank request cancelled",
        }
    }

    pub(crate) fn device_lost(self) -> &'static str {
        match self {
            Self::Embedding => "embedding device lost",
            Self::Rerank => "rerank device lost",
        }
    }
}
