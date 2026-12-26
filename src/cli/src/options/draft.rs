//! The speculative-decoding options `gufo prompt`, `chat` and `bench` share,
//! in their C++ registration order: `--speculative`, the draft models and the
//! deprecated draft settings, which are read and then ignored.

use crate::host::crt::error_text;
use crate::options::command::{Bytes, path, text};
use crate::options::values::bytes;
use clap::builder::{PossibleValuesParser, TypedValueParser};
use gufo_program_model::GufoCliDraft;

pub(crate) const MTP_MODEL_HELP: &str = "Path to the MTP draft GGUF (Qwen3.8-Flash-Next: mtp-...-shared-*.gguf). \
Omit it when the --model GGUF carries its own MTP block, as Qwen4-35B-A3B \
does: the model then drafts from itself.";

/// `--speculative`, empty for `none` and `off`.
fn backend() -> impl TypedValueParser<Value = Bytes> {
    PossibleValuesParser::new(["off", "none", "mtp", "dflash2", "dspark"]).map(|name| {
        match &name[..] {
            "none" | "off" => Bytes::new(),
            _ => name.into_bytes(),
        }
    })
}

// A doc comment would lose its full stop.
const SPECULATIVE_HELP: &str = "Omit to use --dflash-model, --dspark-model or the model default. \
                                Use off or none to disable drafting.";

/// The draft options a command line set. The deprecated `draft_*` values are
/// only warned about.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
#[command(next_help_heading = "Speculative")]
pub(crate) struct Draft {
    #[arg(long, value_name = "off|none|mtp|dflash2|dspark", value_parser = backend())]
    #[arg(hide_possible_values = true, help = SPECULATIVE_HELP)]
    pub speculative: Option<Bytes>,
    #[arg(long, value_name = "PATH", value_parser = path(), help = MTP_MODEL_HELP)]
    pub mtp_model: Option<Bytes>,
    /// Path to the DFlash2 drafter
    #[arg(long, value_name = "PATH", value_parser = path())]
    pub dflash_model: Option<Bytes>,
    #[arg(long, value_name = "POLICY", value_parser = text(), help = DEPRECATED)]
    pub draft_policy: Option<Bytes>,
    /// Path to GGUF model containing DSpark support weights
    #[arg(long, value_name = "PATH", value_parser = path())]
    pub dspark_model: Option<Bytes>,
    #[arg(long, value_name = "N", help = DEPRECATED)]
    pub draft_tokens: Option<u32>,
    #[arg(long, value_name = "N", help = DEPRECATED)]
    pub min_draft_tokens: Option<u32>,
}

impl Draft {
    /// The C mirror, valid while `self` lives.
    pub(crate) fn ffi(&self) -> GufoCliDraft {
        GufoCliDraft {
            mtp_model: bytes(&self.mtp_model),
            dflash_model: bytes(&self.dflash_model),
            dspark_model: bytes(&self.dspark_model),
        }
    }

    /// The backend that drafts: `off` when it was turned off, the one of the
    /// draft model given when `--speculative` was not, or none (empty).
    pub(crate) fn backend(&self) -> &[u8] {
        match &self.speculative {
            Some(backend) if backend.is_empty() => b"off",
            Some(backend) => backend,
            None if self.dspark_model.is_some() => b"dspark",
            None if self.dflash_model.is_some() => b"dflash2",
            None if self.mtp_model.is_some() => b"mtp",
            None => b"",
        }
    }

    /// Each model sets its draft settings (`TextSpeculativeDefaults`).
    pub(crate) fn warn_deprecated(&self) {
        for (option, given) in [
            (&b"--draft-tokens"[..], self.draft_tokens.is_some()),
            (b"--min-draft-tokens", self.min_draft_tokens.is_some()),
            (b"--draft-policy", self.draft_policy.is_some()),
        ] {
            if given {
                error_text(&[b"Warning: ", option, b" is deprecated and ignored\n"]);
            }
        }
    }
}

pub(crate) const DEPRECATED: &str = "Deprecated and ignored: each model sets its draft length";
