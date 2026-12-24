//! The speculative-decoding options `gufo prompt`, `chat` and `bench` share,
//! in their C++ registration order: `--speculative`, the draft models and the
//! deprecated draft settings, which are read and then ignored.

use crate::abi::GufoCliBytes;
use crate::crt::error_text;
use crate::parser::{Kind, Parsed, Value};

pub(crate) const MTP_MODEL_HELP: &[u8] =
    b"Path to the MTP draft GGUF (Qwen3.8-Flash-Next: mtp-...-shared-*.gguf). \
Omit it when the --model GGUF carries its own MTP block, as Qwen4-35B-A3B \
does: the model then drafts from itself.";

/// The draft models given.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliDraft {
    pub mtp_model: GufoCliBytes,
    pub dflash_model: GufoCliBytes,
    pub dspark_model: GufoCliBytes,
}

/// The draft options a command line set. `speculative` is empty for `none`
/// and `off`; the deprecated `draft_*` values are only warned about.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Draft {
    pub speculative: Option<Vec<u8>>,
    pub mtp_model: Vec<u8>,
    pub dflash_model: Vec<u8>,
    pub dspark_model: Vec<u8>,
    pub draft_policy: Option<Vec<u8>>,
    pub draft_tokens: Option<u64>,
    pub min_draft_tokens: Option<u64>,
}

impl Draft {
    /// The C mirror, valid while `self` lives.
    pub(crate) fn ffi(&self) -> GufoCliDraft {
        GufoCliDraft {
            mtp_model: GufoCliBytes::new(&self.mtp_model),
            dflash_model: GufoCliBytes::new(&self.dflash_model),
            dspark_model: GufoCliBytes::new(&self.dspark_model),
        }
    }

    /// The backend that drafts: `off` when it was turned off, the one of the
    /// draft model given when `--speculative` was not, or none (empty).
    pub(crate) fn backend(&self) -> &[u8] {
        match &self.speculative {
            Some(backend) if backend.is_empty() => b"off",
            Some(backend) => backend,
            None if !self.dspark_model.is_empty() => b"dspark",
            None if !self.dflash_model.is_empty() => b"dflash2",
            None if !self.mtp_model.is_empty() => b"mtp",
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

const DEPRECATED: &[u8] = b"Deprecated and ignored: each model sets its draft length";

/// How `--speculative` reports a backend it does not know.
#[derive(Clone, Copy)]
pub(crate) enum Wording {
    /// `gufo prompt` and `gufo chat`.
    Prompt,
    /// `gufo bench`.
    Bench,
}

/// The indices of the draft options in a parser.
pub(crate) struct DraftOptions {
    speculative: usize,
    mtp_model: usize,
    dflash_model: usize,
    draft_policy: usize,
    dspark_model: usize,
    draft_tokens: usize,
    min_draft_tokens: usize,
    wording: Wording,
}

impl DraftOptions {
    /// Registers the options through `add` (`Parser::add`); `--speculative`
    /// is a `Kind::Custom` option that `check` validates.
    pub(crate) fn register(
        add: &mut impl FnMut(&[u8], &[u8], &[u8], &[u8], &[u8], Kind) -> usize,
        wording: Wording,
    ) -> Self {
        const GROUP: &[u8] = b"Speculative";
        Self {
            speculative: add(
                b"",
                b"--speculative",
                b"off|none|mtp|dflash2|dspark",
                b"Omit to use --dflash-model, --dspark-model or the model default. Use off or none to disable drafting.",
                GROUP,
                Kind::Custom,
            ),
            mtp_model: add(b"", b"--mtp-model", b"PATH", MTP_MODEL_HELP, GROUP, Kind::Bytes),
            dflash_model: add(
                b"",
                b"--dflash-model",
                b"PATH",
                b"Path to the DFlash2 drafter",
                GROUP,
                Kind::Bytes,
            ),
            draft_policy: add(b"", b"--draft-policy", b"POLICY", DEPRECATED, GROUP, Kind::Bytes),
            dspark_model: add(
                b"",
                b"--dspark-model",
                b"PATH",
                b"Path to GGUF model containing DSpark support weights",
                GROUP,
                Kind::Bytes,
            ),
            draft_tokens: add(b"", b"--draft-tokens", b"N", DEPRECATED, GROUP, Kind::Unsigned32),
            min_draft_tokens: add(
                b"",
                b"--min-draft-tokens",
                b"N",
                DEPRECATED,
                GROUP,
                Kind::Unsigned32,
            ),
            wording,
        }
    }

    /// The check of `Kind::Custom` option `index`, spelled `name`: `Some`
    /// with the result for `--speculative`, `None` for other options.
    pub(crate) fn check(
        &self,
        index: usize,
        name: &[u8],
        value: &[u8],
    ) -> Option<Result<(), Vec<u8>>> {
        if index != self.speculative {
            return None;
        }
        if matches!(value, b"none" | b"off" | b"mtp" | b"dflash2" | b"dspark") {
            return Some(Ok(()));
        }
        Some(Err(match self.wording {
            Wording::Prompt => [
                &b"Unknown speculative backend '"[..],
                value,
                b"' for ",
                name,
                b" (must be 'none', 'off', 'mtp', 'dflash2', or 'dspark')",
            ]
            .concat(),
            Wording::Bench => [&b"Unknown speculative backend: "[..], value].concat(),
        }))
    }

    pub(crate) fn values(&self, parsed: &Parsed) -> Draft {
        let bytes = |index| parsed.bytes(index).unwrap_or_default();
        let speculative = match parsed.last(self.speculative) {
            Some(Value::Bytes(backend)) if backend == b"none" || backend == b"off" => {
                Some(Vec::new())
            }
            Some(Value::Bytes(backend)) => Some(backend.clone()),
            _ => None,
        };
        Draft {
            speculative,
            mtp_model: bytes(self.mtp_model),
            dflash_model: bytes(self.dflash_model),
            dspark_model: bytes(self.dspark_model),
            draft_policy: parsed.bytes(self.draft_policy),
            draft_tokens: parsed.unsigned(self.draft_tokens),
            min_draft_tokens: parsed.unsigned(self.min_draft_tokens),
        }
    }
}
