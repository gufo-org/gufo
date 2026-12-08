//! The sampling options of `gufo serve llm`, `prompt`, `chat` and `bench`:
//! the C++ `RegisterSamplingOptions` they shared (src/cli/sampling_options.hpp
//! at gufo-org/gufo#1587), with its two help variants.

use crate::parser::{Kind, Parsed};
use crate::values::{GufoCliFloat, GufoCliSigned, GufoCliUnsigned, float, signed, unsigned};

/// `sampling::SamplingConfig`; the options that are set are the ones the
/// command line supplied (`sampling::SamplingOverrides`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliSampling {
    pub temperature: GufoCliFloat,
    pub top_k: GufoCliSigned,
    pub top_p: GufoCliFloat,
    pub min_p: GufoCliFloat,
    pub min_keep: GufoCliUnsigned,
    pub seed: GufoCliSigned,
    pub repeat_penalty: GufoCliFloat,
    pub repeat_last_n: GufoCliUnsigned,
    pub frequency_penalty: GufoCliFloat,
    pub presence_penalty: GufoCliFloat,
    pub thinking_temperature: GufoCliFloat,
}

/// The sampling options a command line set; `None` keeps the default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Sampling {
    pub temperature: Option<f32>,
    pub top_k: Option<i64>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub min_keep: Option<u64>,
    pub seed: Option<i64>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<u64>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub thinking_temperature: Option<f32>,
}

impl Sampling {
    pub(crate) fn ffi(&self) -> GufoCliSampling {
        GufoCliSampling {
            temperature: float(self.temperature),
            top_k: signed(self.top_k),
            top_p: float(self.top_p),
            min_p: float(self.min_p),
            min_keep: unsigned(self.min_keep),
            seed: signed(self.seed),
            repeat_penalty: float(self.repeat_penalty),
            repeat_last_n: unsigned(self.repeat_last_n),
            frequency_penalty: float(self.frequency_penalty),
            presence_penalty: float(self.presence_penalty),
            thinking_temperature: float(self.thinking_temperature),
        }
    }
}

/// The indices of the sampling options in a parser.
pub(crate) struct SamplingOptions([usize; 11]);

impl SamplingOptions {
    /// Registers the options in `group` through `add` (`Parser::add`).
    /// `short_aliases` adds `-t` and `-s`; `model_defaults` words the help
    /// for commands whose model presets supply the defaults.
    pub(crate) fn register(
        add: &mut impl FnMut(&[u8], &[u8], &[u8], &[u8], &[u8], Kind) -> usize,
        group: &[u8],
        short_aliases: bool,
        model_defaults: bool,
    ) -> Self {
        let pick =
            |model: &'static [u8], plain: &'static [u8]| if model_defaults { model } else { plain };
        let alias = |short: &'static [u8]| if short_aliases { short } else { b"" };
        Self([
            add(
                alias(b"-t"),
                b"--temperature",
                b"T",
                pick(
                    b"Randomness scale; 0 selects greedy (default: model/thinking preset)",
                    b"Randomness scale; 0.0 selects greedy argmax (default: 0.0)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--top-k",
                b"K",
                pick(
                    b"Highest-logit token limit; 0 disables (default: model preset)",
                    b"Keep only the K highest-logit tokens (default: 0 = disabled)",
                ),
                group,
                Kind::Int,
            ),
            add(
                b"",
                b"--top-p",
                b"P",
                pick(
                    b"Cumulative probability cutoff (default: model/thinking preset)",
                    b"Keep the smallest token set whose cumulative probability reaches P \
(default: 1.0 = disabled)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--min-p",
                b"P",
                pick(
                    b"Keep tokens with probability at least P times the best token (default: \
model preset, otherwise 0.0 = disabled)",
                    b"Keep tokens with probability at least P times the best token (default: \
0.0 = disabled)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--min-keep",
                b"N",
                pick(
                    b"Minimum candidates retained by enabled sampling filters (default: model \
preset, otherwise 0)",
                    b"Minimum candidates retained by enabled sampling filters (default: 0)",
                ),
                group,
                Kind::Unsigned,
            ),
            add(
                alias(b"-s"),
                b"--seed",
                b"N",
                b"RNG seed for reproducible generation (default: -1 = random)",
                group,
                Kind::Int64,
            ),
            add(
                b"",
                b"--repeat-penalty",
                b"N",
                pick(
                    b"Multiplicative penalty for recently used tokens (default: model preset, \
otherwise 1.0 = disabled)",
                    b"Multiplicative penalty for recently used tokens (default: 1.0 = disabled)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--repeat-last-n",
                b"N",
                pick(
                    b"Trailing token window used by repetition penalties (default: model \
preset, otherwise 64; 0 = disabled)",
                    b"Trailing token window used by repetition penalties (default: 64; 0 = \
disabled)",
                ),
                group,
                Kind::Unsigned,
            ),
            add(
                b"",
                b"--frequency-penalty",
                b"N",
                pick(
                    b"Penalty multiplied by each token's generated occurrence count (default: \
model preset, otherwise 0.0 = disabled)",
                    b"Penalty multiplied by each token's generated occurrence count (default: \
0.0 = disabled)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--presence-penalty",
                b"N",
                pick(
                    b"Generated-token presence penalty (default: model/thinking preset)",
                    b"One-time penalty for tokens already generated in this response \
(default: 0.0 = disabled)",
                ),
                group,
                Kind::Float,
            ),
            add(
                b"",
                b"--thinking-temperature",
                b"T",
                b"Randomness scale inside reasoning blocks (default: same as --temperature)",
                group,
                Kind::Float,
            ),
        ])
    }

    pub(crate) fn values(&self, parsed: &Parsed) -> Sampling {
        let [
            temperature,
            top_k,
            top_p,
            min_p,
            min_keep,
            seed,
            repeat_penalty,
            repeat_last_n,
            frequency,
            presence,
            thinking_temperature,
        ] = self.0;
        Sampling {
            temperature: parsed.float(temperature),
            top_k: parsed.int(top_k).map(i64::from),
            top_p: parsed.float(top_p),
            min_p: parsed.float(min_p),
            min_keep: parsed.unsigned(min_keep),
            seed: parsed.int64(seed),
            repeat_penalty: parsed.float(repeat_penalty),
            repeat_last_n: parsed.unsigned(repeat_last_n),
            frequency_penalty: parsed.float(frequency),
            presence_penalty: parsed.float(presence),
            thinking_temperature: parsed.float(thinking_temperature),
        }
    }
}
