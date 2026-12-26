//! The sampling options `gufo serve llm`, `prompt`, `chat` and `bench` share,
//! with the two wordings of their help.

use crate::options::values::{float, signed, unsigned};
use clap::Command;
use clap::builder::Resettable;
use gufo_program_model::GufoCliSampling;

/// The sampling options a command line set; `None` keeps the default. The
/// help is that of the commands whose model presets supply the defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, clap::Args)]
#[command(next_help_heading = "Sampling")]
pub(crate) struct Sampling {
    /// Randomness scale; 0 selects greedy (default: model/thinking preset)
    #[arg(short, long, value_name = "T", allow_negative_numbers = true)]
    pub temperature: Option<f32>,
    /// Highest-logit token limit; 0 disables (default: model preset)
    #[arg(long, value_name = "K", allow_negative_numbers = true)]
    pub top_k: Option<i32>,
    /// Cumulative probability cutoff (default: model/thinking preset)
    #[arg(long, value_name = "P", allow_negative_numbers = true)]
    pub top_p: Option<f32>,
    /// Keep tokens with probability at least P times the best token (default: model preset,
    /// otherwise 0.0 = disabled)
    #[arg(long, value_name = "P", allow_negative_numbers = true)]
    pub min_p: Option<f32>,
    /// Minimum candidates retained by enabled sampling filters (default: model preset, otherwise
    /// 0)
    #[arg(long, value_name = "N")]
    pub min_keep: Option<u64>,
    /// RNG seed for reproducible generation (default: -1 = random)
    #[arg(short, long, value_name = "N", allow_negative_numbers = true)]
    pub seed: Option<i64>,
    /// Multiplicative penalty for recently used tokens (default: model preset, otherwise 1.0 =
    /// disabled)
    #[arg(long, value_name = "N", allow_negative_numbers = true)]
    pub repeat_penalty: Option<f32>,
    /// Trailing token window used by repetition penalties (default: model preset, otherwise 64;
    /// 0 = disabled)
    #[arg(long, value_name = "N")]
    pub repeat_last_n: Option<u64>,
    // `allow_negative_numbers` knows no `-.5` and no `-1e-5`.
    /// Penalty multiplied by each token's generated occurrence count (default: model preset,
    /// otherwise 0.0 = disabled)
    #[arg(long, value_name = "N", allow_hyphen_values = true)]
    pub frequency_penalty: Option<f32>,
    /// Generated-token presence penalty (default: model/thinking preset)
    #[arg(long, value_name = "N", allow_hyphen_values = true)]
    pub presence_penalty: Option<f32>,
}

/// `command` for a run without model presets: the help names the engine's
/// defaults, and there is no `-t` and no `-s`.
pub(crate) fn without_presets(command: Command) -> Command {
    command.mut_args(|arg| {
        let help = match arg.get_id().as_str() {
            "temperature" => "Randomness scale; 0.0 selects greedy argmax (default: 0.0)",
            "top_k" => "Keep only the K highest-logit tokens (default: 0 = disabled)",
            "top_p" => {
                "Keep the smallest token set whose cumulative probability reaches P (default: \
                 1.0 = disabled)"
            }
            "min_p" => {
                "Keep tokens with probability at least P times the best token (default: 0.0 = \
                 disabled)"
            }
            "min_keep" => "Minimum candidates retained by enabled sampling filters (default: 0)",
            "seed" => return arg.short(Resettable::Reset),
            "repeat_penalty" => {
                "Multiplicative penalty for recently used tokens (default: 1.0 = disabled)"
            }
            "repeat_last_n" => {
                "Trailing token window used by repetition penalties (default: 64; 0 = disabled)"
            }
            "frequency_penalty" => {
                "Penalty multiplied by each token's generated occurrence count (default: 0.0 = \
                 disabled)"
            }
            "presence_penalty" => {
                "One-time penalty for tokens already generated in this response (default: 0.0 = \
                 disabled)"
            }
            _ => return arg,
        };
        arg.short(Resettable::Reset).help(help)
    })
}

impl Sampling {
    pub(crate) fn ffi(&self) -> GufoCliSampling {
        GufoCliSampling {
            temperature: float(self.temperature),
            top_k: signed(self.top_k.map(i64::from)),
            top_p: float(self.top_p),
            min_p: float(self.min_p),
            min_keep: unsigned(self.min_keep),
            seed: signed(self.seed),
            repeat_penalty: float(self.repeat_penalty),
            repeat_last_n: unsigned(self.repeat_last_n),
            frequency_penalty: float(self.frequency_penalty),
            presence_penalty: float(self.presence_penalty),
        }
    }
}
