//! `gufo bench`: the command line; `run` checks and runs the parsed
//! values.

pub(crate) mod run;

use crate::dispatch::{Host, Registry, print};
use crate::options::command::{self, Bytes, Refused, path};
use crate::options::draft::Draft;
use crate::options::lora::Lora;
use crate::options::provider::{Declared, provider_tokens};
use crate::options::sampling::{Sampling, without_presets};
use crate::options::values::{bytes, texts, unsigned};
use gufo_program_model::{GufoCliBenchRequest, GufoCliSizes};

/// The counts of one comma-separated value.
type Sizes = Vec<u64>;

/// The parsed command line; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq, clap::Parser)]
#[command(
    name = "gufo bench",
    about = "Benchmark prompt processing (pp) and token generation (tg) throughput."
)]
pub(crate) struct Request {
    /// Model ID, or path to a GGUF model file (required)
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Prompt token lengths to benchmark (default: 2048)
    #[arg(short = 'p', long, value_name = "n,n,...", value_parser = lengths)]
    #[arg(help_heading = "Workload")]
    pub n_prompt: Option<Sizes>,
    /// Generation token counts to benchmark (default: 128)
    #[arg(short = 'n', long, value_name = "n,n,...", value_parser = lengths)]
    #[arg(help_heading = "Workload")]
    pub n_gen: Option<Sizes>,
    /// Prefix context lengths to benchmark (default: 0)
    #[arg(short = 'd', long, value_name = "n,n,...", value_parser = counts)]
    #[arg(help_heading = "Workload")]
    pub n_depth: Option<Sizes>,
    /// Simultaneous requests, 1..8 (default: 1); pp is aggregate, tg per user
    #[arg(short, long, value_name = "n,n,...", value_parser = users, help_heading = "Workload")]
    pub concurrency: Option<Sizes>,
    /// Number of repetitions per measurement (default: 1)
    #[arg(short, long, value_name = "N", help_heading = "Workload")]
    pub repetitions: Option<u64>,
    /// Validate prefill logits against reference for N tokens (default: 0 = disabled)
    #[arg(long, value_name = "N", help_heading = "Workload")]
    pub validate_prefill: Option<u64>,
    #[command(flatten)]
    pub draft: Draft,
    #[command(flatten)]
    pub sampling: Sampling,
    /// Flash-Next: YaRN, required when depth + prompt or generation exceeds the native 262144
    #[arg(long, help_heading = "Model")]
    pub enable_yarn: bool,
    /// Print detailed timing, latency breakdown, and tok/s metrics
    #[arg(short, long, help_heading = "General")]
    pub verbose: bool,
    #[command(flatten)]
    pub lora: Lora,
    #[arg(skip)]
    pub provider_options: Vec<Bytes>,
}

fn sizes(values: &Option<Sizes>) -> GufoCliSizes {
    match values {
        Some(values) => GufoCliSizes { set: true, values: values.as_ptr(), count: values.len() },
        None => GufoCliSizes { set: false, values: std::ptr::null(), count: 0 },
    }
}

impl Request {
    /// Calls `run` with the C mirror of the request, valid for the call.
    pub(crate) fn with_ffi<R>(&self, run: impl FnOnce(&GufoCliBenchRequest) -> R) -> R {
        let (lora, _files) = self.lora.ffi();
        let options = texts(&self.provider_options);
        run(&GufoCliBenchRequest {
            lora,
            model: bytes(&self.model),
            n_prompt: sizes(&self.n_prompt),
            n_gen: sizes(&self.n_gen),
            n_depth: sizes(&self.n_depth),
            concurrency: sizes(&self.concurrency),
            repetitions: unsigned(self.repetitions),
            validate_prefill: unsigned(self.validate_prefill),
            draft: self.draft.ffi(),
            sampling: self.sampling.ffi(),
            enable_yarn: self.enable_yarn,
            verbose: self.verbose,
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        })
    }
}

/// Reads whole numbers separated by commas.
fn counts(text: &str) -> Result<Sizes, &'static str> {
    let counts: Result<Sizes, _> = text.split(',').map(str::parse).collect();
    counts.map_err(|_| "must be whole numbers separated by commas")
}

/// `counts` without its zeros.
fn lengths(text: &str) -> Result<Sizes, &'static str> {
    let mut lengths = counts(text)?;
    lengths.retain(|&length| length != 0);
    Ok(lengths)
}

/// `counts` from 1 to 8.
fn users(text: &str) -> Result<Sizes, &'static str> {
    counts(text)
        .ok()
        .filter(|users| users.iter().all(|count| (1..=8).contains(count)))
        .ok_or("must be request counts between 1 and 8 separated by commas")
}

pub(crate) fn command(declared: &[Declared]) -> clap::Command {
    without_presets(command::command::<Request>(declared))
}

/// Reads `args` (after the command name) with the options providers declare
/// for `gufo bench`.
pub(crate) fn parse(args: &[&[u8]], declared: &[Declared]) -> Result<Request, Refused> {
    let (mut request, matches) = command::parse::<Request>(command(declared), args)?;
    request.lora.order(&matches);
    let unsupported =
        ["--n-depth", "--validate-prefill", "--concurrency", "--enable-yarn", "--verbose"];
    request
        .lora
        .reject(&matches, &unsupported, " is unsupported with text LoRA in the shared runner")
        .map_err(Refused::Reason)?;
    request.provider_options = provider_tokens(&matches, declared);
    Ok(request)
}

/// Runs `gufo bench` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry: Registry = host.open_registry();
    let declared = host.provider_options(&registry, b"bench");
    let code = match parse(args, &declared) {
        Err(refused) => refused.print(command(&declared)),
        Ok(request) => {
            let (code, print_usage) = host.bench(&registry, &request);
            if print_usage {
                print(&command::help(command(&declared)));
            }
            code
        }
    };
    host.close_registry(registry);
    code
}

#[cfg(test)]
#[path = "bench_tests.rs"]
mod tests;
