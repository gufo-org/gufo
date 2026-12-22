//! `gufo bench`: the command line of the C++ command it replaces
//! (src/cli/bench/bench.cpp at gufo-org/gufo#1587); src/cli/bench checks
//! and runs the parsed values.

use crate::abi::GufoCliBytes;
use crate::dispatch::{Host, Registry, error, print, usage_error};
use crate::draft::{Draft, DraftOptions, GufoCliDraft, Wording};
use crate::lora::{GufoCliLora, Lora, LoraOptions};
use crate::parser::{self, Kind, Parsed, Parser};
use crate::prompt::CommandLine;
use crate::provider::{Declared, ProviderOptions};
use crate::sampling::{GufoCliSampling, Sampling, SamplingOptions};
use crate::values::{GufoCliUnsigned, texts, unsigned};

/// A list of token counts; `set` false keeps the default list.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliSizes {
    pub set: bool,
    pub values: *const u64,
    pub count: usize,
}

/// The parsed command line (`BenchCommandLine`). Options left unset keep the
/// C++ defaults.
#[repr(C)]
pub struct GufoCliBenchRequest {
    pub model: GufoCliBytes,
    pub lora: GufoCliLora,
    pub n_prompt: GufoCliSizes,
    pub n_gen: GufoCliSizes,
    pub n_depth: GufoCliSizes,
    pub concurrency: GufoCliSizes,
    pub repetitions: GufoCliUnsigned,
    pub validate_prefill: GufoCliUnsigned,
    pub draft: GufoCliDraft,
    pub sampling: GufoCliSampling,
    pub enable_yarn: bool,
    pub verbose: bool,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

/// The parsed command line; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub lora: Lora,
    pub n_prompt: Option<Vec<u64>>,
    pub n_gen: Option<Vec<u64>>,
    pub n_depth: Option<Vec<u64>>,
    pub concurrency: Option<Vec<u64>>,
    pub repetitions: Option<u64>,
    pub validate_prefill: Option<u64>,
    pub draft: Draft,
    pub sampling: Sampling,
    pub enable_yarn: bool,
    pub verbose: bool,
    pub provider_options: Vec<Vec<u8>>,
}

fn sizes(values: &Option<Vec<u64>>) -> GufoCliSizes {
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
            model: GufoCliBytes::new(&self.model),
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

/// `ParseCommaSeparatedSizes`: comma-separated `std::from_chars` counts,
/// without empty items; zeros are dropped unless `keep_zero`.
fn parse_sizes(text: &[u8], keep_zero: bool) -> Option<Vec<u64>> {
    if text.is_empty() || text.ends_with(b",") {
        return None;
    }
    let mut sizes = Vec::new();
    for part in text.split(|&byte| byte == b',') {
        let value = parser::unsigned(part)?;
        if value != 0 || keep_zero {
            sizes.push(value);
        }
    }
    Some(sizes)
}

/// The options in the C++ registration order.
struct Options {
    parser: Parser,
    provider: ProviderOptions,
    model: usize,
    lora: LoraOptions,
    n_prompt: usize,
    n_gen: usize,
    n_depth: usize,
    concurrency: usize,
    repetitions: usize,
    validate_prefill: usize,
    draft: DraftOptions,
    sampling: SamplingOptions,
    enable_yarn: usize,
    verbose: usize,
}

fn options(declared: &[Declared]) -> Options {
    let mut parser = Parser::new(
        b"gufo bench",
        b"Benchmark prompt processing (pp) and token generation (tg) throughput.",
    );
    let mut add = |short: &[u8], long: &[u8], hint: &[u8], help: &[u8], group: &[u8], kind| {
        parser.add(short, long, hint, help, group, kind)
    };
    const WORKLOAD: &[u8] = b"Workload";
    let model = add(
        b"-m",
        b"--model",
        b"PATH",
        b"Model ID, or path to a GGUF model file (required)",
        b"Model",
        Kind::Bytes,
    );
    let n_prompt = add(
        b"-p",
        b"--n-prompt",
        b"n,n,...",
        b"Prompt token lengths to benchmark (default: 2048)",
        WORKLOAD,
        Kind::Custom,
    );
    let n_gen = add(
        b"-n",
        b"--n-gen",
        b"n,n,...",
        b"Generation token counts to benchmark (default: 128)",
        WORKLOAD,
        Kind::Custom,
    );
    let n_depth = add(
        b"-d",
        b"--n-depth",
        b"n,n,...",
        b"Prefix context lengths to benchmark (default: 0)",
        WORKLOAD,
        Kind::Custom,
    );
    let concurrency = add(
        b"-c",
        b"--concurrency",
        b"n,n,...",
        b"Simultaneous requests, 1..8 (default: 1); pp is aggregate, tg per user",
        WORKLOAD,
        Kind::Custom,
    );
    let repetitions = add(
        b"-r",
        b"--repetitions",
        b"N",
        b"Number of repetitions per measurement (default: 1)",
        WORKLOAD,
        Kind::Unsigned,
    );
    let validate_prefill = add(
        b"",
        b"--validate-prefill",
        b"N",
        b"Validate prefill logits against reference for N tokens (default: 0 = disabled)",
        WORKLOAD,
        Kind::Unsigned,
    );
    let draft = DraftOptions::register(&mut add, Wording::Bench);
    let sampling = SamplingOptions::register(&mut add, b"Sampling", false, false);
    let enable_yarn = add(
        b"",
        b"--enable-yarn",
        b"",
        b"Flash-Next: YaRN, required when depth + prompt or generation exceeds the native 262144",
        b"Model",
        Kind::Flag,
    );
    let verbose = add(
        b"-v",
        b"--verbose",
        b"",
        b"Print detailed timing, latency breakdown, and tok/s metrics",
        b"General",
        Kind::Flag,
    );
    let lora = LoraOptions::register(&mut add);
    let provider = ProviderOptions::register(&mut parser, declared);
    Options {
        parser,
        provider,
        model,
        lora,
        n_prompt,
        n_gen,
        n_depth,
        concurrency,
        repetitions,
        validate_prefill,
        draft,
        sampling,
        enable_yarn,
        verbose,
    }
}

impl Options {
    /// The custom check of option `index`, spelled `name`.
    fn check(&self, index: usize, name: &[u8], value: &[u8]) -> Result<(), Vec<u8>> {
        if let Some(result) = self.draft.check(index, name, value) {
            return result;
        }
        if index == self.n_prompt || index == self.n_gen {
            parse_sizes(value, false)
                .map(drop)
                .ok_or_else(|| [&b"Invalid token counts for "[..], name].concat())
        } else if index == self.n_depth {
            parse_sizes(value, true)
                .map(drop)
                .ok_or_else(|| [&b"Invalid prefix lengths for "[..], name].concat())
        } else if index == self.concurrency {
            match parse_sizes(value, true) {
                Some(sizes)
                    if !sizes.is_empty() && sizes.iter().all(|&size| (1..=8).contains(&size)) =>
                {
                    Ok(())
                }
                _ => Err(b"--concurrency requires request counts between 1 and 8".to_vec()),
            }
        } else {
            Ok(())
        }
    }

    fn request(&self, parsed: &Parsed, lora: Lora) -> Request {
        let list = |index, keep_zero| {
            parsed.bytes(index).map(|value| parse_sizes(&value, keep_zero).unwrap_or_default())
        };
        Request {
            lora,
            model: parsed.bytes(self.model).unwrap_or_default(),
            n_prompt: list(self.n_prompt, false),
            n_gen: list(self.n_gen, false),
            n_depth: list(self.n_depth, true),
            concurrency: list(self.concurrency, true),
            repetitions: parsed.unsigned(self.repetitions),
            validate_prefill: parsed.unsigned(self.validate_prefill),
            draft: self.draft.values(parsed),
            sampling: self.sampling.values(parsed),
            enable_yarn: parsed.flag(self.enable_yarn),
            verbose: parsed.flag(self.verbose),
            provider_options: self.provider.tokens(parsed),
        }
    }
}

/// Reads `args` (after the command name) with the options providers declare
/// for `gufo bench`. `float` reads a `float` as `std::stof` does.
pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> CommandLine<Request> {
    let mut lora = Lora::default();
    let options = options(declared);
    match options.parser.parse_with(args, float, &mut |index, name, value| {
        options.lora.read(&mut lora, index, name, value)?;
        options.check(index, name, value)
    }) {
        Err(message) => CommandLine::Error(message),
        Ok(parsed) if parsed.help => CommandLine::Help,
        Ok(parsed) => {
            let lora = options.lora.finish(&parsed, lora);

            if let Err(message) = lora.reject(
                &options.parser,
                &parsed,
                &[
                    b"--n-depth",
                    b"--validate-prefill",
                    b"--concurrency",
                    b"--enable-yarn",
                    b"--verbose",
                ],
                b" is unsupported with text LoRA in the shared runner",
            ) {
                return CommandLine::Error(message);
            }
            CommandLine::Run(options.request(&parsed, lora))
        }
    }
}

/// The help of `gufo bench` with the options providers declare for it.
pub(crate) fn help(declared: &[Declared]) -> Vec<u8> {
    options(declared).parser.help()
}

/// `PrintBenchHelp`: built over a registry of its own, as before.
fn print_help(host: &impl Host) {
    let registry = host.open_registry();
    print(&help(&host.provider_options(&registry, b"bench")));
    host.close_registry(registry);
}

/// Runs `gufo bench` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry: Registry = host.open_registry();
    let declared = host.provider_options(&registry, b"bench");
    let code = match parse(args, &declared, &|text| host.parse_float(text)) {
        CommandLine::Error(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        CommandLine::Error(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            print_help(host);
            2
        }
        CommandLine::Help => {
            print_help(host);
            0
        }
        CommandLine::Run(request) => {
            let (code, print_usage) = host.bench(&registry, &request);
            if print_usage {
                print_help(host);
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
