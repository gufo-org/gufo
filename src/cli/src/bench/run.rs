//! `gufo bench` after its command line.

use std::time::Instant;

use crate::bench::Request;
use crate::host::crt::{error_text, print_text};
use crate::text::run::{Answer, Cache, Choice, Command, Model, Workload, choose, with_runner};

/// The checks after the command line was read; what to measure.
fn check(model: &mut impl Model, request: &Request) -> Result<Workload, Vec<u8>> {
    let mut request = request.clone();
    // Giving one workload drops the default of the other.
    match (&request.n_prompt, &request.n_gen) {
        (Some(_), None) => request.n_gen = Some(Vec::new()),
        (None, Some(_)) => request.n_prompt = Some(Vec::new()),
        _ => {}
    }
    let empty = |lengths: &Option<Vec<u64>>| lengths.as_ref().is_some_and(Vec::is_empty);
    if request.repetitions == Some(0)
        || (empty(&request.n_prompt)
            && empty(&request.n_gen)
            && request.validate_prefill.unwrap_or(0) == 0)
    {
        return Err(b"Benchmark needs positive repetitions and at least one workload".to_vec());
    }
    let workload = model.create_bench(&request)?;
    request.draft.warn_deprecated();
    Ok(workload)
}

/// Runs the benchmark over `model`; the exit code, and whether the usage
/// follows what was printed.
pub(crate) fn run(mut model: impl Model, request: &Request) -> (i32, bool) {
    let workload = match check(&mut model, request) {
        Ok(workload) => workload,
        Err(message) => {
            error_text(&[b"Error: ", &message, b"\n"]);
            return (2, true);
        }
    };
    let Some(path) = &request.model else {
        error_text(&[b"Error: --model <PATH> is required\n"]);
        return (2, false);
    };
    let start = Instant::now();
    let path = model.native(path);
    let concurrent = request.concurrency.iter().flatten().any(|&count| count != 1);
    let adapted = request.lora.requested();
    let backend = request.draft.backend();
    let command = Command::Bench { concurrent };
    let code = match choose(&mut model, command, &path, adapted, backend, b"", start) {
        Err(code) => code,
        Ok(Choice::Driver) => model.drive(),
        Ok(Choice::Runner) => with_runner(model, &path, start, |model, id| {
            measure(model, id, &workload, adapted, &mut print_text)
        }),
    };
    (code, false)
}

/// A prompt of exactly `tokens` tokens, from repeated text.
fn prompt_of(model: &impl Model, tokens: usize) -> Result<Vec<u8>, Vec<u8>> {
    const PHRASE: &[u8] = b" the quick brown fox jumps over the lazy dog";
    if model.count_tokens(b"")? >= tokens {
        return Ok(Vec::new());
    }
    // Each count tokenizes the whole prefix again. Bracket the number of
    // complete phrases by doubling, then trim just the last phrase. A
    // tokenizer can merge tokens as a word grows, so search at phrase
    // boundaries, not at arbitrary byte offsets.
    let mut text = PHRASE.to_vec();
    let (mut low, mut high) = (0, 1);
    while model.count_tokens(&text)? < tokens {
        low = high;
        text.extend_from_within(..);
        high *= 2;
    }
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if model.count_tokens(&text[..middle * PHRASE.len()])? < tokens {
            low = middle;
        } else {
            high = middle;
        }
    }
    text.truncate(high * PHRASE.len());
    while !text.is_empty() && model.count_tokens(&text)? > tokens {
        text.pop();
    }
    Ok(text)
}

/// The mean of `rates` and their sample standard deviation.
#[allow(clippy::cast_precision_loss)]
fn spread(rates: &[f64]) -> String {
    let count = rates.len() as f64;
    let mean = rates.iter().sum::<f64>() / count;
    let squares: f64 = rates.iter().map(|rate| (rate - mean) * (rate - mean)).sum();
    let deviation = if rates.len() > 1 { (squares / (count - 1.0)).sqrt() } else { 0.0 };
    format!("{mean:.2} \u{b1} {deviation:.2}")
}

/// The table of the results, a row at a time.
struct Table<'a> {
    id: &'a str,
    width: usize,
    /// The rate of a test without a timed run.
    none: &'a str,
    print: &'a mut dyn FnMut(&[u8]),
}

impl Table<'_> {
    fn line(&mut self, name: &str, test: &str, rate: &str) {
        let width = self.width;
        (self.print)(format!("| {name:<width$} | {test:>18} | {rate:>21} |\n").as_bytes());
    }
    fn head(&mut self) {
        self.line("model", "test", "t/s");
        self.line(&"-".repeat(self.width), &"-".repeat(18), &"-".repeat(21));
    }
    fn row(&mut self, axis: &str, tokens: usize, depth: usize, rates: &[f64]) {
        let mut test = format!("{axis}{tokens}");
        if depth > 0 {
            test += &format!(" @ d{depth}");
        }
        let rate = if rates.is_empty() { self.none.to_owned() } else { spread(rates) };
        self.line(self.id, &test, &rate);
    }
}

/// Runs of one prompt after a context, which the session already holds: the
/// first run prefills it and later ones restore it from the prompt cache.
struct Runs<'a> {
    depth: usize,
    context: &'a [u8],
    prompt: Vec<u8>,
    prompted: usize,
    generated: usize,
    adapted: bool,
}

impl Runs<'_> {
    fn next(&self, model: &mut impl Model) -> Result<Answer, Vec<u8>> {
        let reuse = self.depth > 0;
        if reuse {
            model.measure(self.context, 1, Cache { reuse, capture: true })?;
        }
        let prompt = [self.context, &self.prompt].concat();
        let run = model.measure(&prompt, self.generated, Cache { reuse, capture: false })?;
        let asked = (self.depth + self.prompted, self.generated);
        if self.adapted && (run.prompt_tokens, run.completion_tokens) != asked {
            return Err(format!(
                "benchmark requested {} prompt and {} generated tokens, ran {} and {}",
                asked.0, asked.1, run.prompt_tokens, run.completion_tokens
            )
            .into_bytes());
        }
        Ok(run)
    }
}

/// Runs the workloads on the loaded model and gives `print` the table.
fn measure(
    model: &mut impl Model,
    id: &[u8],
    workload: &Workload,
    adapted: bool,
    print: &mut dyn FnMut(&[u8]),
) -> Result<(), Vec<u8>> {
    /// Generation without a context continues a prompt this long.
    const SEED_TOKENS: usize = 16;
    let none = if adapted { "n/a" } else { "0" };
    let name = String::from_utf8_lossy(id);
    let mut table = Table { id: &name, width: id.len().max(5), none, print };
    table.head();
    // Tokens every prompt starts with, such as a beginning-of-sequence token.
    let framing = model.count_tokens(b"")?;
    // The first pass of each test is not timed: it prepares the kernels of its
    // shape, and a draft model's calibration settles.
    let passes = workload.repetitions.max(1) + 1;
    for &depth in &workload.depths {
        let context = if depth > 0 { prompt_of(model, depth)? } else { Vec::new() };
        let context = &context[..];
        for &prompted in &workload.prompts {
            let prompt = prompt_of(model, prompted + if depth > 0 { framing } else { 0 })?;
            let runs = Runs { depth, context, prompt, prompted, generated: 1, adapted };
            let mut rates = Vec::new();
            for pass in 0..passes {
                let run = runs.next(model)?;
                let held = run.cached_prompt_tokens;
                // A model may continue from a boundary slightly before the
                // context's end. Anything less is another depth than the row's.
                if depth > 0 && (held == 0 || held + workload.prefill_unit < depth) {
                    return Err(format!(
                        "benchmark needs {depth} tokens of context, but the prompt cache held {held}"
                    )
                    .into_bytes());
                }
                if pass > 0 {
                    rates.extend(run.prefill_rate(run.prompt_tokens.saturating_sub(held)));
                }
            }
            table.row("pp", prompted, depth, &rates);
        }
        for &generated in &workload.generations {
            let prompted = if depth > 0 { 0 } else { SEED_TOKENS };
            let prompt = if depth > 0 { Vec::new() } else { prompt_of(model, prompted)? };
            let runs = Runs { depth, context, prompt, prompted, generated, adapted };
            let mut rates = Vec::new();
            for pass in 0..passes {
                let run = runs.next(model)?;
                if pass > 0 {
                    rates.extend(run.decode_rate());
                }
            }
            table.row("tg", generated, depth, &rates);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
