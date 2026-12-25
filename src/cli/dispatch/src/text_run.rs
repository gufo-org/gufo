//! `gufo prompt` and `gufo chat` after their command line, and what
//! `gufo bench` shares with them: which of the provider's code runs the
//! model, and its load.

use std::io::{BufRead, Read};
use std::time::Instant;

use crate::args::os_string;
use crate::bench;
use crate::crt::{crt_text_input, error_text, general, normalize_line, print_text};
use crate::prompt::{Request, TextCommand};

/// An exit code and the message of the error.
pub(crate) type Failure = (i32, Vec<u8>);

/// Why a model did not load.
pub(crate) enum Loading {
    /// The provider's answer.
    Refused(Vec<u8>),
    /// An exception.
    Failed(Vec<u8>),
}

/// The values of `ext::ChatRole`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum Role {
    System = 0,
    User = 2,
    Assistant = 3,
}

/// What a benchmark run does with the prompt cache. Without `capture` it takes
/// no checkpoint, which could split a prefill pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Cache {
    pub reuse: bool,
    pub capture: bool,
}

/// What `gufo bench` measures: the lengths to run, defaults included.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Workload {
    pub prompts: Vec<usize>,
    pub generations: Vec<usize>,
    /// The contexts each of them continues; 0 is none.
    pub depths: Vec<usize>,
    pub repetitions: usize,
    /// A model may continue a context this many tokens before its end.
    pub prefill_unit: usize,
}

/// Who runs a model file or directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Provider {
    pub directory: bool,
    /// Whether a provider claims the model; without one the rest is empty.
    pub known: bool,
    pub id: Vec<u8>,
    /// It gives the server's engine a runner.
    pub has_runner: bool,
    /// It has code of its own for this command.
    pub has_driver: bool,
    /// Its `bench` driver measures simultaneous requests.
    pub measures_concurrency: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Answer {
    pub prompt_tokens: usize,
    /// Of these, taken from the prompt cache.
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    pub lookup_tokens: usize,
    pub lookup_accepted_tokens: usize,
    pub text: Vec<u8>,
    /// What encloses the reasoning in `text`; empty without one.
    pub reasoning_open: Vec<u8>,
    pub reasoning_close: Vec<u8>,
}

impl Answer {
    /// `tokens` of the prompt per second, when prefill was timed.
    pub(crate) fn prefill_rate(&self, tokens: usize) -> Option<f64> {
        (self.prefill_ms > 0.0).then(|| rate(tokens, self.prefill_ms))
    }
    /// Tokens per second after the first one, when there were any.
    pub(crate) fn decode_rate(&self) -> Option<f64> {
        (self.decode_ms > 0.0 && self.completion_tokens > 1)
            .then(|| rate(self.completion_tokens - 1, self.decode_ms))
    }
}

#[allow(clippy::cast_precision_loss)]
fn rate(tokens: usize, ms: f64) -> f64 {
    tokens as f64 / (ms / 1000.0)
}

/// The model of one command. The calls come in this order; an `Err` text is
/// the reason.
pub(crate) trait Model {
    /// Reads the provider options and checks the sampling options.
    fn create_text(&mut self, command: TextCommand, request: &Request) -> Result<(), Vec<u8>>;
    fn create_bench(&mut self, request: &bench::Request) -> Result<Workload, Vec<u8>>;
    /// `text` in the encoding of the C++ code, which prints and reads it.
    fn native(&self, text: &[u8]) -> Vec<u8>;
    /// Finds the provider of the model file or directory.
    fn open(&mut self) -> Result<Provider, Vec<u8>>;
    /// Completes the options for the provider's own `driver` or its runner.
    fn prepare(&mut self, backend: &[u8], driver: bool, prompt: &[u8]) -> Result<(), Failure>;
    /// Runs the provider's own driver; the exit code.
    fn drive(&mut self) -> i32;
    /// Whether this build can load a runner.
    fn has_engine(&self) -> bool;
    /// Loads the runner; the name of the model.
    fn load(&mut self) -> Result<Vec<u8>, Loading>;
    /// Adds a message to the conversation, with the images of the command
    /// line if asked.
    fn message(
        &mut self,
        role: Role,
        content: &[u8],
        thought: &[u8],
        with_images: bool,
    ) -> Result<(), Vec<u8>>;
    /// Answers the conversation, `streamed` as one of several turns.
    fn chat(&mut self, streamed: bool, on_text: &mut dyn FnMut(&[u8])) -> Result<Answer, Vec<u8>>;
    /// Continues `prompt` without a chat template.
    fn complete(
        &mut self,
        prompt: &[u8],
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<Answer, Vec<u8>>;
    /// One benchmark run, which generates `tokens` tokens.
    fn measure(&mut self, prompt: &[u8], tokens: usize, cache: Cache) -> Result<Answer, Vec<u8>>;
    fn count_tokens(&self, text: &[u8]) -> Result<usize, Vec<u8>>;
}

/// The two commands and `gufo bench`, where they differ.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Command {
    Text(TextCommand),
    Bench { concurrent: bool },
}

/// Who runs the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Choice {
    Driver,
    Runner,
}

fn seconds(start: Instant) -> Vec<u8> {
    general(start.elapsed().as_secs_f64()).into_bytes()
}

fn refuse(message: &[&[u8]]) {
    error_text(&[&b"Error: "[..], &message.concat(), b"\n"]);
}

/// Opens the model at `path` and prepares who runs it; the exit code after
/// an error message.
pub(crate) fn choose(
    model: &mut impl Model,
    command: Command,
    path: &[u8],
    adapted: bool,
    backend: &[u8],
    prompt: &[u8],
    start: Instant,
) -> Result<Choice, i32> {
    let load_failed = |code| {
        error_text(&[b"[Model Load]: ", &seconds(start), b" s (failed)\n"]);
        Err(code)
    };
    let provider = match model.open() {
        Ok(provider) => provider,
        Err(message) => {
            error_text(&[b"Error loading GGUF model '", path, b"': ", &message, b"\n"]);
            return load_failed(1);
        }
    };
    // Only a driver whose provider says so measures simultaneous requests.
    let refuse_concurrency = |measured: bool| {
        let refused = command == Command::Bench { concurrent: true } && !measured;
        if refused {
            refuse(&[
                &provider.id,
                b" bench supports --concurrency 1 only; use the serving benchmark for concurrent requests",
            ]);
        }
        refused
    };
    let runner = if provider.directory {
        if !provider.known {
            refuse(&[b"no text provider claims model directory '", path, b"'"]);
            return Err(1);
        }
        true
    } else {
        provider.known && provider.has_runner && (!provider.has_driver || adapted)
    };
    if !runner && adapted {
        refuse(&[b"selected provider has no text LoRA runner"]);
        return Err(1);
    }
    if !runner && !(provider.known && provider.has_driver) {
        let name = match command {
            Command::Text(command) => command.name(),
            Command::Bench { .. } => b"benchmark",
        };
        refuse(&[b"unsupported model architecture for ", name]);
        return load_failed(1);
    }
    if refuse_concurrency(!runner && provider.measures_concurrency) {
        return if runner { Err(2) } else { load_failed(2) };
    }
    if let Err((code, message)) = model.prepare(backend, !runner, prompt) {
        refuse(&[&message]);
        let silent = provider.directory || (runner && matches!(command, Command::Bench { .. }));
        return if silent { Err(code) } else { load_failed(code) };
    }
    Ok(if runner { Choice::Runner } else { Choice::Driver })
}

/// Loads the runner of `model` and runs `session` with it and its name; the
/// exit code.
pub(crate) fn with_runner<M: Model>(
    mut model: M,
    path: &[u8],
    start: Instant,
    session: impl FnOnce(&mut M, &[u8]) -> Result<(), Vec<u8>>,
) -> i32 {
    if !model.has_engine() {
        refuse(&[b"this build has no GPU engine"]);
        return 1;
    }
    let ended = match model.load() {
        Ok(id) => {
            error_text(&[b"Model loaded in ", &seconds(start), b" s\n"]);
            session(&mut model, &id)
        }
        Err(Loading::Refused(message)) => {
            error_text(&[b"Error loading model '", path, b"': ", &message, b"\n"]);
            return 1;
        }
        Err(Loading::Failed(message)) => Err(message),
    };
    // The engine ends before the error is printed.
    drop(model);
    match ended {
        Ok(()) => 0,
        Err(message) => {
            error_text(&[b"\nError: ", &message, b"\n"]);
            1
        }
    }
}

/// The checks after the command line was read; the model and the speculative
/// backend.
fn check(
    model: &mut impl Model,
    command: TextCommand,
    request: &Request,
) -> Result<Vec<u8>, Vec<u8>> {
    if request.raw && !request.images.is_empty() {
        return Err(b"--raw cannot be used with --image".to_vec());
    }
    model.create_text(command, request)?;
    let backend = request.draft.backend().to_vec();
    if request.cpu && !matches!(&backend[..], b"" | b"off") {
        return Err(b"speculative decoding requires the ROCm backend; remove --cpu".to_vec());
    }
    request.draft.warn_deprecated();
    let value = |option: &'_ Option<Vec<u8>>| option.clone().unwrap_or_else(|| b"auto".to_vec());
    let think = value(&request.think);
    if !matches!(&think[..], b"on" | b"off" | b"auto") {
        return Err(b"--think must be on, off, or auto".to_vec());
    }
    let effort = value(&request.reasoning_effort);
    if !matches!(
        &effort[..],
        b"auto" | b"minimal" | b"low" | b"medium" | b"high" | b"xhigh" | b"max"
    ) {
        return Err(
            b"--reasoning-effort must be auto, minimal, low, medium, high, xhigh, or max".to_vec()
        );
    }
    if think == b"off" && effort != b"auto" {
        return Err(b"--reasoning-effort cannot be set while --think is off".to_vec());
    }
    if !matches!(&value(&request.preserve_thinking)[..], b"on" | b"off" | b"auto") {
        return Err(b"--preserve-thinking must be on, off, or auto".to_vec());
    }
    Ok(backend)
}

/// The prompt: `--file` before the text of the command line.
fn prompt_text(model: &impl Model, request: &Request) -> Result<Vec<u8>, Vec<u8>> {
    let text = model.native(&request.prompt);
    if request.file.is_empty() {
        return Ok(text);
    }
    let failed = |what: &[u8]| {
        [b"could not ", what, b" prompt file '", &model.native(&request.file), b"'"].concat()
    };
    let mut file = std::fs::File::open(os_string(&request.file)).map_err(|_| failed(b"open"))?;
    let mut content = Vec::new();
    file.read_to_end(&mut content).map_err(|_| failed(b"read"))?;
    if cfg!(windows) {
        content = crt_text_input(content);
    }
    if !text.is_empty() {
        content.push(b'\n');
        content.extend(text);
    }
    Ok(content)
}

/// Runs the command over `model`; the exit code, and whether the usage
/// follows what was printed.
pub(crate) fn run(mut model: impl Model, command: TextCommand, request: &Request) -> (i32, bool) {
    let backend = match check(&mut model, command, request) {
        Ok(backend) => backend,
        Err(message) => {
            refuse(&[&message]);
            return (2, true);
        }
    };
    let mut prompt = Vec::new();
    if command == TextCommand::Prompt {
        prompt = match prompt_text(&model, request) {
            Ok(prompt) => prompt,
            Err(message) => {
                refuse(&[&message]);
                return (1, false);
            }
        };
        if prompt.is_empty() && request.model.is_empty() {
            return (0, true);
        }
    }
    if request.model.is_empty() {
        print_text(&match command {
            TextCommand::Prompt => [
                b"gufo prompt: prompt received: \"",
                &prompt[..],
                b"\"\n(Specify --model <PATH.gguf> to execute local model generation)\n",
            ]
            .concat(),
            TextCommand::Chat => b"gufo chat: interactive conversation mode\n\
                (Specify --model <PATH.gguf> to load model weights)\n"
                .to_vec(),
        });
        return (0, false);
    }
    let start = Instant::now();
    let path = model.native(&request.model);
    let adapted = request.lora.requested();
    let chosen =
        choose(&mut model, Command::Text(command), &path, adapted, &backend, &prompt, start);
    let code = match (chosen, command) {
        (Err(code), _) => code,
        (Ok(Choice::Driver), _) => model.drive(),
        (Ok(Choice::Runner), TextCommand::Prompt) => {
            with_runner(model, &path, start, |model, _| answer(model, request, &prompt))
        }
        (Ok(Choice::Runner), TextCommand::Chat) => with_runner(model, &path, start, |model, _| {
            converse(model, request, &mut std::io::stdin().lock())
        }),
    };
    (code, false)
}

fn print_stats(answer: &Answer) {
    let rate = |rate: Option<f64>| general(rate.unwrap_or(0.0));
    let mut text = format!(
        "\n[{} prompt tokens, {} generated; prefill {} tok/s, decode {} tok/s]\n",
        answer.prompt_tokens,
        answer.completion_tokens,
        rate(answer.prefill_rate(answer.prompt_tokens)),
        rate(answer.decode_rate()),
    );
    if answer.draft_rounds > 0 {
        text += &format!(
            "[Speculative]: cycles={} drafted={} accepted={} lookup_proposed={} lookup_accepted={}\n",
            answer.draft_rounds,
            answer.draft_tokens,
            answer.draft_accepted_tokens,
            answer.lookup_tokens,
            answer.lookup_accepted_tokens,
        );
    }
    error_text(&[text.as_bytes()]);
}

fn system_message(model: &mut impl Model, request: &Request) -> Result<(), Vec<u8>> {
    if request.system.is_empty() {
        return Ok(());
    }
    let system = model.native(&request.system);
    model.message(Role::System, &system, b"", false)
}

/// Prints the answer to one prompt.
fn answer(model: &mut impl Model, request: &Request, prompt: &[u8]) -> Result<(), Vec<u8>> {
    let answer = if request.raw {
        model.complete(prompt, &mut print_text)?
    } else {
        system_message(model, request)?;
        model.message(Role::User, prompt, b"", true)?;
        model.chat(false, &mut print_text)?
    };
    print_text(b"\n");
    if request.verbose {
        print_stats(&answer);
    }
    Ok(())
}

/// The conversation: reads a turn from each line of `input` until its end,
/// `/exit` or `/quit` and prints the answers.
fn converse(
    model: &mut impl Model,
    request: &Request,
    input: &mut dyn BufRead,
) -> Result<(), Vec<u8>> {
    system_message(model, request)?;
    let (mut first, mut more) = (true, true);
    loop {
        print_text(b"\n> ");
        let mut line = Vec::new();
        // A read error ends the input.
        if !more || !input.read_until(b'\n', &mut line).is_ok_and(|read| read > 0) {
            return Ok(());
        }
        // Ctrl-D ends the input of a terminal also after an unfinished line.
        let finished = line.last() == Some(&b'\n');
        more = normalize_line(&mut line, cfg!(windows)) && finished;
        if matches!(&line[..], b"/exit" | b"/quit") {
            return Ok(());
        }
        if line.is_empty() {
            continue;
        }
        model.message(Role::User, &line, b"", first)?;
        first = false;
        let answer = model.chat(true, &mut print_text)?;
        let (thought, content) = split_reasoning(&answer);
        model.message(Role::Assistant, content, thought, false)?;
        print_text(b"\n");
        if request.verbose {
            print_stats(&answer);
        }
    }
}

fn find(text: &[u8], mark: &[u8]) -> Option<usize> {
    (!mark.is_empty()).then(|| text.windows(mark.len()).position(|part| part == mark)).flatten()
}

fn find_last(text: &[u8], mark: &[u8]) -> Option<usize> {
    (!mark.is_empty()).then(|| text.windows(mark.len()).rposition(|part| part == mark)).flatten()
}

/// Splits `<open>reasoning<close>answer` with the request's own delimiters,
/// as the server's parsers do.
fn split_reasoning(answer: &Answer) -> (&[u8], &[u8]) {
    let text = &answer.text[..];
    let Some(close) = find_last(text, &answer.reasoning_close) else {
        return (b"", text);
    };
    let begin = match find(text, &answer.reasoning_open) {
        Some(open) if open <= close => open + answer.reasoning_open.len(),
        _ => 0,
    };
    let content = &text[close + answer.reasoning_close.len()..];
    let blank = content.iter().take_while(|byte| b" \t\r\n".contains(byte)).count();
    (&text[begin.min(close)..close], &content[blank..])
}

#[cfg(test)]
#[path = "text_run_tests.rs"]
pub(crate) mod tests;
