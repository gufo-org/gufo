//! `gufo prompt` and `gufo chat`: the command line; `run` checks and runs
//! the parsed values.

use crate::dispatch::{Host, print};
use crate::options::command::{self, Bytes, Refused, given, path, text};
use crate::options::draft::Draft;
use crate::options::lora::Lora;
use crate::options::provider::{Declared, provider_tokens};
use crate::options::sampling::Sampling;
use crate::options::values::{bytes, string, texts, unsigned};
use clap::ArgMatches;
use gufo_program_model::{GufoCliBytes, GufoCliTextRequest};

/// Which of the two commands; `chat` has no prompt options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextCommand {
    Prompt,
    Chat,
}

impl TextCommand {
    /// The command name, as providers declare options for it.
    pub(crate) fn name(self) -> &'static [u8] {
        match self {
            Self::Prompt => b"prompt",
            Self::Chat => b"chat",
        }
    }
}

/// The parsed command line; `None` keeps the default. `gufo chat` takes all
/// but `PROMPT_ONLY`.
#[derive(Debug, Clone, Default, PartialEq, clap::Parser)]
#[command(name = "gufo prompt", about = "Execute one prompt request and exit.")]
pub(crate) struct Request {
    // Before the groups, whose heading would cover it.
    /// Prompt words, joined to --prompt with spaces
    #[arg(value_name = "PROMPT", value_parser = text())]
    pub words: Vec<Bytes>,
    /// Model ID, or path to a GGUF model file
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Prefix image inputs with Picture N: in the chat template
    #[arg(long, help_heading = "Prompt")]
    pub add_vision_id: bool,
    /// Qwen BF16 vision sidecar (auto-discovered beside model)
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Context tokens per session (default: 0 = model native context)
    #[arg(short = 'c', long = "context", value_name = "N", help_heading = "Model")]
    pub max_context: Option<u32>,
    /// PNG/JPEG attached before text in the first user turn; repeat for multiple images
    #[arg(long = "image", value_name = "PATH", value_parser = path(), help_heading = "Prompt")]
    pub images: Vec<Bytes>,
    /// Direct input prompt text
    #[arg(short, long, value_name = "TEXT", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Prompt")]
    pub prompt: Bytes,
    /// File path to read input prompt text from
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Prompt")]
    pub file: Option<Bytes>,
    /// Optional system role instructions prepended to the prompt
    #[arg(long, value_name = "PROMPT", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Prompt")]
    pub system: Bytes,
    /// Maximum tokens to generate (default: 128)
    #[arg(short = 'n', long, value_name = "N", help_heading = "Sampling")]
    pub max_tokens: Option<u64>,
    #[command(flatten)]
    pub sampling: Sampling,
    /// Reasoning mode: on, off, or auto (default: model)
    #[arg(long, value_name = "MODE", value_parser = text(), help_heading = "Reasoning")]
    pub think: Option<Bytes>,
    /// Reasoning effort budget selector (default: auto)
    #[arg(long, value_name = "auto|minimal|low|medium|high|xhigh|max", value_parser = text())]
    #[arg(help_heading = "Reasoning")]
    pub reasoning_effort: Option<Bytes>,
    /// Preserve thinking trace tokens across turns (default: auto)
    #[arg(long, value_name = "auto|off|on", value_parser = text(), help_heading = "Reasoning")]
    pub preserve_thinking: Option<Bytes>,
    /// Disable chat template framing and pass raw tokens
    #[arg(long, help_heading = "Prompt")]
    pub raw: bool,
    /// Suppress echoing the prompt before generated response
    #[arg(long, help_heading = "Prompt")]
    pub no_display_prompt: bool,
    #[command(flatten)]
    pub draft: Draft,
    /// Enable verbose diagnostic output
    #[arg(short, long, help_heading = "General")]
    pub verbose: bool,
    /// Force CPU execution even when GPU is available
    #[arg(long, help_heading = "Execution")]
    pub cpu: bool,
    #[command(flatten)]
    pub lora: Lora,
    #[arg(skip)]
    pub provider_options: Vec<Bytes>,
}

/// The IDs of the arguments `gufo chat` does not take.
const PROMPT_ONLY: &[&str] = &["prompt", "file", "raw", "no_display_prompt", "words"];

impl Request {
    /// Calls `run` with the C mirror of the request, valid for the call.
    pub(crate) fn with_ffi<R>(&self, run: impl FnOnce(&GufoCliTextRequest) -> R) -> R {
        let images = texts(&self.images);
        let (lora, _files) = self.lora.ffi();
        let options = texts(&self.provider_options);
        run(&GufoCliTextRequest {
            lora,
            model: bytes(&self.model),
            max_context: unsigned(self.max_context.map(u64::from)),
            mmproj: bytes(&self.mmproj),
            images: images.as_ptr(),
            image_count: images.len(),
            add_vision_id: self.add_vision_id,
            prompt: GufoCliBytes::new(&self.prompt),
            file: bytes(&self.file),
            system: GufoCliBytes::new(&self.system),
            max_tokens: unsigned(self.max_tokens),
            sampling: self.sampling.ffi(),
            think: string(&self.think),
            reasoning_effort: string(&self.reasoning_effort),
            preserve_thinking: string(&self.preserve_thinking),
            raw: self.raw,
            no_display_prompt: self.no_display_prompt,
            draft: self.draft.ffi(),
            verbose: self.verbose,
            cpu: self.cpu,
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        })
    }
}

impl Request {
    /// Joins the words after `--prompt` to it: the option sets the text, so
    /// it drops the words before it.
    fn join_words(&mut self, matches: &ArgMatches) {
        let start = given(matches, "prompt").then(|| matches.index_of("prompt")).flatten();
        let indices = matches.indices_of("words").into_iter().flatten();
        for (word, index) in self.words.drain(..).zip(indices) {
            if start.is_none_or(|start| index > start) {
                command::join(&mut self.prompt, &word);
            }
        }
    }

    /// Checks what does not go together.
    fn check(&self, matches: &ArgMatches) -> Result<(), Bytes> {
        if self.lora.requested() && self.model.is_none() {
            return Err(b"text adapter options require --model".to_vec());
        }
        if self.raw {
            let reason = " requires chat framing with text LoRA";
            self.lora.reject(matches, &["--system", "--think"], reason)?;
        }
        if self.lora.requested() && !self.images.is_empty() {
            let message = b"--image is unsupported with text LoRA in the shared runner";
            return Err(message.to_vec());
        }
        self.lora.reject(
            matches,
            &["--add-vision-id", "--cpu", "--reasoning-effort", "--preserve-thinking"],
            " is unsupported with text LoRA in the shared runner",
        )
    }
}

pub(crate) fn command(command: TextCommand, declared: &[Declared]) -> clap::Command {
    match command {
        TextCommand::Prompt => command::command::<Request>(declared),
        TextCommand::Chat => command::command_without::<Request>(declared, PROMPT_ONLY)
            .name("gufo chat")
            .bin_name("gufo chat")
            .about("Interactive conversation."),
    }
}

/// Reads `args` (after the command name) with the options providers declare
/// for `command`.
pub(crate) fn parse(
    command: TextCommand,
    args: &[&[u8]],
    declared: &[Declared],
) -> Result<Request, Refused> {
    let line = self::command(command, declared);
    let (mut request, matches) = command::parse::<Request>(line, args)?;
    request.lora.order(&matches);
    request.join_words(&matches);
    request.check(&matches).map_err(Refused::Reason)?;
    request.provider_options = provider_tokens(&matches, declared);
    Ok(request)
}

/// Runs `gufo prompt` or `gufo chat` with the arguments after its name.
pub(crate) fn run(host: &impl Host, command: TextCommand, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let declared = host.provider_options(&registry, command.name());
    let code = match parse(command, args, &declared) {
        Err(refused) => refused.print(self::command(command, &declared)),
        Ok(request) => {
            let (code, print_usage) = host.prompt(&registry, command, &request);
            if print_usage {
                print(&command::help(self::command(command, &declared)));
            }
            code
        }
    };
    host.close_registry(registry);
    code
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
