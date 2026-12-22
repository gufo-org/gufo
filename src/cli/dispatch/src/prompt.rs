//! `gufo prompt` and `gufo chat`: the command line of the C++ commands it
//! replaces (src/cli/prompt/prompt.cpp at gufo-org/gufo#1587);
//! src/cli/prompt checks and runs the parsed values.

use crate::abi::GufoCliBytes;
use crate::dispatch::{Host, error, print, usage_error};
use crate::draft::{Draft, DraftOptions, GufoCliDraft, Wording};
use crate::lora::{GufoCliLora, Lora, LoraOptions};
use crate::parser::{Kind, Parsed, Parser, Value};
use crate::provider::{Declared, ProviderOptions};
use crate::sampling::{GufoCliSampling, Sampling, SamplingOptions};
use crate::values::{GufoCliString, GufoCliUnsigned, string, texts, unsigned};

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

/// The parsed command line (`TextCommandLine`). Options left unset keep the
/// C++ defaults.
#[repr(C)]
pub struct GufoCliTextRequest {
    pub model: GufoCliBytes,
    pub max_context: GufoCliUnsigned,
    pub lora: GufoCliLora,
    pub mmproj: GufoCliBytes,
    pub images: *const GufoCliBytes,
    pub image_count: usize,
    pub add_vision_id: bool,
    /// `--prompt` and the positionals, joined in argument order.
    pub prompt: GufoCliBytes,
    pub file: GufoCliBytes,
    pub system: GufoCliBytes,
    pub max_tokens: GufoCliUnsigned,
    pub sampling: GufoCliSampling,
    /// `--think`.
    pub think: GufoCliString,
    pub reasoning_effort: GufoCliString,
    pub preserve_thinking: GufoCliString,
    /// `--raw`: no chat template.
    pub raw: bool,
    pub no_display_prompt: bool,
    pub draft: GufoCliDraft,
    pub verbose: bool,
    pub cpu: bool,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

/// The parsed command line; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub max_context: Option<u64>,
    pub lora: Lora,
    pub mmproj: Vec<u8>,
    pub images: Vec<Vec<u8>>,
    pub add_vision_id: bool,
    pub prompt: Vec<u8>,
    pub file: Vec<u8>,
    pub system: Vec<u8>,
    pub max_tokens: Option<u64>,
    pub sampling: Sampling,
    pub think: Option<Vec<u8>>,
    pub reasoning_effort: Option<Vec<u8>>,
    pub preserve_thinking: Option<Vec<u8>>,
    pub raw: bool,
    pub no_display_prompt: bool,
    pub draft: Draft,
    pub verbose: bool,
    pub cpu: bool,
    pub provider_options: Vec<Vec<u8>>,
}

impl Request {
    /// Calls `run` with the C mirror of the request, valid for the call.
    pub(crate) fn with_ffi<R>(&self, run: impl FnOnce(&GufoCliTextRequest) -> R) -> R {
        let images = texts(&self.images);
        let (lora, _files) = self.lora.ffi();
        let options = texts(&self.provider_options);
        let bytes = |value: &Vec<u8>| GufoCliBytes::new(value);
        run(&GufoCliTextRequest {
            lora,
            model: bytes(&self.model),
            max_context: unsigned(self.max_context),
            mmproj: bytes(&self.mmproj),
            images: images.as_ptr(),
            image_count: images.len(),
            add_vision_id: self.add_vision_id,
            prompt: bytes(&self.prompt),
            file: bytes(&self.file),
            system: bytes(&self.system),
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

/// What reading a command line gave: the request, a help request or the
/// parse error.
#[derive(Debug, PartialEq)]
pub(crate) enum CommandLine<R> {
    Run(R),
    Help,
    Error(Vec<u8>),
}

/// The options of one command, in the C++ registration order.
struct Options {
    parser: Parser,
    provider: ProviderOptions,
    model: usize,
    context: usize,
    lora: LoraOptions,
    add_vision_id: usize,
    mmproj: usize,
    image: usize,
    /// `prompt` only: `--prompt`, `--file`, `--raw`, `--no-display-prompt`.
    prompt: Option<[usize; 4]>,
    system: usize,
    max_tokens: usize,
    sampling: SamplingOptions,
    think: usize,
    reasoning_effort: usize,
    preserve_thinking: usize,
    draft: DraftOptions,
    verbose: usize,
    cpu: usize,
}

fn options(command: TextCommand, declared: &[Declared]) -> Options {
    let prompt = command == TextCommand::Prompt;
    let mut parser = match command {
        TextCommand::Prompt => Parser::new(b"gufo prompt", b"Execute one prompt request and exit."),
        TextCommand::Chat => Parser::new(b"gufo chat", b"Interactive conversation."),
    };
    let mut add = |short: &[u8], long: &[u8], hint: &[u8], help: &[u8], group: &[u8], kind| {
        parser.add(short, long, hint, help, group, kind)
    };
    let model = add(
        b"-m",
        b"--model",
        b"PATH",
        b"Model ID, or path to a GGUF model file",
        b"Model",
        Kind::Bytes,
    );
    let add_vision_id = add(
        b"",
        b"--add-vision-id",
        b"",
        b"Prefix image inputs with Picture N: in the chat template",
        b"Prompt",
        Kind::Flag,
    );
    let mmproj = add(
        b"",
        b"--mmproj",
        b"PATH",
        b"Qwen BF16 vision sidecar (auto-discovered beside model)",
        b"Model",
        Kind::Bytes,
    );
    let context = add(
        b"-c",
        b"--context",
        b"N",
        b"Context tokens per session (default: 0 = model native context)",
        b"Model",
        Kind::Unsigned32,
    );
    let image = add(
        b"",
        b"--image",
        b"PATH",
        b"PNG/JPEG attached before text in the first user turn; repeat for multiple images",
        b"Prompt",
        Kind::Custom,
    );
    let text = prompt.then(|| {
        [
            add(b"-p", b"--prompt", b"TEXT", b"Direct input prompt text", b"Prompt", Kind::Bytes),
            add(
                b"-f",
                b"--file",
                b"PATH",
                b"File path to read input prompt text from",
                b"Prompt",
                Kind::Bytes,
            ),
        ]
    });
    let system = add(
        b"",
        b"--system",
        b"PROMPT",
        b"Optional system role instructions prepended to the prompt",
        b"Prompt",
        Kind::Bytes,
    );
    let max_tokens = add(
        b"-n",
        b"--max-tokens",
        b"N",
        b"Maximum tokens to generate (default: 128)",
        b"Sampling",
        Kind::Unsigned,
    );
    let sampling = SamplingOptions::register(&mut add, b"Sampling", true, true);
    let think = add(
        b"",
        b"--think",
        b"MODE",
        b"Reasoning mode: on, off, or auto (default: model)",
        b"Reasoning",
        Kind::Bytes,
    );
    let reasoning_effort = add(
        b"",
        b"--reasoning-effort",
        b"auto|minimal|low|medium|high|xhigh|max",
        b"Reasoning effort budget selector (default: auto)",
        b"Reasoning",
        Kind::Bytes,
    );
    let preserve_thinking = add(
        b"",
        b"--preserve-thinking",
        b"auto|off|on",
        b"Preserve thinking trace tokens across turns (default: auto)",
        b"Reasoning",
        Kind::Bytes,
    );
    let flags = prompt.then(|| {
        [
            add(
                b"",
                b"--raw",
                b"",
                b"Disable chat template framing and pass raw tokens",
                b"Prompt",
                Kind::Flag,
            ),
            add(
                b"",
                b"--no-display-prompt",
                b"",
                b"Suppress echoing the prompt before generated response",
                b"Prompt",
                Kind::Flag,
            ),
        ]
    });
    let draft = DraftOptions::register(&mut add, Wording::Prompt);
    let verbose =
        add(b"-v", b"--verbose", b"", b"Enable verbose diagnostic output", b"General", Kind::Flag);
    let cpu = add(
        b"",
        b"--cpu",
        b"",
        b"Force CPU execution even when GPU is available",
        b"Execution",
        Kind::Flag,
    );
    let lora = LoraOptions::register(&mut add);
    if prompt {
        parser.positionals(b"PROMPT", b"Prompt words, joined to --prompt with spaces");
    }
    let provider = ProviderOptions::register(&mut parser, declared);
    Options {
        parser,
        provider,
        model,
        context,
        lora,
        add_vision_id,
        mmproj,
        image,
        prompt: text
            .zip(flags)
            .map(|([prompt, file], [raw, display])| [prompt, file, raw, display]),
        system,
        max_tokens,
        sampling,
        think,
        reasoning_effort,
        preserve_thinking,
        draft,
        verbose,
        cpu,
    }
}

impl Options {
    fn request(&self, parsed: &Parsed, lora: Lora) -> Request {
        let bytes = |index| parsed.bytes(index).unwrap_or_default();
        let images = parsed
            .values
            .iter()
            .filter(|(index, _)| *index == self.image)
            .filter_map(|(_, value)| match value {
                Value::Bytes(path) => Some(path.clone()),
                _ => None,
            })
            .collect();
        let [prompt, file, raw, display] = match self.prompt {
            Some([prompt, file, raw, display]) => {
                [Some(prompt), Some(file), Some(raw), Some(display)]
            }
            None => [None; 4],
        };
        let flag = |index: Option<usize>| index.is_some_and(|index| parsed.flag(index));
        Request {
            lora,
            model: bytes(self.model),
            max_context: parsed.unsigned(self.context),
            mmproj: bytes(self.mmproj),
            images,
            add_vision_id: parsed.flag(self.add_vision_id),
            prompt: prompt.map(|index| parsed.joined_into(index)).unwrap_or_default(),
            file: file.map(bytes).unwrap_or_default(),
            system: bytes(self.system),
            max_tokens: parsed.unsigned(self.max_tokens),
            sampling: self.sampling.values(parsed),
            think: parsed.bytes(self.think),
            reasoning_effort: parsed.bytes(self.reasoning_effort),
            preserve_thinking: parsed.bytes(self.preserve_thinking),
            raw: flag(raw),
            no_display_prompt: flag(display),
            draft: self.draft.values(parsed),
            verbose: parsed.flag(self.verbose),
            cpu: parsed.flag(self.cpu),
            provider_options: self.provider.tokens(parsed),
        }
    }
}

/// Reads `args` (after the command name) with the options providers declare
/// for `command`. `float` reads a `float` as `std::stof` does.
pub(crate) fn parse(
    command: TextCommand,
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> CommandLine<Request> {
    let mut lora = Lora::default();
    let options = options(command, declared);
    let image = options.image;
    let parsed = options.parser.parse_with(args, float, &mut |index, name, value| {
        options.lora.read(&mut lora, index, name, value)?;
        if let Some(result) = options.draft.check(index, name, value) {
            return result;
        }
        if index == image && value.is_empty() {
            return Err(b"--image requires a file path".to_vec());
        }
        Ok(())
    });
    match parsed {
        Err(message) => CommandLine::Error(message),
        Ok(parsed) => {
            let lora = options.lora.finish(&parsed, lora);
            if lora.requested() && parsed.bytes(options.model).unwrap_or_default().is_empty() {
                return CommandLine::Error(b"text adapter options require --model".to_vec());
            }
            if options.prompt.is_some_and(|p| parsed.flag(p[2]))
                && let Err(message) = lora.reject(
                    &options.parser,
                    &parsed,
                    &[b"--system", b"--think"],
                    b" requires chat framing with text LoRA",
                )
            {
                return CommandLine::Error(message);
            }
            if let Err(message) = lora.reject(
                &options.parser,
                &parsed,
                &[
                    b"--image",
                    b"--add-vision-id",
                    b"--cpu",
                    b"--reasoning-effort",
                    b"--preserve-thinking",
                ],
                b" is unsupported with text LoRA in the shared runner",
            ) {
                return CommandLine::Error(message);
            }
            if parsed.help {
                return CommandLine::Help;
            }
            CommandLine::Run(options.request(&parsed, lora))
        }
    }
}

/// The help of `command` with the options providers declare for it.
pub(crate) fn help(command: TextCommand, declared: &[Declared]) -> Vec<u8> {
    options(command, declared).parser.help()
}

/// `PrintPromptHelp`/`PrintChatHelp`: built over a registry of its own, as
/// before.
fn print_help(host: &impl Host, command: TextCommand) {
    let registry = host.open_registry();
    print(&help(command, &host.provider_options(&registry, command.name())));
    host.close_registry(registry);
}

/// Runs `gufo prompt` or `gufo chat` with the arguments after its name.
pub(crate) fn run(host: &impl Host, command: TextCommand, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let declared = host.provider_options(&registry, command.name());
    let code = match parse(command, args, &declared, &|text| host.parse_float(text)) {
        CommandLine::Error(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        CommandLine::Error(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            print_help(host, command);
            2
        }
        CommandLine::Help => {
            print_help(host, command);
            0
        }
        CommandLine::Run(request) => {
            let (code, print_usage) = host.prompt(&registry, command, &request);
            if print_usage {
                print_help(host, command);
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
