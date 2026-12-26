use super::*;

fn parse_args(command: TextCommand, args: &[&str]) -> Result<Request, Refused> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    let declared = [Declared {
        name: b"--fixture-flag".to_vec(),
        boolean: true,
        hint: Vec::new(),
        description: b"A switch (test)".to_vec(),
    }];
    parse(command, &args, &declared)
}

fn request(args: &[&str]) -> Request {
    parse_args(TextCommand::Prompt, args).unwrap()
}

/// The first line of clap's message, after `error: `.
fn rejection(command: TextCommand, args: &[&str]) -> String {
    match parse_args(command, args) {
        Err(Refused::Usage(error)) => {
            let text = error.to_string();
            text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
        }
        other => panic!("{args:?}: {other:?}"),
    }
}

#[test]
fn defaults_stay_unset() {
    let request = request(&["Hello", "world"]);
    assert_eq!(request.prompt, b"Hello world");
    assert_eq!(request.max_tokens, None);
    assert_eq!(request.max_context, None);
    assert_eq!(request.sampling, Sampling::default());
    assert_eq!((request.raw, request.no_display_prompt, request.verbose), (false, false, false));
    assert_eq!(request.draft, Draft::default());
}

#[test]
fn prompt_text_joins_options_and_positionals_in_order() {
    assert_eq!(request(&["a", "-p", "b", "c"]).prompt, b"b c");
    assert_eq!(request(&["-p", "b", "a"]).prompt, b"b a");
    assert_eq!(request(&["a", "--prompt=", "c"]).prompt, b"c");
    assert_eq!(request(&["a", "b", "-p", "x"]).prompt, b"x");
}

#[test]
fn reads_values() {
    let request = request(&[
        "--model",
        "m.gguf",
        "-c",
        "8192",
        "-n",
        "256",
        "-t",
        "0.7",
        "--top-k=50",
        "-s",
        "-1",
        "--raw",
        "--no-display-prompt",
        "--image",
        "a.png",
        "--image=b.jpg",
        "--add-vision-id",
        "--speculative",
        "off",
        "--draft-tokens",
        "3",
        "--draft-policy",
        "x",
        "--fixture-flag",
        "--cpu",
        "-v",
    ]);
    assert_eq!(request.model.as_deref(), Some(&b"m.gguf"[..]));
    assert_eq!(request.max_context, Some(8192));
    assert_eq!(request.max_tokens, Some(256));
    assert_eq!(request.sampling.temperature, Some(0.7));
    assert_eq!((request.sampling.top_k, request.sampling.seed), (Some(50), Some(-1)));
    assert!(request.raw && request.no_display_prompt && request.add_vision_id);
    assert_eq!(request.images, [b"a.png".to_vec(), b"b.jpg".to_vec()]);
    assert_eq!(request.draft.speculative, Some(Vec::new()));
    assert_eq!(request.draft.draft_tokens, Some(3));
    assert_eq!(request.draft.draft_policy, Some(b"x".to_vec()));
    assert_eq!(request.provider_options, [b"--fixture-flag".to_vec()]);
    assert!(request.cpu && request.verbose);
}

#[test]
fn rejects_bad_command_lines() {
    let prompt = TextCommand::Prompt;
    let starts = |args: &[&str], text: &str| {
        let rejection = rejection(prompt, args);
        assert!(rejection.starts_with(text), "{args:?}: {rejection}");
    };
    starts(&["--model"], "a value is required for '--model <PATH>'");
    starts(&["-n", "x"], "invalid value 'x' for '");
    starts(&["-t", "x"], "invalid value 'x' for '--temperature <T>': invalid float literal");
    starts(&["--image", ""], "a value is required for '--image <PATH>'");
    starts(&["--mmproj="], "a value is required for '--mmproj <PATH>'");
    starts(&["-n", "1", "-n", "2"], "the argument '--max-tokens <N>' cannot be used multiple");
    starts(&["--system", "- be brief"], "unexpected argument '- ' found");
    starts(&["--raw=1"], "unexpected value '1' for '--raw'");
    starts(&["--context", "4294967296"], "invalid value '4294967296' for '--context <N>'");
    starts(&["--draft-tokens", "4294967296"], "invalid value '4294967296' for '--draft-tokens");
    starts(&["--speculative=eagle"], "invalid value 'eagle' for '--speculative <off|none|");
    starts(&["--chat-template", "qwen"], "unexpected argument '--chat-template' found");
    starts(&["--reasoning-budget", "1"], "unexpected argument '--reasoning-budget' found");
    // `chat` has no prompt options and takes no positionals.
    assert!(rejection(TextCommand::Chat, &["hi"]).starts_with("unexpected argument 'hi' found"));
    assert!(rejection(TextCommand::Chat, &["--raw"]).starts_with("unexpected argument '--raw'"));
    assert!(
        rejection(TextCommand::Chat, &["-x", "--help"]).starts_with("unexpected argument '-x'")
    );
    let help = parse_args(TextCommand::Chat, &["--help", "-x"]).unwrap_err();
    assert!(matches!(help, Refused::Usage(error) if !error.use_stderr()));
}

fn help(command: TextCommand) -> String {
    String::from_utf8(command::help(self::command(command, &[]))).unwrap()
}

#[test]
fn help_lists_groups_in_registration_order() {
    let text = help(TextCommand::Prompt);
    assert!(
        text.starts_with(
            "Execute one prompt request and exit.\n\nUsage: gufo prompt [OPTIONS] [PROMPT]...\n\n\
             Arguments:\n  [PROMPT]...  Prompt words, joined to --prompt with spaces\n\nModel:\n  \
             -m, --model <PATH>"
        ),
        "{text}"
    );
    let order =
        ["Model:", "Prompt:", "Sampling:", "Reasoning:", "Speculative:", "Execution:", "General:"];
    let positions: Vec<_> = order.iter().map(|group| text.find(group).unwrap()).collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
    assert!(
        text.contains("-t, --temperature <T>")
            && text.contains("Randomness scale; 0 selects greedy")
    );
    let chat = help(TextCommand::Chat);
    assert!(
        chat.starts_with("Interactive conversation.\n\nUsage: gufo chat [OPTIONS]\n\n"),
        "{chat}"
    );
    assert!(!chat.contains("--raw") && !chat.contains("--prompt"));
}

#[test]
fn text_adapters_need_a_model_and_refuse_some_options() {
    let reason = |args: &[&str]| match parse_args(TextCommand::Prompt, args) {
        Err(Refused::Reason(message)) => String::from_utf8(message).unwrap(),
        other => panic!("{args:?}: {other:?}"),
    };
    assert_eq!(reason(&["--lora", "a"]), "text adapter options require --model");
    let unsupported = " is unsupported with text LoRA in the shared runner";
    for option in ["--image=a", "--add-vision-id", "--cpu", "--reasoning-effort=low"] {
        let name = option.split('=').next().unwrap();
        assert_eq!(reason(&["-m", "m", "--lora", "a", option]), format!("{name}{unsupported}"));
    }
    let framing = " requires chat framing with text LoRA";
    for option in ["--system=", "--think=on"] {
        let name = option.split('=').next().unwrap();
        assert_eq!(
            reason(&["-m", "m", "--lora", "a", "--raw", option]),
            format!("{name}{framing}")
        );
    }
    assert!(parse_args(TextCommand::Prompt, &["-m", "m", "--lora", "a", "--system=x"]).is_ok());
}

#[test]
#[allow(unsafe_code)]
fn text_adapters_keep_the_order_of_the_command_line() {
    let request = request(&[
        "-m",
        "m",
        "--steering-addition=d:-1",
        "--lora-scaled",
        "a:0.5,b:2",
        "--lora=c",
        "--steering-ablation",
        "e:1",
        "--lora",
        "\"f,g\"",
    ]);
    let (_, files) = request.lora.ffi();
    let files: Vec<_> = files
        .iter()
        // SAFETY: the paths live in `request`.
        .map(|file| (unsafe { file.path.get() }.unwrap(), file.scale, file.kind))
        .collect();
    let expected: [(&[u8], f32, u8); 6] = [
        (b"d", -1.0, 2),
        (b"a", 0.5, 0),
        (b"b", 2.0, 0),
        (b"c", 1.0, 0),
        (b"e", 1.0, 1),
        (b"f,g", 1.0, 0),
    ];
    assert_eq!(files, expected);
    let scale = rejection(TextCommand::Prompt, &["--lora-scaled", "a:1e39"]);
    assert!(scale.ends_with("scale must be a representable finite float32"), "{scale}");
}
