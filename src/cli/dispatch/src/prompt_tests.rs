use super::*;

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn parse_args(command: TextCommand, args: &[&str]) -> CommandLine<Request> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    let declared = [Declared {
        name: b"--fixture-flag".to_vec(),
        boolean: true,
        hint: Vec::new(),
        description: b"A switch (test)".to_vec(),
    }];
    parse(command, &args, &declared, &float)
}

fn request(args: &[&str]) -> Request {
    match parse_args(TextCommand::Prompt, args) {
        CommandLine::Run(request) => request,
        other => panic!("{args:?}: {other:?}"),
    }
}

/// The first line of clap's message, after `error: `.
fn rejection(command: TextCommand, args: &[&str]) -> String {
    match parse_args(command, args) {
        CommandLine::Error(message) => {
            let text = String::from_utf8(message).unwrap();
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
    assert_eq!(request.model, b"m.gguf");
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
    starts(&["-t", "x"], "invalid value 'x' for '--temperature <T>': not a number");
    starts(&["--image", ""], "--image requires a file path");
    starts(&["--raw=1"], "unexpected value '1' for '--raw'");
    starts(&["--context", "4294967296"], "invalid value '4294967296' for '--context <N>'");
    starts(&["--draft-tokens", "4294967296"], "invalid value '4294967296' for '--draft-tokens");
    starts(
        &["--speculative=eagle"],
        "Unknown speculative backend 'eagle' for --speculative (must be 'none', 'off', 'mtp', \
         'dflash2', or 'dspark')",
    );
    starts(&["--chat-template", "qwen"], "unexpected argument '--chat-template' found");
    starts(&["--reasoning-budget", "1"], "unexpected argument '--reasoning-budget' found");
    // `chat` has no prompt options and takes no positionals.
    assert!(rejection(TextCommand::Chat, &["hi"]).starts_with("unexpected argument 'hi' found"));
    assert!(rejection(TextCommand::Chat, &["--raw"]).starts_with("unexpected argument '--raw'"));
    assert!(
        rejection(TextCommand::Chat, &["-x", "--help"]).starts_with("unexpected argument '-x'")
    );
    assert_eq!(parse_args(TextCommand::Chat, &["--help", "-x"]), CommandLine::Help);
}

#[test]
fn help_lists_groups_in_registration_order() {
    let text = String::from_utf8(help(TextCommand::Prompt, &[])).unwrap();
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
    let chat = String::from_utf8(help(TextCommand::Chat, &[])).unwrap();
    assert!(
        chat.starts_with("Interactive conversation.\n\nUsage: gufo chat [OPTIONS]\n\n"),
        "{chat}"
    );
    assert!(!chat.contains("--raw") && !chat.contains("--prompt"));
}
