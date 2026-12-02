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

fn rejection(command: TextCommand, args: &[&str]) -> String {
    match parse_args(command, args) {
        CommandLine::Error(message) => String::from_utf8(message).unwrap(),
        other => panic!("{args:?}: {other:?}"),
    }
}

#[test]
fn defaults_stay_unset() {
    let request = request(&["Hello", "world"]);
    assert_eq!(request.prompt, b"Hello world");
    assert_eq!(request.max_tokens, None);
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
fn rejects_as_arg_parser_did() {
    let prompt = TextCommand::Prompt;
    assert_eq!(rejection(prompt, &["--model"]), "Missing argument for --model");
    assert_eq!(rejection(prompt, &["-n", "x"]), "Invalid integer for -n: x");
    assert_eq!(rejection(prompt, &["-t", "x"]), "Invalid float for -t: x");
    assert_eq!(rejection(prompt, &["--image", ""]), "--image requires a file path");
    assert_eq!(rejection(prompt, &["--raw=1"]), "Option --raw does not take a value");
    assert_eq!(
        rejection(prompt, &["--draft-tokens", "4294967296"]),
        "Invalid integer for --draft-tokens: 4294967296"
    );
    assert_eq!(
        rejection(prompt, &["--speculative=eagle"]),
        "Unknown speculative backend 'eagle' for --speculative (must be 'none', 'off', 'mtp', \
         'dflash2', or 'dspark')"
    );
    assert_eq!(rejection(prompt, &["--chat-template", "qwen"]), "Unknown option: --chat-template");
    assert_eq!(
        rejection(prompt, &["--reasoning-budget", "1"]),
        "Unknown option: --reasoning-budget"
    );
    // `chat` has no prompt options and takes no positionals.
    assert_eq!(rejection(TextCommand::Chat, &["hi"]), "Unexpected argument: hi");
    assert_eq!(rejection(TextCommand::Chat, &["--raw"]), "Unknown option: --raw");
    assert_eq!(
        parse_args(TextCommand::Chat, &["-x", "--help"]),
        CommandLine::Error(b"Unknown option: -x".to_vec())
    );
    assert_eq!(parse_args(TextCommand::Chat, &["--help", "-x"]), CommandLine::Help);
}

#[test]
fn help_lists_groups_in_registration_order() {
    let text = String::from_utf8(help(TextCommand::Prompt, &[])).unwrap();
    assert!(text.starts_with(
        "Usage: gufo prompt [OPTIONS] [ARGS...]\n\nExecute one prompt request and exit.\n\nModel:\n  \
         -m, --model <PATH>"
    ));
    let order =
        ["Model:", "Prompt:", "Sampling:", "Reasoning:", "Speculative:", "Execution:", "General:"];
    let positions: Vec<_> = order.iter().map(|group| text.find(group).unwrap()).collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]), "{text}");
    assert!(
        text.contains("-t, --temperature <T>")
            && text.contains("Randomness scale; 0 selects greedy")
    );
    let chat = String::from_utf8(help(TextCommand::Chat, &[])).unwrap();
    assert!(chat.starts_with("Usage: gufo chat [OPTIONS]\n\nInteractive conversation.\n\n"));
    assert!(!chat.contains("--raw") && !chat.contains("--prompt"));
}
