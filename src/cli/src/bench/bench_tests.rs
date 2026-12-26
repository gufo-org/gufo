use super::*;

fn parse_args(args: &[&str]) -> Result<Request, Refused> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    parse(&args, &[])
}

fn request(args: &[&str]) -> Request {
    parse_args(args).unwrap()
}

/// The first line of clap's message, after `error: `.
fn rejection(args: &[&str]) -> String {
    match parse_args(args) {
        Err(Refused::Usage(error)) => {
            let text = error.to_string();
            text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
        }
        other => panic!("{args:?}: {other:?}"),
    }
}

#[test]
fn reads_workloads() {
    let request = request(&["-p", "2048", "--n-gen=0,128", "-d", "0,4096", "-c", "1,8", "-r", "2"]);
    assert_eq!(request.n_prompt, Some(vec![2048]));
    // Zero drops a prompt or generation length, not a depth.
    assert_eq!(request.n_gen, Some(vec![128]));
    assert_eq!(request.n_depth, Some(vec![0, 4096]));
    assert_eq!(request.concurrency, Some(vec![1, 8]));
    assert_eq!(request.repetitions, Some(2));
    assert_eq!(self::request(&["-p", "0"]).n_prompt, Some(vec![]));
    let none = self::request(&[]);
    assert_eq!((none.n_prompt, none.n_gen, none.n_depth), (None, None, None));
    assert_eq!((none.repetitions, none.sampling), (None, Sampling::default()));
}

#[test]
fn rejects_malformed_workloads() {
    for (option, name) in [("-p", "n-prompt"), ("-n", "n-gen"), ("--n-depth", "n-depth")] {
        for count in ["32x", "32,bad", "32,", ",32", ""] {
            let message = "must be whole numbers separated by commas";
            let expected = format!("invalid value '{count}' for '--{name} <n,n,...>': {message}");
            let actual = rejection(&[option, count]);
            // clap has its own words for an empty value.
            assert!(actual == expected || count.is_empty(), "{option} {count}: {actual}");
        }
        assert!(rejection(&[option, "-1"]).starts_with("unexpected argument '-1' found"));
    }
    for count in ["0", "9", "1,", "x"] {
        assert_eq!(
            rejection(&["-c", count]),
            format!(
                "invalid value '{count}' for '--concurrency <n,n,...>': must be request counts \
                 between 1 and 8 separated by commas"
            )
        );
    }
    let speculative = rejection(&["--speculative", "eagle"]);
    assert!(speculative.starts_with("invalid value 'eagle' for '--speculative <"), "{speculative}");
    assert!(rejection(&["-r=-1"]).starts_with("invalid value '-1' for '--repetitions <N>': "));
    assert!(rejection(&["-r", "1", "-r", "2"]).contains("cannot be used multiple times"));
    // `bench` has no `-t` or `-s` aliases.
    assert_eq!(rejection(&["-t", "1"]), "unexpected argument '-t' found");
}

#[test]
fn reads_sampling_and_draft_values() {
    let request = request(&[
        "--speculative",
        "mtp",
        "--mtp-model",
        "mtp.gguf",
        "--draft-tokens",
        "3",
        "--temperature",
        "0.8",
        "--seed",
        "73",
        "--repeat-last-n",
        "16",
        "--enable-yarn",
    ]);
    assert_eq!(request.draft.speculative, Some(b"mtp".to_vec()));
    assert_eq!(request.draft.mtp_model.as_deref(), Some(&b"mtp.gguf"[..]));
    assert_eq!(request.draft.draft_tokens, Some(3));
    assert_eq!(request.sampling.temperature, Some(0.8));
    assert_eq!(request.sampling.seed, Some(73));
    assert_eq!(request.sampling.repeat_last_n, Some(16));
    assert!(request.enable_yarn);
}

#[test]
fn help_uses_the_plain_sampling_wording() {
    let help = String::from_utf8(command::help(command(&[]))).unwrap();
    assert!(help.starts_with(
        "Benchmark prompt processing (pp) and token generation (tg) throughput.\n\n\
         Usage: gufo bench [OPTIONS]\n"
    ));
    assert!(help.contains("\nModel:\n"));
    assert!(help.contains("Randomness scale; 0.0 selects greedy argmax"));
    assert!(
        help.contains("      --temperature <T>") && help.contains("      --seed <N>"),
        "{help}"
    );
    assert!(help.contains("--verbose") && help.contains("Print detailed timing"));
}

#[test]
fn text_adapters_refuse_some_options() {
    let unsupported = " is unsupported with text LoRA in the shared runner";
    for option in
        ["--n-depth=1", "--validate-prefill=1", "--concurrency=2", "--enable-yarn", "--verbose"]
    {
        let args = ["-m", "m", "--lora", "a", option].map(str::as_bytes);
        let Err(Refused::Reason(message)) = parse(&args, &[]) else { panic!("{option}") };
        let name = option.split('=').next().unwrap();
        assert_eq!(String::from_utf8(message).unwrap(), format!("{name}{unsupported}"));
    }
}
