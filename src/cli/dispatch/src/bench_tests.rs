use super::*;

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn parse_args(args: &[&str]) -> CommandLine<Request> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    parse(&args, &[], &float)
}

fn request(args: &[&str]) -> Request {
    match parse_args(args) {
        CommandLine::Run(request) => request,
        other => panic!("{args:?}: {other:?}"),
    }
}

/// The first line of clap's message, after `error: `.
fn rejection(args: &[&str]) -> String {
    match parse_args(args) {
        CommandLine::Error(message) => {
            let text = String::from_utf8(message).unwrap();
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
    assert_eq!(self::request(&[]), Request::default());
}

#[test]
fn rejects_malformed_workloads() {
    for (option, message) in [
        ("-p", "Invalid token counts for -p"),
        ("-n", "Invalid token counts for -n"),
        ("--n-depth", "Invalid prefix lengths for --n-depth"),
    ] {
        for count in ["32x", "32,bad", "32,", ",32", "-1", ""] {
            assert_eq!(rejection(&[option, count]), message, "{option} {count}");
        }
    }
    for count in ["0", "9", "1,", "x", ""] {
        assert_eq!(
            rejection(&["-c", count]),
            "--concurrency requires DS4 request counts between 1 and 8"
        );
    }
    assert_eq!(rejection(&["--speculative", "eagle"]), "Unknown speculative backend: eagle");
    assert_eq!(
        rejection(&["-r", "-1"]),
        "invalid value '-1' for '--repetitions <N>': not an unsigned integer"
    );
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
    assert_eq!(request.draft.mtp_model, b"mtp.gguf");
    assert_eq!(request.draft.draft_tokens, Some(3));
    assert_eq!(request.sampling.temperature, Some(0.8));
    assert_eq!(request.sampling.seed, Some(73));
    assert_eq!(request.sampling.repeat_last_n, Some(16));
    assert!(request.enable_yarn);
}

#[test]
fn help_uses_the_plain_sampling_wording() {
    let help = String::from_utf8(help(&[])).unwrap();
    assert!(help.starts_with(
        "Benchmark prompt processing (pp) and token generation (tg) throughput.\n\n\
         Usage: gufo bench [OPTIONS]\n"
    ));
    assert!(help.contains("\nModel:\n"));
    assert!(help.contains("Randomness scale; 0.0 selects greedy argmax"));
    assert!(help.contains("--verbose") && help.contains("Print detailed timing"));
}
