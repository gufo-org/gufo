use super::*;

fn args(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

fn run(items: &[&str]) -> EvalOptions {
    match parse(&args(items)) {
        Ok(Parsed::Run(options)) => options,
        other => panic!("{items:?}: {other:?}"),
    }
}

fn error(items: &[&str]) -> String {
    match parse(&args(items)) {
        Err(message) => message,
        other => panic!("{items:?}: {other:?}"),
    }
}

#[test]
fn defaults_and_values() {
    assert_eq!(run(&[]), EvalOptions::default());
    let options = run(&["--base-url", "-x", "--questions=3", "--greedy", "--output", "o.json"]);
    assert_eq!(options.base_url, "-x");
    assert_eq!(options.questions, 3);
    assert!(options.greedy);
    assert_eq!(options.output, PathBuf::from("o.json"));
    // The last value wins.
    assert_eq!(run(&["--questions", "1", "--questions", "2"]).questions, 2);
}

#[test]
fn help_wins_until_an_earlier_error() {
    assert_eq!(parse(&args(&["--greedy", "--help", "--bogus"])), Ok(Parsed::Help));
    assert!(error(&["--bogus", "--help"]).starts_with("error: unexpected argument '--bogus'"));
    assert!(help().contains("Usage: gufo eval [OPTIONS]"));
    assert!(help().contains("--questions <N>"));
}

#[test]
fn errors_are_clap_messages() {
    assert!(
        error(&["--questions", "x"]).starts_with(
            "error: invalid value 'x' for '--questions <N>': not a non-negative integer"
        )
    );
    assert!(error(&["--questions=", "1"]).contains("empty value"));
    assert!(
        error(&["--questions"]).starts_with("error: a value is required for '--questions <N>'")
    );
    assert!(error(&["--greedy=1"]).starts_with("error: unexpected value '1' for '--greedy'"));
    assert!(error(&["--base"]).starts_with("error: unexpected argument '--base'"));
    assert!(error(&["extra"]).starts_with("error: unexpected argument 'extra'"));
    assert!(error(&["--bogus"]).ends_with("For more information, try '--help'.\n"));
    assert!(error(&["--greedy", "--"]).starts_with("error: unexpected argument '--' found"));
    assert_eq!(run(&["--output", "--"]).output, PathBuf::from("--"));
}
