use super::*;

fn parse_args(args: &[&str]) -> Result<Parsed, String> {
    parse(&args.iter().map(OsString::from).collect::<Vec<_>>())
        .map_err(|error| String::from_utf8(error).unwrap())
}

fn run_options(args: &[&str]) -> EvalOptions {
    match parse_args(args) {
        Ok(Parsed::Run(options)) => options,
        other => panic!("{args:?}: {other:?}"),
    }
}

#[test]
fn help_matches_arg_parser_layout() {
    assert_eq!(
        help(),
        "Usage: gufo eval [OPTIONS]\n\
         \n\
         Run the pinned Antirez DS4 capability questions against an OpenAI-compatible server.\n\
         \n\
         Endpoint:\n      \
         --base-url <URL>       OpenAI-compatible API root (default: http://127.0.0.1:8080/v1)\n\
         \n\
         Evaluation:\n      \
         --questions <N>        Run the first N pinned cases (default: 75)\n      \
         --greedy               Send temperature: 0 (otherwise omit temperature)\n\
         \n\
         Output:\n      \
         --output <PATH>        Write the sanitized machine-readable JSON result\n\
         \n\
         General:\n  \
         -h, --help                 Print help\n"
    );
}

#[test]
fn values() {
    assert_eq!(run_options(&[]), EvalOptions::default());
    let options =
        run_options(&["--base-url=http://h", "--questions", "007", "--greedy", "--output", "-h"]);
    assert_eq!(
        options,
        EvalOptions {
            base_url: "http://h".into(),
            questions: 7,
            greedy: true,
            output: PathBuf::from("-h")
        }
    );
    // A repeated option keeps its last value; a value may start with '-'.
    let options = run_options(&["--output", "a", "--output=b=c", "--greedy", "--greedy"]);
    assert_eq!(options.output, PathBuf::from("b=c"));
    assert_eq!(run_options(&["--output", "--"]).output, PathBuf::from("--"));
    assert_eq!(run_options(&["--base-url="]).base_url, "");
}

#[test]
fn help_wins_until_an_earlier_error() {
    for args in
        [&["-h"][..], &["--help", "--foo"], &["--output", "x", "--help", "--questions", "x"]]
    {
        assert_eq!(parse_args(args), Ok(Parsed::Help), "{args:?}");
    }
}

#[test]
fn errors_keep_arg_parser_messages() {
    let cases: [(&[&str], &str); 22] = [
        (&["--foo"], "Unknown option: --foo"),
        (&["--foo=bar"], "Unknown option: --foo=bar"),
        (&["--output", "--foo=1", "--foo=2"], "Unknown option: --foo=2"),
        (&["-o"], "Unknown option: -o"),
        (&["-xyz"], "Unknown option: -xyz"),
        (&["-hx"], "Unknown option: -hx"),
        (&["-h=1"], "Unknown option: -h=1"),
        (&["--help=1"], "Unknown option: --help=1"),
        (&["-=x"], "Unknown option: -=x"),
        (&["--=x"], "Unknown option: --=x"),
        (&["--"], "Unknown option: --"),
        (&["--greedy", "--", "x"], "Unknown option: --"),
        (&["x"], "Unexpected argument: x"),
        (&["-"], "Unexpected argument: -"),
        (&[""], "Unexpected argument: "),
        (&["--greedy=1"], "Option --greedy does not take a value"),
        (&["--output"], "Missing argument for --output"),
        (&["--questions="], "Empty value for --questions"),
        (&["--questions", "-1"], "Invalid integer for --questions: -1"),
        (
            &["--questions", "99999999999999999999999"],
            "Invalid integer for --questions: 99999999999999999999999",
        ),
        // ArgParser stops at the first problem, before later help or errors.
        (&["--questions", "x", "--foo"], "Invalid integer for --questions: x"),
        (&["--foo", "--questions", "x", "--help"], "Unknown option: --foo"),
    ];
    for (args, expected) in cases {
        assert_eq!(parse_args(args), Err(expected.to_owned()), "{args:?}");
    }
}

#[cfg(unix)]
#[test]
fn errors_echo_arguments_as_given() {
    use std::os::unix::ffi::OsStringExt as _;
    let raw = |bytes: &[u8]| OsString::from_vec(bytes.to_vec());
    let cases: [(Vec<OsString>, &[u8]); 4] = [
        (vec![raw(b"--zz-\xff"), raw(b"--zz-parity-a")], b"Unknown option: --zz-\xff"),
        (vec![raw(b"\xffx")], b"Unexpected argument: \xffx"),
        (vec![raw(b"--questions=\xff")], b"Invalid integer for --questions: \xff"),
        (vec![raw(b"-\xff\xff")], b"Unknown option: -\xff\xff"),
    ];
    for (args, expected) in cases {
        assert_eq!(parse(&args), Err(expected.to_vec()), "{args:?}");
    }
}
