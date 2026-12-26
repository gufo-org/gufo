use super::*;

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn parser() -> (Parser, [usize; 7]) {
    let mut parser = Parser::new(b"gufo test", b"A test command.");
    let model = parser.add(b"-m", b"--model", b"PATH", b"Model path", b"Model", Kind::Bytes);
    let count =
        parser.add(b"-n", b"--count", b"N", b"Count (default: 1)", b"Model", Kind::Unsigned);
    let flag = parser.add(b"", b"--live", b"", b"Live", b"Input", Kind::Flag);
    let top = parser.add(b"", b"--top-k", b"K", b"Top k", b"Input", Kind::Int);
    let temperature = parser.add(b"", b"--temp", b"T", b"Temperature", b"", Kind::Float);
    let width = parser.add(b"", b"--width", b"N", b"Width", b"", Kind::CustomInt);
    let think = parser.add(b"", b"--think", b"MODE", b"Thinking", b"", Kind::ValueFlag);
    parser.positionals(b"ARGS", b"Words");
    (parser, [model, count, flag, top, temperature, width, think])
}

fn bytes(args: &[&str]) -> Vec<Vec<u8>> {
    args.iter().map(|arg| arg.as_bytes().to_vec()).collect()
}

fn parse(args: &[&str]) -> Result<Parsed, String> {
    let (parser, _) = parser();
    let args = bytes(args);
    let args: Vec<&[u8]> = args.iter().map(Vec::as_slice).collect();
    parser.parse(&args, &float).map_err(|error| String::from_utf8(error).unwrap())
}

fn error(args: &[&str]) -> String {
    parse(args).unwrap_err()
}

#[test]
fn reads_values_in_order_and_keeps_the_last() {
    let (_, [model, count, flag, top, temperature, width, think]) = parser();
    let parsed = parse(&[
        "-m",
        "a",
        "--model=b",
        "-n",
        "007",
        "--live",
        "--top-k=-3",
        "--temp",
        "0.5",
        "word",
        "--width",
        "-4",
        "--think",
        "--live",
        "x",
    ])
    .unwrap();
    assert!(!parsed.help);
    assert_eq!(parsed.bytes(model), Some(b"b".to_vec()));
    assert_eq!(parsed.unsigned(count), Some(7));
    assert!(parsed.flag(flag));
    assert_eq!(parsed.int(top), Some(-3));
    assert_eq!(parsed.float(temperature), Some(0.5));
    assert_eq!(parsed.int(width), Some(-4));
    assert_eq!(parsed.bytes(think), Some(Vec::new()));
    assert_eq!(parsed.positionals, bytes(&["word", "x"]));
    assert_eq!(parsed.positional_marks, vec![6, 9]);
    // A value option takes the next argument, whatever it is.
    assert_eq!(parse(&["-m", "--help"]).unwrap().bytes(model), Some(b"--help".to_vec()));
    assert_eq!(parse(&["--think=on"]).unwrap().bytes(think), Some(b"on".to_vec()));
}

#[test]
fn help_stops_reading_unless_an_error_comes_first() {
    let parsed = parse(&["-m", "a", "--help", "--bogus", "-n", "x"]).unwrap();
    assert!(parsed.help);
    assert!(error(&["-n", "x", "-h"]).starts_with("error: invalid value 'x' for '--count <N>'"));
    assert!(error(&["--bogus", "-h"]).starts_with("error: unexpected argument '--bogus' found"));
}

#[test]
fn errors_are_clap_messages() {
    assert!(error(&["-n"]).starts_with("error: a value is required for '--count <N>'"));
    assert!(error(&["--count", ""]).contains("'--count <N>': empty value"));
    assert!(error(&["--count", "-1"]).contains("not an unsigned integer"));
    assert!(error(&["--top-k", "2147483648"]).contains("not a 32-bit integer"));
    assert!(error(&["--temp", "x"]).contains("'--temp <T>': not a number"));
    let live = error(&["--live=1"]);
    assert!(live.starts_with("error: unexpected value '1' for '--live'"), "{live}");
    assert!(error(&["--liv"]).starts_with("error: unexpected argument '--liv' found"));
    for rejected in ["--", "-mPATH", "-nm"] {
        assert!(
            error(&[rejected]).starts_with(&format!("error: unexpected argument '{rejected}'")),
            "{rejected}"
        );
    }
    assert!(error(&["--bogus"]).contains("Usage: gufo test [OPTIONS] [ARGS]..."));
    // The first error in argument order wins: a bad value before an
    // unknown argument is the one reported.
    assert!(error(&["--top-k", "x", "--bogus"]).contains("'--top-k <K>': not a 32-bit integer"));
    assert!(
        error(&["--bogus", "--top-k", "x"]).starts_with("error: unexpected argument '--bogus'")
    );
}

#[test]
fn custom_checks_report_their_message() {
    let mut parser = Parser::new(b"gufo test", b"");
    let model = parser.add(b"-m", b"--mode", b"MODE", b"Mode", b"", Kind::Custom);
    let args: Vec<&[u8]> = vec![b"-m", b"good", b"-m", b"bad"];
    let error = parser
        .parse_with(&args, &float, &mut |index, name, value| {
            assert_eq!(index, model);
            assert_eq!(name, b"-m");
            if value == b"bad" { Err(b"-m must not be bad".to_vec()) } else { Ok(()) }
        })
        .unwrap_err();
    assert!(String::from_utf8(error).unwrap().starts_with("error: -m must not be bad\n"));
}

#[test]
fn help_lists_groups_in_order() {
    let (parser, _) = parser();
    let help = String::from_utf8(parser.help()).unwrap();
    assert!(
        help.starts_with("A test command.\n\nUsage: gufo test [OPTIONS] [ARGS]...\n"),
        "{help}"
    );
    let model = help.find("Model:\n").unwrap();
    let input = help.find("Input:\n").unwrap();
    assert!(model < input);
    assert!(help.contains("  -m, --model <PATH>"));
    assert!(help.contains("  -h, --help"));
}
