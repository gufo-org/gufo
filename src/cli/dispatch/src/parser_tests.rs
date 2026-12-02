use super::*;

fn no_float(_: &[u8]) -> Option<f32> {
    None
}

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn parser() -> (Parser, [usize; 6]) {
    let mut parser = Parser::new(b"gufo test [OPTIONS]", b"A test command.");
    let model = parser.add(b"-m", b"--model", b"PATH", b"Model path", b"Model", Kind::Bytes);
    let count =
        parser.add(b"-n", b"--count", b"N", b"Count (default: 1)", b"Model", Kind::Unsigned);
    let flag = parser.add(b"", b"--live", b"", b"Live", b"Input", Kind::Flag);
    let top = parser.add(b"", b"--top-k", b"K", b"Top k", b"Input", Kind::Int);
    let temperature = parser.add(b"", b"--temp", b"T", b"Temperature", b"", Kind::Float);
    let width = parser.add(b"", b"--width", b"N", b"Width", b"", Kind::CustomInt);
    (parser, [model, count, flag, top, temperature, width])
}

fn error(args: &[&str]) -> String {
    let (parser, _) = parser();
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    String::from_utf8(parser.parse(&args, &float).unwrap_err()).unwrap()
}

#[test]
fn reads_values_in_order_and_keeps_the_last() {
    let (parser, [model, count, flag, top, temperature, width]) = parser();
    let args: Vec<&[u8]> = vec![
        b"-m",
        b"a",
        b"--model=b",
        b"-n",
        b"007",
        b"--live",
        b"--top-k=-3",
        b"--temp",
        b"0.5",
        b"--width",
        b"-2",
    ];
    let parsed = parser.parse(&args, &float).unwrap();
    assert!(!parsed.help);
    assert_eq!(parsed.bytes(model), Some(b"b".to_vec()));
    assert_eq!(parsed.unsigned(count), Some(7));
    assert!(parsed.flag(flag));
    assert_eq!(parsed.int(top), Some(-3));
    assert_eq!(parsed.float(temperature), Some(0.5));
    assert_eq!(parsed.int(width), Some(-2));
}

#[test]
fn messages_match_arg_parser() {
    assert_eq!(error(&["--nope"]), "Unknown option: --nope");
    assert_eq!(error(&["x"]), "Unexpected argument: x");
    assert_eq!(error(&["--model"]), "Missing argument for --model");
    assert_eq!(error(&["--live=1"]), "Option --live does not take a value");
    assert_eq!(error(&["-n", ""]), "Empty value for -n");
    assert_eq!(error(&["--count=-1"]), "Invalid integer for --count: -1");
    assert_eq!(
        error(&["-n", "18446744073709551616"]),
        "Invalid integer for -n: 18446744073709551616"
    );
    assert_eq!(error(&["--top-k", "+1"]), "Invalid integer for --top-k: +1");
    assert_eq!(error(&["--top-k", "2147483648"]), "Invalid integer for --top-k: 2147483648");
    assert_eq!(error(&["--temp", "x"]), "Invalid float for --temp: x");
    assert_eq!(error(&["--width", ""]), "Invalid integer for --width");
    assert_eq!(error(&["-x=1"]), "Unknown option: -x=1");
}

#[test]
fn help_stops_the_walk_but_not_an_earlier_error() {
    let (parser, _) = parser();
    assert!(parser.parse(&[b"-h", b"--nope"], &no_float).unwrap().help);
    assert!(parser.parse(&[b"--nope", b"--help"], &no_float).is_err());
    // A value option takes the next argument whatever it is.
    let (parser, [model, ..]) = self::parser();
    let parsed = parser.parse(&[b"--model", b"--help"], &no_float).unwrap();
    assert_eq!(parsed.bytes(model), Some(b"--help".to_vec()));
}

#[test]
fn positionals_join_as_join_positionals() {
    let mut parser = Parser::new(b"p", b"");
    parser.positionals();
    let parsed = parser.parse(&[b"", b"a", b"-", b"b"], &no_float).unwrap();
    assert_eq!(parsed.positionals.len(), 4);
    assert_eq!(parsed.joined_positionals(), b"a - b".to_vec());
}

#[test]
fn help_layout_matches_format_help() {
    let (mut parser, _) = parser();
    parser.positionals();
    let help = String::from_utf8(parser.help()).unwrap();
    assert_eq!(
        help,
        "Usage: gufo test [OPTIONS] [OPTIONS] [ARGS...]\n\nA test command.\n\nModel:\n\
         \x20 -m, --model <PATH>         Model path\n\
         \x20 -n, --count <N>            Count (default: 1)\n\n\
         Input:\n\
         \x20     --live                 Live\n\
         \x20     --top-k <K>            Top k\n\n\
         Options:\n\
         \x20     --temp <T>             Temperature\n\
         \x20     --width <N>            Width\n\n\
         General:\n\
         \x20 -h, --help                 Print help\n"
    );
    let mut general = Parser::new(b"g", b"");
    general.add(b"", b"--profile", b"", b"Profile", b"General", Kind::Flag);
    general.add(b"", b"--a-very-long-option-name", b"VALUE", b"Long", b"Other", Kind::Bytes);
    assert_eq!(
        String::from_utf8(general.help()).unwrap(),
        "Usage: g [OPTIONS]\n\nOther:\n\
         \x20     --a-very-long-option-name <VALUE> Long\n\n\
         General:\n\
         \x20     --profile              Profile\n\
         \x20 -h, --help                 Print help\n"
    );
}
