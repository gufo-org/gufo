use super::*;
use clap::Parser;

/// One option of each kind the commands use.
#[derive(Debug, Default, PartialEq, Parser)]
#[command(name = "gufo test", about = "Test options.")]
struct Options {
    /// Print more
    #[arg(short, long, help_heading = "General")]
    verbose: bool,
    /// The model
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    model: Option<Bytes>,
    /// The projector
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    mmproj: Option<Bytes>,
    /// The instructions
    #[arg(long, value_name = "TEXT", value_parser = text(), help_heading = "Prompt")]
    system: Option<Bytes>,
    /// An image
    #[arg(long, value_name = "PATH", value_parser = path(), help_heading = "Prompt")]
    image: Vec<Bytes>,
}

fn declared() -> Vec<Declared> {
    let of = |name: &str, boolean, hint: &str| Declared {
        name: name.into(),
        boolean,
        hint: hint.into(),
        description: b"(p)".to_vec(),
    };
    vec![of("--fast", true, ""), of("--level", false, "N"), of("--model", false, "PATH")]
}

fn read(args: &[&[u8]]) -> Result<(Options, ArgMatches), String> {
    parse(command::<Options>(&declared()), args).map_err(|error| error.to_string())
}

fn refused(args: &[&[u8]]) -> String {
    read(args).unwrap_err()
}

#[test]
fn values_keep_their_bytes() {
    let (options, _) =
        read(&[b"-m", b"caff\xe8", b"--system=", b"--image", b"a", b"--image=b"]).unwrap();
    #[cfg(unix)]
    assert_eq!(options.model.as_deref(), Some(&b"caff\xe8"[..]));
    assert_eq!(options.system.as_deref(), Some(&b""[..]));
    assert_eq!(options.image, [b"a", b"b"]);
}

#[test]
fn clap_refuses_what_it_refuses_by_default() {
    assert!(refused(&[b"-m", b"a", b"-m", b"b"]).contains("cannot be used multiple times"));
    assert!(refused(&[b"--mmproj="]).contains("a value is required for '--mmproj <PATH>'"));
    assert!(refused(&[b"--system", b"- be brief"]).starts_with("error: "));
    assert!(read(&[b"--system=- be brief"]).is_ok());
    assert!(refused(&[b"word"]).starts_with("error: unexpected argument 'word' found"));
}

#[test]
fn the_help_ends_with_the_general_options() {
    let help = String::from_utf8(help(command::<Options>(&declared()))).unwrap();
    let at = |text: &str| help.find(text).unwrap_or_else(|| panic!("{text}: {help}"));
    assert!(help.starts_with("Test options.\n\nUsage: gufo test [OPTIONS]\n\nModel:\n"), "{help}");
    assert!(at("Prompt:") < at("Provider options:"));
    assert!(at("Provider options:") < at("General:"));
    assert!(at("--level <N>") < at("General:"));
    assert!(at("--verbose") < at("-h, --help"));
    assert_eq!(help, refused(&[b"--help", b"--bogus"]));
}

#[test]
fn declared_options_come_back_as_tokens() {
    let tokens = |args: &[&[u8]]| {
        let (_, matches) = read(args).unwrap();
        crate::options::provider::provider_tokens(&matches, &declared())
    };
    assert_eq!(tokens(&[b"--level", b"-3", b"-v", b"--fast"]), [&b"--level=-3"[..], b"--fast"]);
    assert_eq!(tokens(&[b"--fast=no", b"--level="]), [&b"--fast=no"[..], b"--level="]);
    assert_eq!(tokens(&[b"--fast="]), [b"--fast"]);
    // The command's own option stays its own.
    assert!(tokens(&[b"--model", b"m"]).is_empty());
}

#[test]
fn negative_numbers_need_no_equals_sign() {
    let declared = [Declared {
        name: b"--bias".to_vec(),
        boolean: false,
        hint: b"X".to_vec(),
        description: b"(p)".to_vec(),
    }];
    for number in [&b"-1"[..], b"-.5", b"-1e-5"] {
        let args = [&b"--bias"[..], number];
        let (_, matches) = parse::<Options>(command::<Options>(&declared), &args).unwrap();
        let tokens = crate::options::provider::provider_tokens(&matches, &declared);
        assert_eq!(tokens, [[&b"--bias="[..], number].concat()]);
    }
}

#[test]
fn a_provider_may_declare_an_option_the_command_leaves_out() {
    let declared = [Declared {
        name: b"--image".to_vec(),
        boolean: false,
        hint: b"VALUE".to_vec(),
        description: b"(p)".to_vec(),
    }];
    let line = || command_without::<Options>(&declared, &["image", "verbose"]);
    let (options, matches) = parse::<Options>(line(), &[b"--image", b"a", b"-m", b"m"]).unwrap();
    assert_eq!((options.image.len(), options.model.as_deref()), (0, Some(&b"m"[..])));
    assert_eq!(crate::options::provider::provider_tokens(&matches, &declared), [b"--image=a"]);
    assert!(parse::<Options>(line(), &[b"-v"]).is_err());
    assert!(parse::<Options>(line(), &[b"--verbose is left out"]).is_err());
}

#[test]
fn implied_options_apply_unless_given() {
    let implied = |option: &str, present| Implied {
        option: option.into(),
        path: b"side.gguf".to_vec(),
        present,
    };
    let mmproj = |args: &[&[u8]], implied: Vec<Implied>| {
        with_implied(implied, false, || read(args)).unwrap().0.mmproj
    };
    let side = Some(b"side.gguf".to_vec());
    assert_eq!(mmproj(&[b"-m", b"m"], vec![implied("--mmproj", true)]), side);
    assert_eq!(mmproj(&[], vec![implied("--mmproj", false)]), None);
    assert_eq!(mmproj(&[b"--mmproj", b"x"], vec![implied("--mmproj", true)]), Some(b"x".to_vec()));
    // Neither unknown options nor lists nor switches.
    let others = ["--other", "--image", "--fast"].map(|name| implied(name, true)).to_vec();
    let (options, matches) = with_implied(others, false, || read(&[])).unwrap();
    assert_eq!(options, Options::default());
    assert!(crate::options::provider::provider_tokens(&matches, &declared()).is_empty());
}
