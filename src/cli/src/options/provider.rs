//! The options extension providers declare for a command: listed under
//! "Provider options" and handed back to C++ as the tokens
//! `ext::ParseOptions` reads.

use clap::{Arg, ArgAction, ArgMatches};
use gufo_program_model::{GufoCliCapability, GufoCliOptionType};
use std::collections::BTreeMap;

use crate::capability;
use crate::options::command::{Bytes, text};
use crate::options::parser::{Kind, Parsed, Parser, Value};

/// One declared option, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Declared {
    /// `--name`.
    pub name: Vec<u8>,
    /// A boolean option is a bare `--name` or `--name=value`.
    pub boolean: bool,
    pub hint: Vec<u8>,
    /// The help text with the declaring providers.
    pub description: Vec<u8>,
}

pub(crate) const BOOLEAN: GufoCliOptionType = 0;
pub(crate) const INTEGER: GufoCliOptionType = 1;
pub(crate) const NUMBER: GufoCliOptionType = 2;
/// Shown as `VALUE`, as a type without a hint of its own is.
#[cfg(test)]
pub(crate) const STRING: GufoCliOptionType = 3;
pub(crate) const PATH: GufoCliOptionType = 4;

/// One declaration of one provider that applies to the command, as C++
/// reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Declaration {
    pub provider: Vec<u8>,
    pub capability: GufoCliCapability,
    /// Whether this build has the provider.
    pub available: bool,
    /// `--name`.
    pub name: Vec<u8>,
    pub kind: GufoCliOptionType,
    pub help: Vec<u8>,
}

/// The options `command` lists, in name order. Options for another capability
/// belong to its own command path. Of several declarations of one name the
/// last gives the type and the first with a text the help; every declaring
/// provider is named.
pub(crate) fn describe(command: &[u8], declarations: &[Declaration]) -> Vec<Declared> {
    #[derive(Default)]
    struct Merged<'a> {
        kind: GufoCliOptionType,
        help: &'a [u8],
        providers: Vec<&'a [u8]>,
    }
    let capability = capability::of_command(command);
    let mut options: BTreeMap<&[u8], Merged> = BTreeMap::new();
    for declaration in declarations {
        if !declaration.available || declaration.capability != capability {
            continue;
        }
        let merged = options.entry(&declaration.name).or_default();
        merged.kind = declaration.kind;
        if merged.help.is_empty() {
            merged.help = &declaration.help;
        }
        merged.providers.push(&declaration.provider);
    }
    options
        .into_iter()
        .map(|(name, merged)| {
            let hint: &[u8] = match merged.kind {
                BOOLEAN => b"",
                INTEGER => b"N",
                NUMBER => b"X",
                PATH => b"PATH",
                _ => b"VALUE",
            };
            let space: &[u8] = if merged.help.is_empty() { b"" } else { b" " };
            let providers = merged.providers.join(&b", "[..]);
            Declared {
                name: name.to_vec(),
                boolean: merged.kind == BOOLEAN,
                hint: hint.to_vec(),
                description: [merged.help, space, b"(", &providers, b")"].concat(),
            }
        })
        .collect()
}

/// The declared options as clap arguments, for a command that takes
/// `own`, whose spellings stay its own.
pub(crate) fn provider_args(own: &[Arg], declared: &[Declared]) -> Vec<Arg> {
    let own = |long: &str| own.iter().any(|arg| arg.get_long() == Some(long));
    let mut args = Vec::new();
    for option in declared {
        let name = String::from_utf8_lossy(&option.name).into_owned();
        let Some(long) = name.strip_prefix("--").filter(|long| !own(long)) else { continue };
        let arg = Arg::new(name.clone())
            .long(long.to_owned())
            .help(String::from_utf8_lossy(&option.description).into_owned())
            .help_heading("Provider options")
            .action(ArgAction::Set)
            .value_parser(text());
        args.push(if option.boolean {
            arg.value_name("BOOL").num_args(0..=1).require_equals(true).default_missing_value("")
        } else {
            arg.value_name(String::from_utf8_lossy(&option.hint).into_owned())
                .allow_negative_numbers(matches!(&option.hint[..], b"N" | b"X"))
        });
    }
    args
}

/// The provider options `matches` holds, in argument order, as the tokens C++
/// reads: a bare boolean is `--name`, every other value `--name=value`.
pub(crate) fn provider_tokens(matches: &ArgMatches, declared: &[Declared]) -> Vec<Vec<u8>> {
    let mut tokens = Vec::new();
    for option in declared {
        let name = String::from_utf8_lossy(&option.name);
        // The command's own options have other IDs.
        let Ok(Some(value)) = matches.try_get_one::<Bytes>(&name) else { continue };
        let token = if value.is_empty() && option.boolean {
            option.name.clone()
        } else {
            [&option.name[..], b"=", value].concat()
        };
        tokens.push((matches.index_of(&name), token));
    }
    tokens.sort_by_key(|(index, _)| *index);
    tokens.into_iter().map(|(_, token)| token).collect()
}

/// The declared options a parser took.
pub(crate) struct ProviderOptions {
    options: Vec<(usize, Declared)>,
}

impl ProviderOptions {
    /// `ProviderOptions::Register`: adds the declared options after the
    /// command's own; a spelling the command already owns stays its own.
    pub fn register(parser: &mut Parser, declared: &[Declared]) -> Self {
        let mut options = Vec::new();
        for option in declared {
            if parser.find(&option.name).is_some() {
                continue;
            }
            let (hint, kind): (&[u8], _) = if option.boolean {
                (b"BOOL", Kind::ValueFlag)
            } else {
                (&option.hint, Kind::Bytes)
            };
            let index =
                parser.add(b"", &option.name, hint, &option.description, b"Provider options", kind);
            options.push((index, option.clone()));
        }
        Self { options }
    }

    /// The captured tokens in argument order: a bare boolean is `--name`,
    /// every other value `--name=value`.
    pub fn tokens(&self, parsed: &Parsed) -> Vec<Vec<u8>> {
        let mut tokens = Vec::new();
        for (index, value) in &parsed.values {
            let Some((_, option)) = self.options.iter().find(|(option, _)| option == index) else {
                continue;
            };
            let Value::Bytes(value) = value else { continue };
            if value.is_empty() && option.boolean {
                tokens.push(option.name.clone());
            } else {
                tokens.push([&option.name[..], b"=", value].concat());
            }
        }
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capability::{IMAGE_GENERATION_CAPABILITY, TEXT_GENERATION_CAPABILITY};

    #[test]
    fn describes_the_options_of_the_commands_capability() {
        let of = |provider: &str, capability, name: &str, kind, help: &str| Declaration {
            provider: provider.into(),
            capability,
            available: true,
            name: name.into(),
            kind,
            help: help.into(),
        };
        let mut declarations = vec![
            of("b", IMAGE_GENERATION_CAPABILITY, "--steps", STRING, ""),
            of("b", IMAGE_GENERATION_CAPABILITY, "--fast", BOOLEAN, ""),
            of("llm", TEXT_GENERATION_CAPABILITY, "--llm-draft", INTEGER, "Draft"),
            of("a", IMAGE_GENERATION_CAPABILITY, "--steps", INTEGER, "Steps"),
            of("c", IMAGE_GENERATION_CAPABILITY, "--steps", INTEGER, "Other"),
            of("a", IMAGE_GENERATION_CAPABILITY, "--encoder", PATH, "Encoder"),
            of("a", IMAGE_GENERATION_CAPABILITY, "--Scale", NUMBER, "Scale"),
            of("a", IMAGE_GENERATION_CAPABILITY, "--text", STRING, "Text"),
        ];
        let absent = of("absent", IMAGE_GENERATION_CAPABILITY, "--gone", STRING, "");
        declarations.push(Declaration { available: false, ..absent });
        let lines = |command: &[u8]| -> Vec<String> {
            describe(command, &declarations)
                .iter()
                .map(|option| {
                    let text = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
                    let (name, hint) = (text(&option.name), text(&option.hint));
                    format!("{name} {} <{hint}> {}", option.boolean, text(&option.description))
                })
                .collect()
        };
        assert_eq!(
            lines(b"serve image"),
            [
                "--Scale false <X> Scale (a)",
                "--encoder false <PATH> Encoder (a)",
                "--fast true <> (b)",
                "--steps false <N> Steps (b, a, c)",
                "--text false <VALUE> Text (a)",
            ]
        );
        assert_eq!(lines(b"serve"), ["--llm-draft false <N> Draft (llm)"]);
        assert!(lines(b"decide").is_empty());
    }

    #[test]
    fn registers_new_spellings_and_captures_tokens() {
        let mut parser = Parser::new(b"p", b"");
        parser.add(b"-m", b"--model", b"PATH", b"Model", b"Model", Kind::Bytes);
        let declared = [
            Declared {
                name: b"--fast".to_vec(),
                boolean: true,
                hint: b"VALUE".to_vec(),
                description: b"Fast (a, b)".to_vec(),
            },
            Declared {
                name: b"--model".to_vec(),
                boolean: false,
                hint: b"PATH".to_vec(),
                description: b"(a)".to_vec(),
            },
            Declared {
                name: b"--level".to_vec(),
                boolean: false,
                hint: b"N".to_vec(),
                description: b"(b)".to_vec(),
            },
        ];
        let options = ProviderOptions::register(&mut parser, &declared);
        let args: [&[u8]; 6] = [b"--level", b"", b"--fast", b"--fast=", b"--fast=no", b"--level=3"];
        let parsed = parser.parse(&args, &|_| None).unwrap();
        assert_eq!(
            options.tokens(&parsed),
            [&b"--level="[..], b"--fast", b"--fast", b"--fast=no", b"--level=3"]
        );
        let help = String::from_utf8(parser.help()).unwrap();
        assert!(help.contains("Provider options:\n"), "{help}");
        assert!(help.contains("--fast") && help.contains("Fast (a, b)"), "{help}");
        assert!(help.contains("--level <N>") && help.contains("(b)"), "{help}");
    }
}
