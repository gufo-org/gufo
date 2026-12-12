//! The options extension providers declare for a command
//! (src/cli/provider_options.hpp): listed under "Provider options" and
//! handed back to C++ as the tokens `ext::ParseOptions` reads.

use crate::parser::{Kind, Parsed, Parser, Value};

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
