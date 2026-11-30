//! What `gufo extension install <SOURCE>` names, how installs are described,
//! and the unvalidated-code prompt (extension.cpp `ParseSource`, `Describe`,
//! `Confirm`).

use crate::error::{Error, Result, fail};
use crate::fs;
use crate::host::{Host, Stream, print};
use crate::store::{Installed, Source};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Request {
    pub source: Source,
    pub replace_builtin: bool,
    pub yes: bool,
    /// install <name>[@<version>].
    pub registry_name: String,
    /// Empty: the newest compatible release.
    pub registry_version: String,
}

/// `^[a-z][a-z0-9_]*$`.
pub fn is_name(text: &[u8]) -> bool {
    match text.split_first() {
        Some((first, rest)) => {
            first.is_ascii_lowercase()
                && rest
                    .iter()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
        }
        None => false,
    }
}

/// `^([a-z][a-z0-9_]*)(@([0-9]+\.[0-9]+\.[0-9]+))?$`: the name and version.
fn registry_reference(text: &[u8]) -> Option<(&[u8], &[u8])> {
    let (name, version) = match text.iter().position(|&c| c == b'@') {
        Some(at) => (&text[..at], &text[at + 1..]),
        None => return is_name(text).then_some((text, &[][..])),
    };
    let mut parts = version.split(|&c| c == b'.');
    let numeric = parts
        .by_ref()
        .take(3)
        .filter(|part| !part.is_empty() && part.iter().all(u8::is_ascii_digit))
        .count()
        == 3;
    (is_name(name) && numeric && parts.next().is_none()).then_some((name, version))
}

fn utf8(text: &[u8]) -> Result<String> {
    String::from_utf8(text.to_vec())
        .map_err(|_| fail(&[b"cannot install from ", text, b": the source is not UTF-8"]))
}

/// A local directory, a pinned Git source or a registry reference.
pub fn parse(host: &mut impl Host, text: &[u8]) -> Result<Request> {
    let mut request = Request::default();
    let path = fs::path(text);
    if fs::is_directory(&path) {
        let canonical = host.canonical(&path)?;
        request.source = Source {
            kind: "path".into(),
            location: utf8(&canonical)?,
            revision: String::new(),
        };
        return Ok(request);
    }
    let url = [&b"https://"[..], b"http://", b"ssh://", b"file://", b"git@"]
        .iter()
        .any(|prefix| text.starts_with(prefix));
    if url {
        let at = text.iter().rposition(|&c| c == b'@');
        let Some(at) =
            at.filter(|&at| at + 1 != text.len() && !(text.starts_with(b"git@") && at < 4))
        else {
            return Err(fail(&[b"pin a revision: ", text, b"@<commit-or-tag>"]));
        };
        request.source = Source {
            kind: "git".into(),
            location: utf8(&text[..at])?,
            revision: utf8(&text[at + 1..])?,
        };
        return Ok(request);
    }
    if [&b"list"[..], b"update", b"remove", b"install"].contains(&text) {
        return Err(fail(&[
            b"'",
            text,
            b"' is a command: did you mean 'gufo extension ",
            text,
            b"'?",
        ]));
    }
    if let Some((name, version)) = registry_reference(text) {
        // ASCII by the pattern.
        request.registry_name = String::from_utf8_lossy(name).into_owned();
        request.registry_version = String::from_utf8_lossy(version).into_owned();
        return Ok(request);
    }
    Err(fail(&[
        b"no such directory, git source or registry name: ",
        text,
    ]))
}

/// How `Installed` and `Updated` lines name the source.
pub fn describe(installed: &Installed) -> Vec<u8> {
    let Source {
        kind,
        location,
        revision,
    } = &installed.source;
    let (location, revision) = (location.as_bytes(), revision.as_bytes());
    if kind == "registry" {
        return [
            b"reviewed release from the extension registry, ",
            location,
            b"@",
            revision,
        ]
        .concat();
    }
    if !revision.is_empty() {
        return [location, b"@", revision].concat();
    }
    let digest = installed.digest.as_bytes();
    [location, b", sha256 ", &digest[..digest.len().min(12)]].concat()
}

/// Warns about unvalidated code; asks unless `--yes`.
pub fn confirm(host: &mut impl Host, request: &Request) -> Result<bool> {
    let source = &request.source;
    let at: &[u8] = if source.revision.is_empty() {
        b""
    } else {
        b"@"
    };
    print(
        host,
        Stream::Err,
        &[
            b"WARNING: ",
            source.location.as_bytes(),
            at,
            source.revision.as_bytes(),
            b" has not been validated by the Gufo maintainers.\n",
            b"It may contain malicious code, which runs while it builds and in every\n",
            b"gufo command that loads it. Review the source before continuing.\n",
        ],
    )?;
    if request.yes {
        return Ok(true);
    }
    match host.ask(b"Continue? [y/N] ")? {
        None => Err(Error::Message(
            b"pass --yes to install unvalidated code without a terminal".to_vec(),
        )),
        Some(answer) => Ok(matches!(answer.as_slice(), b"y" | b"Y" | b"yes")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::test::Script;

    fn message(result: Result<Request>) -> String {
        match result {
            Err(Error::Message(text)) => String::from_utf8(text).unwrap(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn names_match_the_pattern() {
        for name in [&b"a"[..], b"a1", b"a_b", b"abc_9"] {
            assert!(is_name(name), "{name:?}");
        }
        for name in [
            &b""[..],
            b"1a",
            b"_a",
            b"A",
            b"a-b",
            b"a\n",
            b"a b",
            b"\xc3\xa9",
        ] {
            assert!(!is_name(name), "{name:?}");
        }
    }

    #[test]
    fn registry_references_match_the_pattern() {
        assert_eq!(registry_reference(b"abc"), Some((&b"abc"[..], &b""[..])));
        assert_eq!(
            registry_reference(b"abc@1.2.3"),
            Some((&b"abc"[..], &b"1.2.3"[..]))
        );
        assert_eq!(
            registry_reference(b"abc@01.20.300"),
            Some((&b"abc"[..], &b"01.20.300"[..]))
        );
        for text in [
            &b"abc@"[..],
            b"abc@1.2",
            b"abc@1.2.3.4",
            b"abc@1.2.3\n",
            b"abc\n",
            b"abc@1..3",
            b"abc@.1.2",
            b"@1.2.3",
            b"abc@1.2.3@1.2.3",
            b"Abc@1.2.3",
            b"abc@1.2.x",
        ] {
            assert_eq!(registry_reference(text), None, "{text:?}");
        }
    }

    #[test]
    fn parses_every_source_kind() {
        let mut host = Script::default();
        let root = fs::scratch("source-parse");
        let request = parse(&mut host, fs::bytes(&root)).unwrap();
        assert_eq!(request.source.kind, "path");
        let canonical = std::fs::canonicalize(&root).unwrap();
        assert_eq!(request.source.location.as_bytes(), fs::bytes(&canonical));
        let git = parse(&mut host, b"https://h/r@v1").unwrap().source;
        assert_eq!(
            (
                git.kind.as_str(),
                git.location.as_str(),
                git.revision.as_str()
            ),
            ("git", "https://h/r", "v1")
        );
        let ssh = parse(&mut host, b"git@host:r@abc").unwrap().source;
        assert_eq!(
            (ssh.location.as_str(), ssh.revision.as_str()),
            ("git@host:r", "abc")
        );
        for text in ["https://h/r", "https://h/r@", "git@host:r", "git@"] {
            assert_eq!(
                message(parse(&mut host, text.as_bytes())),
                format!("pin a revision: {text}@<commit-or-tag>")
            );
        }
        assert_eq!(
            message(parse(&mut host, b"list")),
            "'list' is a command: did you mean 'gufo extension list'?"
        );
        let named = parse(&mut host, b"abc@1.2.3").unwrap();
        assert_eq!(
            (
                named.registry_name.as_str(),
                named.registry_version.as_str()
            ),
            ("abc", "1.2.3")
        );
        assert_eq!(
            message(parse(&mut host, b"Abc\n")),
            "no such directory, git source or registry name: Abc\n"
        );
        assert_eq!(
            parse(&mut host, b"https://h/\xff@v"),
            Err(Error::Message(
                b"cannot install from https://h/\xff: the source is not UTF-8".to_vec()
            ))
        );
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn a_directory_named_like_a_command_is_a_path() {
        let root = fs::scratch("source-command-dir");
        let mut host = Script::default();
        std::fs::create_dir_all(root.join("list")).unwrap();
        let request = parse(&mut host, fs::bytes(&root.join("list"))).unwrap();
        assert_eq!(request.source.kind, "path");
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn describes_each_source_kind() {
        let installed = |kind: &str, location: &str, revision: &str, digest: &str| Installed {
            source: Source {
                kind: kind.into(),
                location: location.into(),
                revision: revision.into(),
            },
            digest: digest.into(),
            ..Installed::default()
        };
        assert_eq!(
            describe(&installed("registry", "https://r", "abc", "d")),
            b"reviewed release from the extension registry, https://r@abc"
        );
        assert_eq!(
            describe(&installed("git", "https://r", "abc", "d")),
            b"https://r@abc"
        );
        assert_eq!(
            describe(&installed("path", "/src", "", "0123456789abcdef")),
            b"/src, sha256 0123456789ab"
        );
        assert_eq!(
            describe(&installed("path", "/src", "", "01")),
            b"/src, sha256 01"
        );
    }

    #[test]
    fn confirm_accepts_only_yes() {
        let request = Request {
            source: Source {
                kind: "git".into(),
                location: "https://r".into(),
                revision: "v".into(),
            },
            ..Request::default()
        };
        for (answer, expected) in [
            ("y", true),
            ("Y", true),
            ("yes", true),
            ("YES", false),
            ("", false),
            ("n", false),
        ] {
            let mut host = Script::default();
            host.answers.push_back(Some(answer.as_bytes().to_vec()));
            assert_eq!(confirm(&mut host, &request).unwrap(), expected, "{answer}");
            assert!(
                host.err_text()
                    .starts_with("WARNING: https://r@v has not been validated")
            );
            assert!(
                host.err_text()
                    .ends_with("before continuing.\nContinue? [y/N] ")
            );
        }
        let mut host = Script::default();
        assert!(confirm(&mut host, &request).is_err_and(|error| error
            == Error::Message(
                b"pass --yes to install unvalidated code without a terminal".to_vec()
            )));
        let mut host = Script::default();
        let yes = Request {
            yes: true,
            ..request
        };
        assert!(confirm(&mut host, &yes).unwrap());
        assert!(!host.names().contains(&"ask"));
    }
}
