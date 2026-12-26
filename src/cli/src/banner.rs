//! Startup banner rendering and locale glyph selection.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::dispatch::{Host, error};

static PRINTED: AtomicBool = AtomicBool::new(false);

// glibc folds the codeset's case and skips punctuation.
fn codeset_is_utf8(codeset: &[u8]) -> bool {
    let mut expected = b"utf8".as_slice();
    for &byte in codeset {
        if !byte.is_ascii_alphanumeric() {
            continue;
        }
        if expected.is_empty() || byte.to_ascii_lowercase() != expected[0] {
            return false;
        }
        expected = &expected[1..];
    }
    expected.is_empty()
}

fn supports_unicode_from(env: &[(Vec<u8>, Vec<u8>)]) -> bool {
    for (_, value) in env {
        if value.is_empty() {
            continue;
        }
        let Some(dot) = value.iter().position(|&byte| byte == b'.') else {
            return false;
        };
        let mut codeset = &value[dot + 1..];
        if let Some(modifier) = codeset.iter().position(|&byte| byte == b'@') {
            codeset = &codeset[..modifier];
        }
        return codeset_is_utf8(codeset);
    }
    false
}

fn suppresses_banner(options: &[&[u8]]) -> bool {
    options.iter().any(|option| matches!(*option, b"--json" | b"--help" | b"-h"))
}

fn render(
    version: &[u8],
    terminal: bool,
    color: bool,
    unicode: bool,
    suppress: bool,
) -> Option<Vec<u8>> {
    if !terminal || suppress {
        return None;
    }
    let (eyes, separator): (&[u8], &[u8]) =
        if unicode { ("(◉,◉)".as_bytes(), " · ".as_bytes()) } else { (b"(o,o)", b" - ") };
    let (tint, bold, reset): (&[u8], &[u8], &[u8]) =
        if color { (b"\x1b[38;2;232;140;42m", b"\x1b[1m", b"\x1b[0m") } else { (b"", b"", b"") };
    let mut out = Vec::new();
    out.extend_from_slice(b"  ");
    out.extend_from_slice(tint);
    out.extend_from_slice(b",___,");
    out.extend_from_slice(reset);
    out.extend_from_slice(b"   ");
    out.extend_from_slice(bold);
    out.extend_from_slice(b"gufo");
    out.extend_from_slice(reset);
    out.push(b' ');
    out.extend_from_slice(version);
    out.extend_from_slice(b"\n  ");
    out.extend_from_slice(tint);
    out.extend_from_slice(eyes);
    out.extend_from_slice(reset);
    out.extend_from_slice(b"   Fast LLM & DiT inference");
    out.extend_from_slice(separator);
    out.extend_from_slice(b"RDNA 3.5\n");
    Some(out)
}

fn environment() -> Vec<(Vec<u8>, Vec<u8>)> {
    ["LC_ALL", "LC_CTYPE", "LANG", "NO_COLOR"]
        .iter()
        .map(|name| {
            let value = std::env::var_os(name)
                .map(|value| value.to_string_lossy().into_owned().into_bytes())
                .unwrap_or_default();
            (name.as_bytes().to_vec(), value)
        })
        .collect()
}

/// Writes the startup banner to standard error once per invocation.
pub(crate) fn print(host: &impl Host, options: &[&[u8]]) {
    if PRINTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let env = environment();
    let no_color =
        env.iter().any(|(name, _)| *name == b"NO_COLOR" && std::env::var_os("NO_COLOR").is_some());
    let unicode = supports_unicode_from(
        &env.iter().filter(|(name, _)| *name != b"NO_COLOR").cloned().collect::<Vec<_>>(),
    );
    if let Some(text) = render(
        host.release_version(),
        host.stderr_is_terminal(),
        !no_color,
        unicode,
        suppresses_banner(options),
    ) {
        error(&[&text]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codeset_matching_ignores_punctuation_and_case() {
        assert!(codeset_is_utf8(b"UTF-8"));
        assert!(codeset_is_utf8(b"utf8"));
        assert!(codeset_is_utf8(b"utf_8"));
        assert!(!codeset_is_utf8(b"UTF8-QQ"));
        assert!(!codeset_is_utf8(b"latin1"));
    }

    #[test]
    fn first_nonempty_locale_variable_controls_unicode() {
        let env = |values: &[(&str, &str)]| {
            values
                .iter()
                .map(|(name, value)| (name.as_bytes().to_vec(), value.as_bytes().to_vec()))
                .collect::<Vec<_>>()
        };
        assert!(supports_unicode_from(&env(&[("LC_ALL", "C.UTF-8")])));
        assert!(!supports_unicode_from(&env(&[("LC_ALL", "C"), ("LANG", "C.UTF-8")])));
        assert!(supports_unicode_from(&env(&[("LC_ALL", ""), ("LANG", "en_US.utf8@mod")])));
        assert!(!supports_unicode_from(&env(&[])));
    }

    #[test]
    fn banner_is_suppressed_for_machine_readable_and_help_options() {
        assert!(suppresses_banner(&[b"--json"]));
        assert!(suppresses_banner(&[b"--help"]));
        assert!(suppresses_banner(&[b"-h"]));
        assert!(!suppresses_banner(&[b"--verbose"]));
    }

    #[test]
    fn rendering_preserves_ascii_and_unicode_forms() {
        let ascii = render(b"1.2.3", true, false, false, false).unwrap();
        assert!(ascii.starts_with(b"  ,___,"));
        assert!(ascii.windows(b"(o,o)".len()).any(|w| w == b"(o,o)"));
        assert!(ascii.windows(b" - RDNA 3.5".len()).any(|w| w == b" - RDNA 3.5"));
        let unicode = render(b"1.2.3", true, false, true, false).unwrap();
        assert!(unicode.windows("(◉,◉)".len()).any(|w| w == "(◉,◉)".as_bytes()));
        assert!(unicode.windows(" · RDNA 3.5".len()).any(|w| w == " · RDNA 3.5".as_bytes()));
        assert!(render(b"1.2.3", true, false, false, true).is_none());
        assert!(render(b"1.2.3", false, false, false, false).is_none());
    }
}
