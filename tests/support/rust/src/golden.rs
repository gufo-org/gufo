use std::path::Path;

/// Compares `text` with the recorded file at `path`, line by line. With
/// `GUFO_GOLDEN_WRITE=1` it writes the file instead and fails, so that no run
/// passes without comparing. Write one only for an intended change of
/// behavior, and list the differences in the pull request.
pub fn golden(path: impl AsRef<Path>, text: &str) {
    let path = path.as_ref();
    if std::env::var_os("GUFO_GOLDEN_WRITE").is_some_and(|value| value == "1") {
        std::fs::write(path, text).unwrap();
        panic!("wrote {}; run again without GUFO_GOLDEN_WRITE", path.display());
    }
    let recorded = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    // Git may check files out with CRLF on Windows.
    if let Some(difference) = difference(&recorded.replace("\r\n", "\n"), text) {
        panic!("{}:{difference}", path.display());
    }
}

/// The first line that differs, with its number.
fn difference(recorded: &str, text: &str) -> Option<String> {
    let (mut recorded, mut got) = (recorded.split('\n'), text.split('\n'));
    for number in 1.. {
        match (recorded.next(), got.next()) {
            (None, None) => break,
            (recorded, got) if recorded == got => {}
            (recorded, got) => {
                let shown = |line: Option<&str>| line.unwrap_or("<end>").to_owned();
                let (recorded, got) = (shown(recorded), shown(got));
                return Some(format!("{number} differs\n recorded: {recorded}\n      got: {got}"));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TempDir;

    #[test]
    fn the_first_line_that_differs_is_named() {
        assert_eq!(difference("a\nb\n", "a\nb\n"), None);
        let changed = difference("a\nb\n", "a\nc\n").unwrap();
        assert_eq!(changed, "2 differs\n recorded: b\n      got: c");
        assert!(difference("a\n", "a\nb\n").unwrap().starts_with("2 differs\n recorded: \n"));
        assert!(difference("a\nb", "a").unwrap().ends_with("got: <end>"));
    }

    #[test]
    fn a_file_with_windows_line_ends_compares_equal() {
        let directory = TempDir::new("golden");
        golden(directory.write("crlf", "a\r\nb\r\n"), "a\nb\n");
    }

    #[test]
    #[should_panic(expected = "cannot read")]
    fn a_missing_file_fails() {
        golden(TempDir::new("golden").join("missing"), "a");
    }
}
