//! The reports `gufo video` writes beside its output.

use std::fs;
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use crate::args::os_string;

/// The message of an OS error, without ` (os error N)`.
fn message(error: &std::io::Error) -> String {
    let text = error.to_string();
    text.split(" (os error").next().unwrap_or(&text).to_owned()
}

/// The directory part of `path`: up to its last separator, so that a name
/// ending in one is itself the directory.
fn directory(path: &[u8]) -> &[u8] {
    let separator = |byte: &u8| std::path::is_separator(char::from(*byte));
    path.iter().rposition(separator).map_or(b"", |end| &path[..end])
}

/// `fs::create_dir_all`, except that on POSIX what stands in the directory's
/// place gives its own error rather than EEXIST: ENOTDIR for a file, ELOOP for
/// a loop of links.
fn create_directories(path: &Path) -> std::io::Result<()> {
    /// ENOTDIR on every POSIX system Gufo builds for.
    const NOT_A_DIRECTORY: i32 = 20;
    let result = fs::create_dir_all(path);
    match &result {
        Err(error) if cfg!(unix) && error.kind() == ErrorKind::AlreadyExists => {
            match fs::metadata(path) {
                Ok(metadata) if !metadata.is_dir() => {
                    Err(std::io::Error::from_raw_os_error(NOT_A_DIRECTORY))
                }
                Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
                _ => result,
            }
        }
        _ => result,
    }
}

/// Writes `contents` to a file beside `path` and renames it over `path`,
/// creating the directory first.
pub(crate) fn write(path: &[u8], contents: &[u8]) -> Result<(), String> {
    let parent = directory(path);
    if !parent.is_empty() {
        create_directories(Path::new(&os_string(parent)))
            .map_err(|error| format!("cannot create H3 report directory: {}", message(&error)))?;
    }
    let path = PathBuf::from(os_string(path));
    let mut partial = path.clone().into_os_string();
    partial.push(format!(".gufo-partial-{}", std::process::id()));
    let partial = PathBuf::from(partial);
    let written = fs::File::create(&partial).and_then(|mut file| file.write_all(contents));
    if written.is_err() {
        let _ = fs::remove_file(&partial);
        return Err("cannot write H3 report".to_owned());
    }
    fs::rename(&partial, &path).map_err(|_| {
        // The message is that of the removal, "Success" when it worked.
        let removed = fs::remove_file(&partial).err();
        let error = removed.unwrap_or_else(|| std::io::Error::from_raw_os_error(0));
        format!("cannot publish H3 report: {}", message(&error))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_into_a_new_directory_and_names_failures() {
        let root = std::env::temp_dir().join(format!("gufo-video-report-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let name = |path: &str| root.join(path).to_string_lossy().into_owned().into_bytes();
        assert_eq!(write(&name("a/b/r.json"), b"one"), Ok(()));
        assert_eq!(write(&name("a/b/r.json"), b"two"), Ok(()));
        assert_eq!(fs::read(root.join("a/b/r.json")).unwrap(), b"two");
        assert_eq!(fs::read_dir(root.join("a/b")).unwrap().count(), 1);
        // A directory in the report's place, and a file in the directory's.
        let error = write(&name("a/b"), b"x").unwrap_err();
        assert!(error.starts_with("cannot publish H3 report: "), "{error}");
        assert!(!error.contains("os error"), "{error}");
        assert_eq!(fs::read_dir(root.join("a")).unwrap().count(), 1);
        let error = write(&name("a/b/r.json/x"), b"x").unwrap_err();
        if cfg!(unix) {
            assert_eq!(error, "cannot create H3 report directory: Not a directory");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("loop", root.join("loop")).unwrap();
            assert_eq!(
                write(&name("loop/r.json"), b"x").unwrap_err(),
                "cannot create H3 report directory: Too many levels of symbolic links"
            );
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_directory_ends_at_the_last_separator() {
        assert_eq!(directory(b"r.json"), b"");
        assert_eq!(directory(b"a/b/r.json"), b"a/b");
        assert_eq!(directory(b"a/b/"), b"a/b");
        assert_eq!(directory(b"/r.json"), b"");
    }
}
