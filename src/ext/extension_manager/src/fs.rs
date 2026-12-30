//! The `std::filesystem` rules the C++ command relied on, over Rust std. A
//! path that is missing, or under a file (`NotADirectory`), is absent; any
//! other OS error fails, as the throwing overloads did, with
//! `<action> <path>: <error>`. Paths cross the C interface as their encoded
//! bytes: native bytes on POSIX, UTF-8 on Windows.

use crate::error::{Error, Result, fail};
use std::ffi::OsString;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The bytes of `path`, exactly as POSIX names it.
pub fn bytes(path: &Path) -> &[u8] {
    path.as_os_str().as_encoded_bytes()
}

/// The path named by `bytes`, which C++ wrote from `path::u8string`.
#[cfg(unix)]
pub fn path(bytes: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
}

/// The path named by `bytes`, which C++ wrote from `path::u8string`.
#[cfg(not(unix))]
pub fn path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

/// `path::make_preferred`: each `/` becomes the platform's separator.
pub fn preferred(path: PathBuf) -> PathBuf {
    match std::path::MAIN_SEPARATOR {
        '/' => path,
        separator => PathBuf::from(path.to_string_lossy().replace('/', &separator.to_string())),
    }
}

/// A set, nonempty environment variable, as `std::getenv` and `*value`
/// checked it.
pub fn env(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|value| !value.is_empty())
}

fn os_error(action: &[u8], paths: &[&Path], error: &std::io::Error) -> Error {
    let names: Vec<&[u8]> = paths.iter().map(|path| bytes(path)).collect();
    let error = error.to_string();
    fail(&[action, b" ", &names.join(&b" to "[..]), b": ", error.as_bytes()])
}

fn absent(error: &std::io::Error) -> bool {
    // On Windows, MSVC std::filesystem::status treats ERROR_INVALID_NAME (123)
    // as absent (e.g. when probing a URL like "https://..." as a local file).
    matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
        || (cfg!(windows) && error.raw_os_error() == Some(123))
}

/// `fs::status(path)`, following symlinks; `None` when absent.
fn status(path: &Path) -> Result<Option<std::fs::Metadata>> {
    match std::fs::metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if absent(&error) => Ok(None),
        Err(error) => Err(os_error(b"cannot access", &[path], &error)),
    }
}

/// `fs::exists(path)`.
pub fn exists(path: &Path) -> Result<bool> {
    Ok(status(path)?.is_some())
}

/// `fs::is_regular_file(path)`, following symlinks.
pub fn is_regular_file(path: &Path) -> Result<bool> {
    Ok(status(path)?.is_some_and(|metadata| metadata.is_file()))
}

/// `fs::is_directory(path, ec)`: any error reads as false.
pub fn is_directory(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_dir())
}

/// Repeats `operation` while another process still has a file of the tree open.
/// On Windows an antivirus scan of a new binary, or a build helper that has
/// not exited yet, blocks a removal or a rename for a moment.
fn settled(operation: impl Fn() -> std::io::Result<()>) -> std::io::Result<()> {
    const WAIT: Duration = Duration::from_secs(5);
    // ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_DIR_NOT_EMPTY.
    const HELD: [i32; 3] = [5, 32, 145];
    let started = Instant::now();
    loop {
        let result = operation();
        let Err(error) = &result else { return result };
        let held = cfg!(windows) && error.raw_os_error().is_some_and(|code| HELD.contains(&code));
        if !held || started.elapsed() >= WAIT {
            return result;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `fs::remove_all(path)`: a missing path is no error, and a symlink is
/// removed, not followed.
pub fn remove_all(path: &Path) -> Result<()> {
    let result = match std::fs::symlink_metadata(path) {
        Err(error) if absent(&error) => return Ok(()),
        Err(error) => Err(error),
        Ok(metadata) if metadata.is_dir() => settled(|| std::fs::remove_dir_all(path)),
        Ok(_) => std::fs::remove_file(path),
    };
    result.map_err(|error| os_error(b"cannot remove", &[path], &error))
}

/// `fs::create_directories(path)`.
pub fn create_directories(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path).map_err(|error| os_error(b"cannot create", &[path], &error))
}

/// `fs::rename(from, to)`.
pub fn rename(from: &Path, to: &Path) -> Result<()> {
    settled(|| std::fs::rename(from, to))
        .map_err(|error| os_error(b"cannot rename", &[from, to], &error))
}

/// `fs::copy_file(from, to, overwrite_existing)`.
pub fn copy_file(from: &Path, to: &Path) -> Result<()> {
    match std::fs::copy(from, to) {
        Ok(_) => Ok(()),
        Err(error) => Err(os_error(b"cannot copy", &[from, to], &error)),
    }
}

/// What `std::ifstream` and `rdbuf` read: `None` when the file cannot be
/// opened, else the bytes before any read error.
fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Ok(None);
    };
    let mut text = Vec::new();
    match file.read_to_end(&mut text) {
        Err(error) if error.kind() == ErrorKind::OutOfMemory => Err(Error::NoMemory),
        _ => Ok(Some(text)),
    }
}

/// store.cpp's `ReadText`: `cannot read <path>` when the file cannot be
/// opened.
pub fn read_text(path: &Path) -> Result<Vec<u8>> {
    read(path)?.ok_or_else(|| fail(&[b"cannot read ", bytes(path)]))
}

/// A file read without a failure check, as `FetchIndex` and `getline` read:
/// empty when it cannot be opened.
pub fn read_unchecked(path: &Path) -> Result<Vec<u8>> {
    Ok(read(path)?.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_testing::TempDir;

    #[test]
    fn absence_follows_fs_status() {
        let root = TempDir::new("absence");
        let file = root.join("file");
        std::fs::write(&file, b"x").unwrap();
        assert!(exists(&file).unwrap());
        assert!(!exists(&root.join("missing")).unwrap());
        assert!(!exists(&file.join("under")).unwrap(), "NotADirectory is absent");
        assert!(is_regular_file(&file).unwrap());
        assert!(!is_regular_file(&root).unwrap());
        assert!(is_directory(&root) && !is_directory(&file));
        remove_all(&root.join("missing")).unwrap();
        remove_all(&file.join("under")).unwrap();
        std::fs::create_dir_all(root.join("tree/a")).unwrap();
        std::fs::write(root.join("tree/a/b"), b"x").unwrap();
        remove_all(&root.join("tree")).unwrap();
        assert!(!exists(&root.join("tree")).unwrap());
        remove_all(&root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_briefly_held_file_delays_rename_and_removal() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = TempDir::new("held");
        let (from, to) = (root.join("from"), root.join("to"));
        std::fs::create_dir(&from).unwrap();
        std::fs::write(from.join("module"), b"x").unwrap();
        // FILE_SHARE_READ | FILE_SHARE_WRITE: others may not delete the file.
        let hold = |path: PathBuf| {
            let file = std::fs::OpenOptions::new().read(true).share_mode(3).open(path).unwrap();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                drop(file);
            })
        };
        let held = hold(from.join("module"));
        rename(&from, &to).unwrap();
        held.join().unwrap();
        let held = hold(to.join("module"));
        remove_all(&to).unwrap();
        held.join().unwrap();
        assert!(!exists(&to).unwrap());
    }

    #[test]
    fn reads_keep_the_cpp_messages() {
        let root = TempDir::new("reads");
        let missing = root.join("missing");
        assert_eq!(
            read_text(&missing),
            Err(Error::Message([b"cannot read ", bytes(&missing)].concat()))
        );
        assert_eq!(read_unchecked(&missing).unwrap(), b"");
        std::fs::write(root.join("text"), b"abc").unwrap();
        assert_eq!(read_text(&root.join("text")).unwrap(), b"abc");
        #[cfg(unix)]
        assert_eq!(read_text(&root).unwrap(), b"", "a directory opens, then reads nothing");
        remove_all(&root).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn paths_keep_their_bytes() {
        let raw = b"/tmp/\xff\xfe";
        assert_eq!(bytes(&path(raw)), raw);
    }
}
