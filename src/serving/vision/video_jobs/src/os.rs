//! This crate's OS-specific code: paths as they cross the C interface, and
//! the `std::filesystem` error rules the C++ service relied on. Paths cross
//! as their encoded bytes: native bytes on POSIX, UTF-8 on Windows, as C++
//! `path::u8string` writes them.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// The bytes of `path`, as C++ reads them back with `PathOf`.
pub fn bytes(path: &Path) -> &[u8] {
    path.as_os_str().as_encoded_bytes()
}

/// The path named by `bytes`.
#[cfg(unix)]
pub fn path(bytes: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
}

/// The path named by `bytes`.
#[cfg(not(unix))]
pub fn path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

/// Seconds since the Unix epoch.
pub fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX))
}

/// `std::filesystem::create_directories`: `fs::create_dir_all`, except that
/// a path naming something other than a directory fails with ENOTDIR on
/// POSIX, as libstdc++ reports it, rather than EEXIST. A dangling symlink
/// still fails with EEXIST.
pub fn create_directories(path: &Path) -> std::io::Result<()> {
    /// ENOTDIR on every POSIX system Gufo builds for.
    const NOT_A_DIRECTORY: i32 = 20;
    match fs::create_dir_all(path) {
        Err(error)
            if cfg!(unix)
                && error.kind() == ErrorKind::AlreadyExists
                && fs::metadata(path).is_ok_and(|metadata| !metadata.is_dir()) =>
        {
            Err(std::io::Error::from_raw_os_error(NOT_A_DIRECTORY))
        }
        result => result,
    }
}

/// `std::filesystem::exists(path, ec)`: a missing path, or one below a file,
/// is absent; any other error fails.
pub fn exists(path: &Path) -> std::io::Result<bool> {
    match fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if absent(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

fn absent(error: &std::io::Error) -> bool {
    // MSVC std::filesystem treats ERROR_INVALID_NAME (123) as absent too.
    matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
        || (cfg!(windows) && error.raw_os_error() == Some(123))
}

/// Whether Windows removes `file_type`, a symlink, as a directory.
#[cfg(windows)]
fn is_directory_link(file_type: &fs::FileType) -> bool {
    use std::os::windows::fs::FileTypeExt;
    file_type.is_symlink_dir()
}

/// Whether Windows removes `file_type`, a symlink, as a directory.
#[cfg(not(windows))]
fn is_directory_link(_: &fs::FileType) -> bool {
    false
}

/// `std::filesystem::remove_all`, errors ignored: a directory with all it
/// holds, or a file or symlink itself, never a symlink's target.
pub fn remove_all(path: &Path) {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return;
    };
    let file_type = metadata.file_type();
    let _ = if file_type.is_dir() {
        fs::remove_dir_all(path)
    } else if is_directory_link(&file_type) {
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    };
}

/// `std::filesystem::remove`, errors ignored: a file or symlink, or an
/// empty directory.
pub fn remove(path: &Path) {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return;
    };
    let file_type = metadata.file_type();
    let _ = if file_type.is_dir() || is_directory_link(&file_type) {
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    };
}
