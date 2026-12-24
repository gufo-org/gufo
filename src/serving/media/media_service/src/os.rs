//! This crate's OS-specific code: paths as they cross the C interface, and
//! the `std::filesystem` error rules the C++ service relied on. Paths cross
//! as their encoded bytes: native bytes on POSIX, UTF-8 on Windows.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The bytes of `path`.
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

/// `std::error_code::message()` of an OS error: its text without
/// ` (os error N)`.
pub fn message(error: &io::Error) -> String {
    let text = error.to_string();
    text.split(" (os error").next().unwrap_or(&text).to_owned()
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

/// Removes a directory with all it holds, or a file or symlink itself, never
/// a symlink's target. A missing path is no error.
pub fn remove_all(path: &Path) -> io::Result<()> {
    let removed = fs::symlink_metadata(path).and_then(|metadata| {
        let file_type = metadata.file_type();
        if file_type.is_dir() {
            fs::remove_dir_all(path)
        } else if is_directory_link(&file_type) {
            fs::remove_dir(path)
        } else {
            fs::remove_file(path)
        }
    });
    match removed {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        removed => removed,
    }
}
