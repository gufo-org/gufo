//! The job directories: atomic metadata writes, staged uploads, removal,
//! and the checks that keep content inside the storage root and away from
//! symlinks.

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// What a file name holds while it is written, before its rename.
pub const PARTIAL_MARKER: &str = ".gufo-partial-";

/// `std::error_code::message()` of an OS error: its text without
/// ` (os error N)`.
pub fn message(error: &std::io::Error) -> String {
    let text = error.to_string();
    text.split(" (os error").next().unwrap_or(&text).to_owned()
}

/// Whether `candidate` lies strictly below `root`, both canonical: every
/// component of `root` starts it, and at least one more follows.
pub fn is_strict_descendant(root: &Path, candidate: &Path) -> bool {
    let mut candidate = candidate.components();
    root.components().all(|component| candidate.next() == Some(component))
        && candidate.next().is_some()
}

/// The size of `candidate` when it is a regular file, not a symlink, whose
/// canonical path lies strictly inside `storage_root` (itself canonical).
pub fn safe_regular_content(storage_root: &Path, candidate: &Path) -> Option<u64> {
    let metadata = fs::symlink_metadata(candidate).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return None;
    }
    let canonical = fs::canonicalize(candidate).ok()?;
    if !is_strict_descendant(storage_root, &canonical) {
        return None;
    }
    fs::metadata(candidate).ok().map(|metadata| metadata.len())
}

fn next_nonce() -> u64 {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    NONCE.fetch_add(1, Ordering::Relaxed)
}

/// Writes `contents` to a sibling partial file and renames it over `path`,
/// creating the directory first.
pub fn write_atomic(path: &Path, contents: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        crate::os::create_directories(parent)
            .map_err(|error| format!("cannot create video job directory: {}", message(&error)))?;
    }
    let mut partial = path.as_os_str().to_owned();
    partial.push(format!("{PARTIAL_MARKER}{}-{}", std::process::id(), next_nonce()));
    let partial = PathBuf::from(partial);
    let written = fs::File::create(&partial).and_then(|mut file| file.write_all(contents));
    if written.is_err() {
        let _ = fs::remove_file(&partial);
        return Err("cannot write video job metadata".to_owned());
    }
    if let Err(error) = fs::rename(&partial, path) {
        let _ = fs::remove_file(&partial);
        return Err(format!("cannot publish video job metadata: {}", message(&error)));
    }
    Ok(())
}

/// Writes the bytes of an uploaded keyframe or reference to `directory/name`, creating the
/// directory, and returns the file and the bytes' SHA-256 in hex.
pub fn stage_upload(directory: &Path, name: &str, bytes: &[u8]) -> Option<(PathBuf, String)> {
    crate::os::create_directories(directory).ok()?;
    let file = directory.join(name);
    fs::File::create(&file).and_then(|mut output| output.write_all(bytes)).ok()?;
    Some((file, sha256_hex(bytes)))
}

/// The SHA-256 of `bytes` in lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = gufo_crypto::sha256::Sha256::new();
    let digest = hash.update(bytes).and_then(|()| hash.finish()).unwrap_or([0; 32]);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(char::from(b"0123456789abcdef"[usize::from(byte >> 4)]));
        hex.push(char::from(b"0123456789abcdef"[usize::from(byte & 0xf)]));
    }
    hex
}
