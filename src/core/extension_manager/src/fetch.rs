//! Fetches a pinned source (extension.cpp `Fetch`). A Git source is cloned
//! into a scratch directory and only its tree is copied: on Windows, files
//! under a fresh .git can stay locked by Git helpers or scanners for a while,
//! so the clone is removed best-effort.

use crate::error::{Result, fail};
use crate::fs;
use crate::host::Host;
use crate::store::Source;
use std::path::Path;

/// Copies the source into `destination`; returns the exact Git revision, or
/// "" for a local directory.
pub fn fetch(
    host: &mut impl Host,
    source: &Source,
    destination: &Path,
    scratch: &Path,
) -> Result<String> {
    if source.kind == "path" {
        host.copy_source(&fs::path(source.location.as_bytes()), destination)?;
        return Ok(String::new());
    }
    let _ = fs::remove_all(scratch);
    let clone_dir = scratch.join("clone");
    let (location, revision) = (source.location.as_bytes(), source.revision.as_bytes());
    let target = fs::bytes(&clone_dir);
    // Exact bytes: line-ending conversion would change the reviewed digest.
    let clone: &[&[u8]] = &[
        b"-c",
        b"core.autocrlf=false",
        b"clone",
        b"--quiet",
        b"--config",
        b"core.autocrlf=false",
        location,
        target,
    ];
    let checkout: &[&[u8]] = &[
        b"-C",
        target,
        b"checkout",
        b"--quiet",
        b"--detach",
        revision,
    ];
    for arguments in [clone, checkout] {
        if let Some(error) = host.run(b"git", arguments)? {
            let detail: &[u8] = if error.is_empty() { b"" } else { b": " };
            return Err(fail(&[
                b"cannot fetch ",
                location,
                b"@",
                revision,
                detail,
                &error,
            ]));
        }
    }
    // Detached: HEAD holds the commit itself.
    let head = fs::read_unchecked(&clone_dir.join(".git").join("HEAD"))?;
    let line = head.split(|&c| c == b'\n').next().unwrap_or(&[]);
    let commit = String::from_utf8_lossy(line).into_owned();
    host.copy_source(&clone_dir, destination)?;
    let _ = fs::remove_all(scratch);
    Ok(commit)
}
