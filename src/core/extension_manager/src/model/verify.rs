//! `gufo model verify` (model.cpp `Verify`).

use super::{installed_ids, name, store};
use crate::config::Config;
use crate::digest;
use crate::error::{Result, fail};
use crate::host::{Host, Stream};
use std::path::Path;

/// `crypto::Sha256FileHex`: 8 MiB reads through the host's SHA-256, into one
/// buffer for every file.
fn sha256_file(host: &mut impl Host, path: &Path, buffer: &mut Vec<u8>) -> Result<Vec<u8>> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Err(fail(&[b"cannot open file for SHA-256"]));
    };
    if buffer.is_empty() {
        buffer.try_reserve_exact(8 << 20)?;
        buffer.resize(8 << 20, 0);
    }
    let hasher = host.sha256_begin()?;
    let read = digest::feed(host, hasher, &mut file, buffer)?;
    let hex = host.sha256_finish(hasher)?;
    match read {
        true => Ok(hex),
        false => Err(fail(&[b"cannot read file for SHA-256"])),
    }
}

pub fn verify(host: &mut impl Host, config: &Config, names: &[&[u8]]) -> Result<i32> {
    let directory = store::directory(config)?;
    let installed = store::read(&directory)?;
    let ids = installed_ids(&installed, names)?;
    let mut buffer = Vec::new();
    let mut status = 0;
    for model in &installed {
        if !ids.is_empty() && !ids.contains(&model.id) {
            continue;
        }
        let mut bad = 0;
        for file in model.components.iter().flat_map(|c| &c.files) {
            let path = directory.join(&model.id).join(&file.path);
            let problem = match std::fs::metadata(&path) {
                Ok(metadata) if !metadata.is_file() => "missing",
                Err(_) => "missing",
                Ok(metadata) if metadata.len() != file.size => "wrong size",
                Ok(_) if sha256_file(host, &path, &mut buffer)? != file.sha256.as_bytes() => {
                    "SHA-256 mismatch"
                }
                Ok(_) => continue,
            };
            say!(host, Out, "{}: {}: {problem}\n", name(model), file.path)?;
            // Install trusts the blobs it finds: drop the damaged one.
            let _ = std::fs::remove_file(store::blob_path(&directory, &file.sha256));
            bad += 1;
        }
        if bad == 0 {
            say!(host, Out, "{}: ok\n", name(model))?;
        } else {
            status = 1;
        }
    }
    if status != 0 {
        host.write(
            Stream::Out,
            b"Run gufo model install <ID> again to repair a model.\n",
        )?;
    }
    Ok(status)
}
