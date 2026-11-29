//! `gufo model remove` (model.cpp `Remove`).

use super::{Locked, catalog, find_installed, lock, store};
use crate::config::Config;
use crate::error::{Result, fail};
use crate::fs;
use crate::host::{Host, Stream, print};

pub fn remove(host: &mut impl Host, config: &Config, name: &[u8]) -> Result<i32> {
    let Locked {
        directory,
        mut installed,
    } = lock(host, config)?;
    let id = find_installed(&installed, name).map_or(name.to_vec(), |m| m.id.clone().into());
    // Partial downloads of this model go too.
    let mut partials = 0;
    if let Some(model) = catalog::load(host, config, false)?.find(&id) {
        for file in model.components.iter().flat_map(|c| &c.files) {
            for suffix in [".part", ".progress"] {
                let path = directory
                    .join("downloads")
                    .join(file.sha256.clone() + suffix);
                partials += usize::from(std::fs::remove_file(path).is_ok());
            }
        }
    }
    let count = installed.len();
    installed.retain(|m| m.id.as_bytes() != id);
    if installed.len() == count {
        if partials == 0 {
            return Err(fail(&[b"model ", &id, b" is not installed"]));
        }
        print(
            host,
            Stream::Out,
            &[b"Removed the partial download of ", &id, b"\n"],
        )?;
        return Ok(0);
    }
    store::write(&directory, &installed)?;
    fs::remove_all(&directory.join(fs::path(&id)))?;
    store::collect_garbage(&directory, &installed);
    let text = b". Running gufo processes keep its files until they exit.\n";
    print(host, Stream::Out, &[b"Removed ", name, text])?;
    Ok(0)
}
