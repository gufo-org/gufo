//! `gufo extension remove` (extension.cpp `Remove`).

use crate::config::Config;
use crate::error::{Result, fail};
use crate::fs;
use crate::host::{Host, Stream, print};
use crate::store;

pub fn remove(host: &mut impl Host, config: &Config, name: &[u8]) -> Result<i32> {
    let directory = store::directory(config)?;
    host.lock_store(&directory)?;
    let mut all = store::read(&directory)?;
    let before = all.len();
    all.retain(|installed| installed.name.as_bytes() != name);
    if all.len() == before {
        return Err(fail(&[b"extension ", name, b" is not installed"]));
    }
    store::write(&directory, &all)?;
    fs::remove_all(&directory.join(fs::path(name)))?;
    print(
        host,
        Stream::Out,
        &[
            b"Removed ",
            name,
            b". Running gufo processes keep it until they exit.\n",
        ],
    )?;
    Ok(0)
}
