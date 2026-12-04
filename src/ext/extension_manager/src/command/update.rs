//! `gufo extension update` (extension.cpp `Update`): a registry install
//! moves to its newest reviewed release this gufo supports, and every
//! extension without a module for this gufo's build identity is built from
//! its pinned source.

use super::install::{Session, check_sdk_dependencies, perform};
use super::list::warn_unlisted;
use crate::build::{self, Target};
use crate::config::Config;
use crate::error::{Result, fail};
use crate::fs;
use crate::host::{Host, Stream, print};
use crate::index::{self, Release};
use crate::sdk;
use crate::source::describe;
use crate::store::{self, Installed, Source};
use crate::version;
use std::path::PathBuf;

pub fn update(host: &mut impl Host, config: &Config, names: &[&[u8]]) -> Result<i32> {
    let directory = store::directory(config)?;
    host.lock_store(&directory)?;
    let all = store::read(&directory)?;
    for &name in names {
        if !all.iter().any(|installed| installed.name.as_bytes() == name) {
            return Err(fail(&[b"extension ", name, b" is not installed"]));
        }
    }
    let mut index = None;
    let mut upgrades: Vec<(&Installed, Release)> = Vec::new();
    let mut stale: Vec<&Installed> = Vec::new();
    for installed in &all {
        if !names.is_empty() && !names.contains(&installed.name.as_bytes()) {
            continue;
        }
        let mut unlisted = false;
        if installed.source.kind == "registry" {
            let index = match &index {
                Some(index) => index,
                None => index.insert(index::fetch(host)?),
            };
            if let Ok(release) = index::resolve(index, &installed.name, "", config) {
                if version::newer(release.version.as_bytes(), installed.version.as_bytes()) {
                    upgrades.push((installed, release));
                    continue;
                }
            }
            unlisted = !index::lists_release(index, &installed.name, &installed.source.revision);
        }
        if unlisted {
            // Not "up to date": nothing listed replaces it. A missing module
            // is still rebuilt from the pinned source.
            warn_unlisted(host, installed.name.as_bytes(), installed.version.as_bytes())?;
        }
        let module = store::installed_module_path(host, config, &directory, &installed.name)?;
        if fs::exists(&module)? {
            if unlisted {
                continue;
            }
            print(
                host,
                Stream::Out,
                &[
                    installed.name.as_bytes(),
                    b" ",
                    installed.version.as_bytes(),
                    b" is up to date\n",
                ],
            )?;
        } else {
            stale.push(installed);
        }
    }
    if upgrades.is_empty() && stale.is_empty() {
        return Ok(0);
    }
    let sdk = sdk::locate(config)?;
    let tools = sdk::preflight(host, &sdk, !upgrades.is_empty())?;
    let session = Session { config, sdk: &sdk, tools: &tools, directory: &directory };
    for (installed, release) in &upgrades {
        let source = Source {
            kind: "registry".into(),
            location: release.source.clone(),
            revision: release.revision.clone(),
        };
        let updated = perform(host, &session, &source, installed.replace_builtin, &release.digest)?;
        print(
            host,
            Stream::Out,
            &[
                b"Updated ",
                installed.name.as_bytes(),
                b" ",
                installed.version.as_bytes(),
                b" to ",
                updated.version.as_bytes(),
                b" (",
                &describe(&updated),
                b")\n",
            ],
        )?;
    }
    for installed in stale {
        let source = store::source_directory(&directory, &installed.name);
        check_sdk_dependencies(host, &sdk, &store::manifest_text(&source)?)?;
        let module = store::installed_module_path(host, config, &directory, &installed.name)?;
        let mut pending = module.clone().into_os_string();
        pending.push(".new");
        let pending = PathBuf::from(pending);
        let target = Target {
            source: &source,
            name: &installed.name,
            build: &directory.join(&installed.name).join("build"),
            module: &pending,
        };
        build::build(host, config, &sdk, &tools, &target)?;
        host.verify_module(&pending)?;
        fs::rename(&pending, &module)?;
        print(
            host,
            Stream::Out,
            &[
                b"Updated ",
                installed.name.as_bytes(),
                b" ",
                installed.version.as_bytes(),
                b" for this gufo\n",
            ],
        )?;
    }
    Ok(0)
}
