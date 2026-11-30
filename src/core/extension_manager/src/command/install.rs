//! `gufo extension install` and the install step `update` shares
//! (extension.cpp `Install`, `Perform`, `CheckSdkDependencies`).

use crate::build::{self, Target};
use crate::config::Config;
use crate::digest;
use crate::error::{Error, Result, fail};
use crate::fetch::fetch;
use crate::fields::{array, get_str, member_str};
use crate::fs;
use crate::host::{Host, Stream, print};
use crate::index;
use crate::sdk::{self, Sdk, Tools};
use crate::source::{self, Request, describe, is_name};
use crate::store::{self, Installed, Source};
use std::path::Path;

/// Everything the steps share: the SDK, its tools and the locked store.
pub struct Session<'a> {
    pub config: &'a Config,
    pub sdk: &'a Sdk,
    pub tools: &'a Tools,
    pub directory: &'a Path,
}

/// Refuses, before building, a dependency the SDK's gufo does not build in.
pub fn check_sdk_dependencies(host: &mut impl Host, sdk: &Sdk, manifest: &[u8]) -> Result<()> {
    let description = &sdk.description;
    let mut available = Vec::new();
    if let Some(names) = array(description, "host_extensions") {
        for name in names {
            available.try_reserve(1)?;
            available.push(get_str(name).to_owned());
        }
    }
    let unavailable = description
        .get("host_extensions_unavailable")
        .and_then(|reason| reason.as_str())
        .unwrap_or("");
    host.check_dependencies(manifest, &available, unavailable.as_bytes())
}

/// Fetches, checks, builds and records one extension; the store is locked.
/// A registry release must match its reviewed digest before anything builds.
pub fn perform(
    host: &mut impl Host,
    session: &Session,
    source: &Source,
    replace_builtin: bool,
    expected_digest: &str,
) -> Result<Installed> {
    let directory = session.directory;
    let staging = directory.join(".staging");
    fs::remove_all(&staging)?;
    let pinned = staging.join("source");
    let mut installed = Installed {
        source: source.clone(),
        ..Installed::default()
    };
    installed.source.revision = fetch(host, source, &pinned, &directory.join(".fetch"))?;
    let (manifest, manifest_text) = store::manifest(&pinned)?;
    installed.name = member_str(&manifest, "name").to_owned();
    installed.version = member_str(&manifest, "version").to_owned();
    installed.replace_builtin = replace_builtin;
    let name = installed.name.clone();
    if !is_name(name.as_bytes()) {
        return Err(fail(&[b"invalid extension name '", name.as_bytes(), b"'"]));
    }
    installed.digest = digest::tree(host, &pinned)?;
    if !expected_digest.is_empty() && installed.digest != expected_digest {
        return Err(fail(&[
            name.as_bytes(),
            b" at ",
            installed.source.revision.as_bytes(),
            b" does not match its reviewed release: sha256 ",
            installed.digest.as_bytes(),
            b", the registry lists ",
            expected_digest.as_bytes(),
        ]));
    }

    let builtin = host
        .builtin_extensions()?
        .iter()
        .any(|(builtin, _)| *builtin == name);
    if builtin && !replace_builtin {
        return Err(fail(&[
            name.as_bytes(),
            b" is built into this gufo; pass --replace-builtin to replace it",
        ]));
    }
    if !builtin && replace_builtin {
        return Err(fail(&[
            b"--replace-builtin: this gufo has no built-in ",
            name.as_bytes(),
        ]));
    }
    let ignore: &[u8] = if replace_builtin {
        name.as_bytes()
    } else {
        b""
    };
    host.check_conflicts_builtin(&manifest_text, ignore)?;
    check_sdk_dependencies(host, session.sdk, &manifest_text)?;
    let mut all = store::read(directory)?;
    for other in &all {
        if other.name != name {
            let text = store::manifest_text(&store::source_directory(directory, &other.name))?;
            host.check_conflicts_installed(&manifest_text, &text)?;
        }
    }

    let build_id = host.module_build_id(&manifest_text)?;
    let file = fs::path(&[&build_id[..], session.config.module_suffix.as_bytes()].concat());
    let module = staging.join("modules").join(file);
    let target = Target {
        source: &pinned,
        name: &name,
        build: &staging.join("build"),
        module: &module,
    };
    build::build(host, session.config, session.sdk, session.tools, &target)?;
    host.verify_module(&module)?;

    fs::remove_all(&directory.join(&name))?;
    fs::rename(&staging, &directory.join(&name))?;
    all.retain(|other| other.name != name);
    all.try_reserve(1)?;
    all.push(installed.clone());
    store::write(directory, &all)?;
    Ok(installed)
}

pub fn install(host: &mut impl Host, config: &Config, mut request: Request) -> Result<i32> {
    let mut expected_digest = String::new();
    if !request.registry_name.is_empty() {
        let index = index::fetch(host)?;
        let release = index::resolve(
            &index,
            &request.registry_name,
            &request.registry_version,
            config,
        )
        .map_err(|why| Error::Message(why.into_bytes()))?;
        print(
            host,
            Stream::Err,
            &[
                b"Installing ",
                release.name.as_bytes(),
                b" ",
                release.version.as_bytes(),
                b", reviewed at ",
                release.revision.as_bytes(),
                b", from ",
                &index::location(),
                b"\n",
            ],
        )?;
        request.source = Source {
            kind: "registry".into(),
            location: release.source,
            revision: release.revision,
        };
        expected_digest = release.digest;
    }
    let sdk = sdk::locate(config)?;
    let tools = sdk::preflight(host, &sdk, request.source.kind != "path")?;
    if request.source.kind != "registry" && !source::confirm(host, &request)? {
        host.write(Stream::Err, b"Not installed.\n")?;
        return Ok(1);
    }
    let directory = store::directory(config)?;
    host.lock_store(&directory)?;
    let session = Session {
        config,
        sdk: &sdk,
        tools: &tools,
        directory: &directory,
    };
    let installed = perform(
        host,
        &session,
        &request.source,
        request.replace_builtin,
        &expected_digest,
    )?;
    print(
        host,
        Stream::Out,
        &[
            b"Installed ",
            installed.name.as_bytes(),
            b" ",
            installed.version.as_bytes(),
            b" (",
            &describe(&installed),
            b")\n",
        ],
    )?;
    Ok(0)
}
