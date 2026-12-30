//! Builds one extension module through the SDK (extension.cpp `Build`, `Run`).

use crate::config::Config;
use crate::error::{Result, fail};
use crate::fs;
use crate::host::Host;
use crate::sdk::{Sdk, Tools};
use std::path::Path;

fn run(host: &mut impl Host, tools: &Tools, arguments: &[&[u8]], what: &[&[u8]]) -> Result<()> {
    let Some(error) = host.run(&tools.cmake, arguments)? else {
        return Ok(());
    };
    let detail: &[u8] = if error.is_empty() { b"" } else { b": " };
    Err(fail(&[&what.concat(), b" failed", detail, &error]))
}

/// One module to build: `name` from `source`, in `build`, into `module`.
pub struct Target<'a> {
    pub source: &'a Path,
    pub name: &'a str,
    pub build: &'a Path,
    pub module: &'a Path,
}

/// Builds the target, leaving no build tree behind.
pub fn build(
    host: &mut impl Host,
    config: &Config,
    sdk: &Sdk,
    tools: &Tools,
    target: &Target,
) -> Result<()> {
    let (build, name) = (target.build, target.name.as_bytes());
    remove_tree(build)?;
    let profile = sdk.profile();
    let directories = [b"-DGUFO_EXTENSION_DIRS=", fs::bytes(target.source)].concat();
    let modules = [b"-DGUFO_EXTENSION_MODULES=", name].concat();
    let make_program = [b"-DCMAKE_MAKE_PROGRAM=", &tools.make_program[..]].concat();
    let mut configure: Vec<&[u8]> = vec![
        b"-S",
        fs::bytes(&sdk.root),
        b"-B",
        fs::bytes(build),
        b"-G",
        tools.generator.as_bytes(),
        b"-C",
        fs::bytes(&profile),
        &directories,
        &modules,
    ];
    if !tools.make_program.is_empty() {
        configure.push(&make_program);
    }
    run(host, tools, &configure, &[b"configuring extension ", name])?;
    let module_target = [b"gufo_ext_module_", name].concat();
    let arguments: &[&[u8]] = &[b"--build", fs::bytes(build), b"--target", &module_target];
    run(host, tools, arguments, &[b"building extension ", name])?;
    let file = fs::path(&[b"gufo-ext-", name, config.module_suffix.as_bytes()].concat());
    let built = build.join("extension-modules").join(file);
    if let Some(parent) = target.module.parent() {
        fs::create_directories(parent)?;
    }
    fs::copy_file(&built, target.module)?;
    remove_tree(build)
}

/// `fs::remove_all` with brief retries. On Windows a handle can outlive the
/// process that opened it by a moment — an antivirus minifilter finishing a
/// scan of a just-built binary, a package helper still shutting down — and a
/// build tree that outlives the install is only wasted disk, so wait out the
/// lock before failing.
fn remove_tree(path: &Path) -> Result<()> {
    for attempt in 0..50 {
        match fs::remove_all(path) {
            Ok(()) => return Ok(()),
            Err(error) if attempt == 49 => return Err(error),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
    }
    unreachable!()
}
