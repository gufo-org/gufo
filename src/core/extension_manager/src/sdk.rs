//! The SDK installed with this executable, and the build tools it records
//! (store.cpp `LocateSdk`, extension.cpp `Preflight`).

use crate::config::Config;
use crate::error::{Result, fail, parse};
use crate::fields::{array, get_str, member_str, object_member};
use crate::fs;
use crate::host::Host;
use gufo_json::Value;
use std::path::{Path, PathBuf};

pub struct Sdk {
    pub root: PathBuf,
    /// sdk.json.
    pub description: Value,
}

impl Sdk {
    pub fn profile(&self) -> PathBuf {
        self.root.join("profile.cmake")
    }
}

/// $GUFO_SDK_DIR names an SDK packaged separately. Installed: <prefix>/bin/gufo
/// and <prefix>/lib/gufo/sdk. Build tree: the SDK is staged beside gufo.
pub fn locate(config: &Config) -> Result<Sdk> {
    let candidates = match fs::env("GUFO_SDK_DIR") {
        Some(directory) => vec![PathBuf::from(directory)],
        None => {
            let executable = std::env::current_exe().map_err(|error| {
                fail(&[
                    b"cannot determine the executable path: ",
                    error.to_string().as_bytes(),
                ])
            })?;
            let directory = parent(&executable);
            vec![
                parent(&directory).join("lib").join("gufo").join("sdk"),
                directory.join("sdk"),
            ]
        }
    };
    for candidate in candidates {
        if !fs::exists(&candidate.join("sdk.json"))? {
            continue;
        }
        let description = parse(&fs::read_text(&candidate.join("sdk.json"))?)?;
        if member_str(&description, "build_id") != config.build_id {
            return Err(fail(&[
                b"the SDK in ",
                fs::bytes(&candidate),
                b" belongs to another gufo build",
            ]));
        }
        return Ok(Sdk {
            root: candidate,
            description,
        });
    }
    Err(fail(&[
        b"this gufo has no extension SDK: install it with gufo (lib/gufo/sdk) or set GUFO_SDK_DIR",
    ]))
}

/// `path::parent_path`: the root is its own parent.
fn parent(path: &Path) -> PathBuf {
    path.parent().unwrap_or(path).to_path_buf()
}

/// The programs the module build runs.
pub struct Tools {
    pub cmake: Vec<u8>,
    pub generator: String,
    /// Empty unless the generator is Ninja.
    pub make_program: Vec<u8>,
}

fn present(path: &str) -> Result<bool> {
    fs::exists(&fs::path(path.as_bytes()))
}

/// A recorded tool that exists, else `program` found on PATH.
fn resolve(host: &mut impl Host, recorded: &str, program: &[u8]) -> Result<Vec<u8>> {
    if !recorded.is_empty() && present(recorded)? {
        return Ok(recorded.as_bytes().to_vec());
    }
    host.find_executable(program)
}

/// Every tool the module build needs, reported together before any work.
pub fn preflight(host: &mut impl Host, sdk: &Sdk, needs_git: bool) -> Result<Tools> {
    let description = &sdk.description;
    let mut missing: Vec<String> = Vec::new();
    let cmake = resolve(host, member_str(description, "cmake"), b"cmake")?;
    if cmake.is_empty() {
        missing.push("CMake (cmake), version 3.27 or newer".into());
    }
    let generator = member_str(description, "generator").to_owned();
    let mut make_program = Vec::new();
    if generator == "Ninja" {
        make_program = resolve(host, member_str(description, "make_program"), b"ninja")?;
        if make_program.is_empty() {
            missing.push("Ninja (ninja)".into());
        }
    }
    if let Some(compilers) = description
        .get("compilers")
        .filter(|c| c.as_object().is_some())
    {
        for (language, label) in [
            ("c", "C compiler"),
            ("cxx", "C++ compiler"),
            ("hip", "HIP compiler"),
        ] {
            let path = member_str(compilers, language);
            if !path.is_empty() && !present(path)? {
                missing.push(format!("{label} {path}"));
            }
        }
    }
    let device = member_str(description, "hip_device_lib_path");
    if !device.is_empty() && !present(device)? {
        missing.push(format!("ROCm device libraries {device}"));
    }
    if let Some(dependencies) = array(description, "dependencies") {
        for dependency in dependencies {
            let path = get_str(dependency);
            if !path.is_empty() && !present(path)? {
                missing.push(format!("dependency {path}"));
            }
        }
    }
    // The build environment of the host, for toolchains that read it.
    if let Some(environment) = object_member(description, "environment") {
        for (name, value) in environment.members() {
            host.set_env_default(name.as_bytes(), get_str(value).as_bytes())?;
        }
    }
    if needs_git && host.find_executable(b"git")?.is_empty() {
        missing.push("Git (git)".into());
    }
    if !missing.is_empty() {
        let list: String = missing.iter().map(|item| format!("\n  - {item}")).collect();
        return Err(fail(&[
            b"missing build tooling for extension modules of this gufo:",
            list.as_bytes(),
            b"\nModules must be built with the exact toolchain and libraries gufo was built with (",
            fs::bytes(&sdk.profile()),
            b"). Use the environment that built gufo, its `nix develop` shell or the gufo-runtime image.",
        ]));
    }
    Ok(Tools {
        cmake,
        generator,
        make_program,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::host::test::Script;

    fn sdk(description: &str) -> Sdk {
        Sdk {
            root: PathBuf::from("/sdk"),
            description: parse(description.as_bytes()).unwrap(),
        }
    }

    #[test]
    fn reports_every_missing_tool_together() {
        let mut host = Script::default();
        let sdk = sdk(
            r#"{"cmake":"/missing/cmake","generator":"Ninja","compilers":{"c":"/missing/cc","cxx":"","hip":"/missing/hip"},
                "hip_device_lib_path":"/missing/rocm","dependencies":["/missing/dep","",3],
                "environment":{"A":"1","B":2}}"#,
        );
        let Err(Error::Message(message)) = preflight(&mut host, &sdk, true) else {
            panic!("preflight passed");
        };
        assert_eq!(
            String::from_utf8(message).unwrap(),
            "missing build tooling for extension modules of this gufo:\n  - CMake (cmake), version 3.27 or newer\n  - Ninja (ninja)\n  - C compiler /missing/cc\n  - HIP compiler /missing/hip\n  - ROCm device libraries /missing/rocm\n  - dependency /missing/dep\n  - Git (git)\nModules must be built with the exact toolchain and libraries gufo was built with (/sdk/profile.cmake). Use the environment that built gufo, its `nix develop` shell or the gufo-runtime image."
        );
        assert_eq!(
            host.env,
            vec![
                (b"A".to_vec(), b"1".to_vec()),
                (b"B".to_vec(), b"".to_vec())
            ]
        );
    }

    #[test]
    fn finds_tools_on_path() {
        let mut host = Script::default();
        host.executables
            .insert(b"cmake".to_vec(), b"/bin/cmake".to_vec());
        host.executables
            .insert(b"ninja".to_vec(), b"/bin/ninja".to_vec());
        let tools = preflight(&mut host, &sdk(r#"{"generator":"Ninja"}"#), false).unwrap();
        assert_eq!(
            (tools.cmake.as_slice(), tools.make_program.as_slice()),
            (&b"/bin/cmake"[..], &b"/bin/ninja"[..])
        );
        assert_eq!(host.names(), ["find_executable", "find_executable"]);
        let root = fs::scratch("sdk-recorded");
        let recorded = fs::bytes(&root).to_vec();
        let text = format!(
            r#"{{"cmake":"{}","generator":"Unix Makefiles"}}"#,
            root.display()
        );
        let tools = preflight(&mut host, &sdk(&text), false).unwrap();
        assert_eq!(tools.cmake, recorded);
        assert!(tools.make_program.is_empty());
        fs::remove_all(&root).unwrap();
    }
}
