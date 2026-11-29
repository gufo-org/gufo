//! What the command asks of C++ (`GufoExtensionHost`): console output, the
//! platform facilities std lacks or spells differently, SHA-256, the HTTPS
//! transport, module loading and the extension registry. A host
//! `std::exception` comes back as `Error::Message` with its `what()`.

use crate::error::Result;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// `std::cout`.
    Out = 1,
    /// `std::cerr`.
    Err = 2,
}

pub trait Host {
    fn write(&mut self, stream: Stream, text: &[u8]) -> Result<()>;
    /// Writes `prompt` to `std::cerr` and reads one line from `std::cin`;
    /// `None` when standard input is not a terminal.
    fn ask(&mut self, prompt: &[u8]) -> Result<Option<Vec<u8>>>;
    /// `SetEnv(name, value)` when `name` is unset; a refused name is ignored.
    fn set_env_default(&mut self, name: &[u8], value: &[u8]) -> Result<()>;
    /// `fs::canonical(path)`.
    fn canonical(&mut self, path: &Path) -> Result<Vec<u8>>;
    /// Copies a source tree without `.git`, keeping symlinks.
    fn copy_source(&mut self, from: &Path, to: &Path) -> Result<()>;
    /// Creates `directory` and locks it until the host is destroyed.
    fn lock_store(&mut self, directory: &Path) -> Result<()>;
    /// `FindExecutable(name)`; empty when not found.
    fn find_executable(&mut self, name: &[u8]) -> Result<Vec<u8>>;
    /// `RunInherited`: `None` when the program exits with 0, else the error
    /// it reported, empty for a nonzero exit status.
    fn run(&mut self, program: &[u8], arguments: &[&[u8]]) -> Result<Option<Vec<u8>>>;
    /// The body at an HTTPS `url`, at most 16 MiB.
    fn http_get(&mut self, url: &[u8]) -> Result<Vec<u8>>;
    fn sha256_begin(&mut self) -> Result<u64>;
    fn sha256_update(&mut self, hasher: u64, data: &[u8]) -> Result<()>;
    /// The lower-case hex digest; the hasher ends.
    fn sha256_finish(&mut self, hasher: u64) -> Result<Vec<u8>>;
    /// `ModuleBuildId` of the manifest with these bytes.
    fn module_build_id(&mut self, manifest: &[u8]) -> Result<Vec<u8>>;
    /// The built-in extensions, name and version, in registration order.
    fn builtin_extensions(&mut self) -> Result<Vec<(String, String)>>;
    /// `CheckConflicts(builtins, manifest, ignore)`.
    fn check_conflicts_builtin(&mut self, manifest: &[u8], ignore: &[u8]) -> Result<()>;
    /// `CheckConflicts(manifest, other)`.
    fn check_conflicts_installed(&mut self, manifest: &[u8], other: &[u8]) -> Result<()>;
    /// `CheckDependencies(manifest, available, unavailable)`.
    fn check_dependencies(
        &mut self,
        manifest: &[u8],
        available: &[String],
        unavailable: &[u8],
    ) -> Result<()>;
    /// `extension_modules::Verify(path)`.
    fn verify_module(&mut self, path: &Path) -> Result<()>;
}

/// Writes the concatenated parts.
pub fn print(host: &mut impl Host, stream: Stream, parts: &[&[u8]]) -> Result<()> {
    host.write(stream, &parts.concat())
}

#[cfg(test)]
pub mod test {
    //! A scripted host over a temporary directory: it records each call,
    //! keeps the console output and fakes Git, CMake and SHA-256.
    use super::*;
    use crate::error::{Error, fail};
    use crate::fs;
    use std::collections::{HashMap, VecDeque};
    use std::path::PathBuf;

    #[derive(Default)]
    pub struct Script {
        pub calls: Vec<String>,
        pub out: Vec<u8>,
        pub err: Vec<u8>,
        /// Console order: (stream, text).
        pub console: Vec<(Stream, Vec<u8>)>,
        pub answers: VecDeque<Option<Vec<u8>>>,
        pub executables: HashMap<Vec<u8>, Vec<u8>>,
        pub builtins: Vec<(String, String)>,
        pub bodies: HashMap<Vec<u8>, Vec<u8>>,
        /// The tree a Git clone checks out, and its `.git/HEAD`.
        pub repository: Option<PathBuf>,
        pub head: Vec<u8>,
        /// Callback names that fail, with the error each returns.
        pub failures: HashMap<&'static str, Error>,
        /// Exit statuses of `run`, by the first argument.
        pub statuses: HashMap<Vec<u8>, i32>,
        pub env: Vec<(Vec<u8>, Vec<u8>)>,
        pub hashers: Vec<Vec<u8>>,
        pub locks: usize,
    }

    impl Script {
        fn call(&mut self, name: &'static str, detail: &[u8]) -> Result<()> {
            self.calls
                .push(format!("{name} {}", String::from_utf8_lossy(detail)));
            match self.failures.get(name) {
                Some(error) => Err(error.clone()),
                None => Ok(()),
            }
        }

        pub fn names(&self) -> Vec<&str> {
            self.calls
                .iter()
                .map(|call| call.split(' ').next().unwrap_or(""))
                .collect()
        }

        pub fn out_text(&self) -> String {
            String::from_utf8_lossy(&self.out).into_owned()
        }

        pub fn err_text(&self) -> String {
            String::from_utf8_lossy(&self.err).into_owned()
        }
    }

    fn copy_tree(from: &Path, to: &Path, top: bool) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            if top && entry.file_name() == ".git" {
                continue;
            }
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target, false);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    /// A stand-in digest: the length and a hash of what was fed, in hex.
    fn fake_digest(data: &[u8]) -> Vec<u8> {
        let mut state: u64 = 0xcbf2_9ce4_8422_2325;
        for &byte in data {
            state = (state ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        format!(
            "{:032x}{state:016x}{:016x}",
            data.len(),
            state.rotate_left(17)
        )
        .into_bytes()
    }

    impl Host for Script {
        fn write(&mut self, stream: Stream, text: &[u8]) -> Result<()> {
            self.call("write", &[])?;
            self.calls.pop();
            match stream {
                Stream::Out => self.out.extend_from_slice(text),
                Stream::Err => self.err.extend_from_slice(text),
            }
            self.console.push((stream, text.to_vec()));
            Ok(())
        }

        fn ask(&mut self, prompt: &[u8]) -> Result<Option<Vec<u8>>> {
            self.call("ask", prompt)?;
            let answer = self.answers.pop_front().unwrap_or(None);
            if answer.is_some() {
                self.err.extend_from_slice(prompt);
                self.console.push((Stream::Err, prompt.to_vec()));
            }
            Ok(answer)
        }

        fn set_env_default(&mut self, name: &[u8], value: &[u8]) -> Result<()> {
            self.call("set_env", name)?;
            self.env.push((name.to_vec(), value.to_vec()));
            Ok(())
        }

        fn canonical(&mut self, path: &Path) -> Result<Vec<u8>> {
            self.call("canonical", fs::bytes(path))?;
            match std::fs::canonicalize(path) {
                Ok(path) => Ok(fs::bytes(&path).to_vec()),
                Err(_) => Err(fail(&[b"canonical failed"])),
            }
        }

        fn copy_source(&mut self, from: &Path, to: &Path) -> Result<()> {
            self.call("copy_source", fs::bytes(from))?;
            copy_tree(from, to, true);
            Ok(())
        }

        fn lock_store(&mut self, directory: &Path) -> Result<()> {
            self.call("lock_store", fs::bytes(directory))?;
            std::fs::create_dir_all(directory).unwrap();
            self.locks += 1;
            Ok(())
        }

        fn find_executable(&mut self, name: &[u8]) -> Result<Vec<u8>> {
            self.call("find_executable", name)?;
            Ok(self.executables.get(name).cloned().unwrap_or_default())
        }

        fn run(&mut self, program: &[u8], arguments: &[&[u8]]) -> Result<Option<Vec<u8>>> {
            let line = [&[program][..], arguments].concat().join(&b' ');
            self.call("run", &line)?;
            let key = arguments.first().copied().unwrap_or_default();
            if self.statuses.get(key).is_some_and(|&status| status != 0) {
                return Ok(Some(b"exit".to_vec()));
            }
            let argument = |at: usize| fs::path(arguments[at]);
            if program == b"git" && arguments.get(2) == Some(&&b"clone"[..]) {
                let clone = argument(7);
                copy_tree(self.repository.as_ref().unwrap(), &clone, true);
                std::fs::create_dir_all(clone.join(".git")).unwrap();
                std::fs::write(clone.join(".git/HEAD"), &self.head).unwrap();
            } else if key == b"--build" {
                let target = String::from_utf8_lossy(arguments[3]).into_owned();
                let name = target.trim_start_matches("gufo_ext_module_");
                let built = argument(1).join("extension-modules");
                std::fs::create_dir_all(&built).unwrap();
                std::fs::write(built.join(format!("gufo-ext-{name}.so")), b"module").unwrap();
            }
            Ok(None)
        }

        fn http_get(&mut self, url: &[u8]) -> Result<Vec<u8>> {
            self.call("http_get", url)?;
            match self.bodies.get(url) {
                Some(body) => Ok(body.clone()),
                None => Err(fail(&[b"cannot fetch the extension registry ", url])),
            }
        }

        fn sha256_begin(&mut self) -> Result<u64> {
            self.call("sha256_begin", &[])?;
            self.hashers.push(Vec::new());
            Ok(self.hashers.len() as u64 - 1)
        }

        fn sha256_update(&mut self, hasher: u64, data: &[u8]) -> Result<()> {
            self.hashers[hasher as usize].extend_from_slice(data);
            Ok(())
        }

        fn sha256_finish(&mut self, hasher: u64) -> Result<Vec<u8>> {
            self.call("sha256_finish", &[])?;
            Ok(fake_digest(&self.hashers[hasher as usize]))
        }

        fn module_build_id(&mut self, manifest: &[u8]) -> Result<Vec<u8>> {
            self.call("module_build_id", &[])?;
            crate::error::parse(manifest)?;
            Ok(b"build".to_vec())
        }

        fn builtin_extensions(&mut self) -> Result<Vec<(String, String)>> {
            self.call("builtin_extensions", &[])?;
            Ok(self.builtins.clone())
        }

        fn check_conflicts_builtin(&mut self, _manifest: &[u8], ignore: &[u8]) -> Result<()> {
            self.call("check_conflicts_builtin", ignore)
        }

        fn check_conflicts_installed(&mut self, _manifest: &[u8], other: &[u8]) -> Result<()> {
            let other = crate::error::parse(other)?;
            let name = crate::fields::member_str(&other, "name").to_owned();
            self.call("check_conflicts_installed", name.as_bytes())
        }

        fn check_dependencies(
            &mut self,
            _manifest: &[u8],
            available: &[String],
            unavailable: &[u8],
        ) -> Result<()> {
            let detail = [available.join(",").as_bytes(), b"|", unavailable].concat();
            self.call("check_dependencies", &detail)
        }

        fn verify_module(&mut self, path: &Path) -> Result<()> {
            self.call("verify_module", fs::bytes(path))
        }
    }
}

#[cfg(test)]
pub mod env {
    //! Tests that set the environment hold this lock.
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());

    pub fn lock() -> MutexGuard<'static, ()> {
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Sets or removes a variable; the caller holds `lock`.
    #[allow(unsafe_code)]
    pub fn set(name: &str, value: Option<&std::path::Path>) {
        // SAFETY: every test that reads or writes these variables holds the
        // lock, and the crate's own threads never touch the environment.
        unsafe {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}
