//! What the commands ask of their host: console output, the platform
//! facilities std lacks or spells differently, SHA-256, the HTTPS transport,
//! module loading, the extension registry, and for `gufo model` the Hugging
//! Face transfer and the model sources. The C host (`abi::host`) runs the
//! transfers and SHA-256 in Rust (`crate::transfer`) and the rest through
//! `GufoExtensionHost`; a host `std::exception` comes back as
//! `Error::Message` with its `what()`.

use crate::error::Result;
use crate::index::Release;
use std::path::Path;

/// One file `fetch_models` brings into `<store>/blobs/<sha256>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// What `registry_metadata` read for one release: the manifest and lock
/// JSON, or the error.
pub type Metadata = std::result::Result<(Vec<u8>, Vec<u8>), Vec<u8>>;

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
    /// Releases every lock `lock_store` took.
    fn unlock_stores(&mut self) -> Result<()>;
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
    /// The body of `<HF endpoint>/api/<path>`, at most `limit` bytes.
    fn hub_api(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>>;
    /// The body of `repo`'s `path` at `revision`, at most `limit` bytes.
    fn hub_file(&mut self, repo: &str, revision: &str, path: &str, limit: u64) -> Result<Vec<u8>>;
    /// `download::Fetch(items, store, {connections})`.
    fn fetch_models(&mut self, items: &[Item], store: &Path, connections: u32) -> Result<()>;
    /// `platform::CloneFile`: false when no reflink was made.
    fn clone_file(&mut self, from: &Path, to: &Path) -> Result<bool>;
    /// The model sources, owner and extension, in registration order.
    fn model_sources(&mut self) -> Result<Vec<(String, String)>>;
    /// The model the source of `reference`'s owner resolves, as JSON.
    fn resolve_model_source(&mut self, reference: &[u8]) -> Result<Vec<u8>>;
    /// `FetchMetadata` of each release, in order.
    fn registry_metadata(&mut self, releases: &[Release], cache: &Path) -> Result<Vec<Metadata>>;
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
        /// `http_get` downloads, as the host of the commands does.
        pub downloads: bool,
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
        pub meanwhile: Option<fn(&Path)>,
        /// `hub_api` bodies by path, `hub_file` ones by `repo/revision/path`.
        pub hub: HashMap<Vec<u8>, Vec<u8>>,
        /// What `fetch_models` was asked for; each blob gets `blob(sha256)`.
        pub fetched: Vec<Item>,
        /// `clone_file` makes a copy and answers true.
        pub reflinks: bool,
        pub sources: Vec<(String, String)>,
        /// `resolve_model_source` answers by reference.
        pub resolved: HashMap<Vec<u8>, Vec<u8>>,
        /// `registry_metadata` answers by release name.
        pub metadata: HashMap<String, Metadata>,
    }

    /// The content `fetch_models` writes for a blob.
    pub fn blob(sha256: &str) -> Vec<u8> {
        format!("blob {sha256}").into_bytes()
    }

    impl Script {
        fn call(&mut self, name: &'static str, detail: &[u8]) -> Result<()> {
            self.calls.push(format!("{name} {}", String::from_utf8_lossy(detail)));
            match self.failures.get(name) {
                Some(error) => Err(error.clone()),
                None => Ok(()),
            }
        }

        pub fn names(&self) -> Vec<&str> {
            self.calls.iter().map(|call| call.split(' ').next().unwrap_or("")).collect()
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
        format!("{:032x}{state:016x}{:016x}", data.len(), state.rotate_left(17)).into_bytes()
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
            // What another process did while this one waited for the lock.
            if let Some(meanwhile) = self.meanwhile.take() {
                meanwhile(directory);
            }
            Ok(())
        }

        fn unlock_stores(&mut self) -> Result<()> {
            self.call("unlock_stores", b"")?;
            self.locks = 0;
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
            if self.downloads {
                return crate::transfer::registry::get(url);
            }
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

        fn hub_api(&mut self, path: &[u8], _limit: u64) -> Result<Vec<u8>> {
            self.call("hub_api", path)?;
            let missing = || fail(&[b"no Hub body for ", path]);
            self.hub.get(path).cloned().ok_or_else(missing)
        }

        fn hub_file(&mut self, repo: &str, revision: &str, path: &str, _: u64) -> Result<Vec<u8>> {
            let key = format!("{repo}/{revision}/{path}").into_bytes();
            self.call("hub_file", &key)?;
            let missing = || fail(&[b"no Hub body for ", &key]);
            self.hub.get(&key).cloned().ok_or_else(missing)
        }

        fn fetch_models(&mut self, items: &[Item], store: &Path, connections: u32) -> Result<()> {
            self.call("fetch_models", connections.to_string().as_bytes())?;
            std::fs::create_dir_all(store.join("blobs")).unwrap();
            for item in items {
                let blob = store.join("blobs").join(&item.sha256);
                std::fs::write(blob, super::test::blob(&item.sha256)).unwrap();
            }
            self.fetched.extend_from_slice(items);
            Ok(())
        }

        fn clone_file(&mut self, from: &Path, to: &Path) -> Result<bool> {
            self.call("clone_file", fs::bytes(to))?;
            Ok(self.reflinks && std::fs::copy(from, to).is_ok())
        }

        fn model_sources(&mut self) -> Result<Vec<(String, String)>> {
            self.call("model_sources", &[])?;
            Ok(self.sources.clone())
        }

        fn resolve_model_source(&mut self, reference: &[u8]) -> Result<Vec<u8>> {
            self.call("resolve_model_source", reference)?;
            let missing = || fail(&[b"no extension resolves ", reference]);
            self.resolved.get(reference).cloned().ok_or_else(missing)
        }

        fn registry_metadata(&mut self, releases: &[Release], _: &Path) -> Result<Vec<Metadata>> {
            let names: Vec<&str> = releases.iter().map(|r| r.name.as_str()).collect();
            self.call("registry_metadata", names.join(",").as_bytes())?;
            let missing = |name: &str| Err(format!("no metadata for {name}").into_bytes());
            let answer = |r: &Release| {
                self.metadata.get(&r.name).cloned().unwrap_or_else(|| missing(&r.name))
            };
            Ok(releases.iter().map(answer).collect())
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

    /// Variables set for as long as this lives; it holds the lock.
    pub struct Vars {
        before: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: MutexGuard<'static, ()>,
    }

    impl Vars {
        pub fn set<'a>(vars: impl IntoIterator<Item = (&'static str, Option<&'a str>)>) -> Self {
            let mut this = Self { before: Vec::new(), _lock: lock() };
            for (name, value) in vars {
                this.before.push((name, std::env::var_os(name)));
                set(name, value.map(std::path::Path::new));
            }
            this
        }
    }

    impl Drop for Vars {
        fn drop(&mut self) {
            for (name, value) in &self.before {
                set(name, value.as_deref().map(std::path::Path::new));
            }
        }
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
