//! The registry metadata of releases (`FetchMetadata` of
//! src/cli/extension/registry.cpp): the manifest and model lock at a
//! reviewed commit, read with a shallow, blobless Git fetch and cached by
//! revision.

use crate::error::{Error, Result, dump, fail, parse};
use crate::fields::member_str;
use crate::fs;
use crate::host::Metadata;
use crate::index::Release;
use gufo_json::{Object, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What `platform::RunCapture` keeps of standard output.
const MAXIMUM_OUTPUT: usize = 1 << 20;

/// `fs::temp_directory_path`: TMPDIR, TMP, TEMP or TEMPDIR, else /tmp.
#[cfg(unix)]
fn temp_directory() -> PathBuf {
    ["TMPDIR", "TMP", "TEMP", "TEMPDIR"]
        .iter()
        .find_map(|name| fs::env(name))
        .map_or_else(|| PathBuf::from("/tmp"), PathBuf::from)
}

#[cfg(not(unix))]
fn temp_directory() -> PathBuf {
    std::env::temp_dir()
}

/// A value for unique scratch names, as `std::random_device` gave.
fn random() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    hasher.write_u32(std::process::id());
    hasher.finish() & 0xffff_ffff
}

/// `std::strerror` of an OS error: its text without ` (os error N)`.
fn strerror(error: &std::io::Error) -> String {
    let text = error.to_string();
    text.split(" (os error").next().unwrap_or(&text).to_owned()
}

/// `platform::RunCapture("git", ["-C", repository, arguments...])`: its
/// standard output, or why it failed. Standard error stays the terminal's.
fn git(repository: &Path, arguments: &[&[u8]]) -> Result<Vec<u8>> {
    let mut command = Command::new("git");
    command.arg("-C").arg(repository);
    for argument in arguments {
        command.arg(fs::path(argument).as_os_str());
    }
    command.stdin(Stdio::inherit()).stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = command
        .spawn()
        .map_err(|error| fail(&[b"cannot start git: ", strerror(&error).as_bytes()]))?;
    let mut output = Vec::new();
    let mut stdout = child.stdout.take().ok_or(Error::Internal)?;
    let mut buffer = [0u8; 4096];
    loop {
        let count = match stdout.read(&mut buffer) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => 0,
        };
        if count == 0 {
            break;
        }
        if output.len() + count > MAXIMUM_OUTPUT {
            drop(stdout);
            let _ = child.kill();
            let _ = child.wait();
            return Err(fail(&[b"media inspection output exceeded 1 MiB"]));
        }
        output.try_reserve(count)?;
        output.extend_from_slice(&buffer[..count]);
    }
    drop(stdout);
    let status = child.wait().map_err(|error| {
        fail(&[b"cannot wait for media process: ", strerror(&error).as_bytes()])
    })?;
    match status.code() {
        Some(0) => Ok(output),
        code => Err(fail(&[b"git exited with status ", code.unwrap_or(-1).to_string().as_bytes()])),
    }
}

/// Removes a scratch clone; Git marks objects read-only, which Windows
/// refuses to delete.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        fn writable(path: &Path) {
            let Ok(entries) = std::fs::read_dir(path) else { return };
            for entry in entries.flatten() {
                let path = entry.path();
                if let Ok(metadata) = std::fs::symlink_metadata(&path) {
                    let mut permissions = metadata.permissions();
                    #[allow(clippy::permissions_set_readonly_false)]
                    permissions.set_readonly(false);
                    let _ = std::fs::set_permissions(&path, permissions);
                    if metadata.is_dir() {
                        writable(&path);
                    }
                }
            }
        }
        if cfg!(windows) {
            writable(&self.0);
        }
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn is_commit(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The name guard's text: the manifest read for a release belongs to
/// another extension.
fn not_extension(release: &Release) -> Vec<u8> {
    let text = format!("{}@{} is not extension {}", release.source, release.revision, release.name);
    text.into_bytes()
}

/// The cached metadata of a revision, if a readable entry has both parts.
fn cached(path: &Path) -> Option<(Value, Value)> {
    let text = std::fs::read(path).ok()?;
    let value = parse(&text).ok()?;
    let (manifest, lock) = (value.get("manifest")?, value.get("lock")?);
    Some((manifest.clone(), lock.clone()))
}

/// Reads the manifest and lock at the release's commit.
fn read(release: &Release, scratch: &Path) -> Result<(Value, Value)> {
    let revision = release.revision.as_bytes();
    fs::create_directories(scratch)?;
    git(scratch, &[b"init", b"--quiet"])?;
    git(scratch, &[b"remote", b"add", b"origin", release.source.as_bytes()])?;
    git(
        scratch,
        &[b"fetch", b"--quiet", b"--depth=1", b"--filter=blob:none", b"origin", revision],
    )?;
    let files = git(scratch, &[b"ls-tree", b"--name-only", revision])?;
    let manifest = parse(&git(scratch, &[b"show", &[revision, b":extension.json"].concat()])?)?;
    let listed = [b"\n", &files[..]].concat().windows(18).any(|w| w == b"\nmodels.lock.json\n");
    let lock = if listed {
        parse(&git(scratch, &[b"show", &[revision, b":models.lock.json"].concat()])?)?
    } else {
        Value::Object(Object::new())
    };
    Ok((manifest, lock))
}

/// One release's manifest and lock, or the error text.
type ReleaseMetadata = std::result::Result<(Value, Value), Vec<u8>>;

/// One release's metadata: `Ok((manifest, lock))`, or the error text.
pub fn fetch(release: &Release, cache: &Path) -> Result<ReleaseMetadata> {
    if !is_commit(&release.revision) {
        return Ok(Err(
            [&b"reviewed revision is not a commit: "[..], release.revision.as_bytes()].concat()
        ));
    }
    let cached_path =
        (!cache.as_os_str().is_empty()).then(|| cache.join(format!("{}.json", release.revision)));
    if let Some(path) = &cached_path
        && fs::is_regular_file(path).unwrap_or(false)
        && let Some((manifest, lock)) = cached(path)
    {
        // The cache is keyed by revision only, and one commit may be
        // reviewed under another name; the guard below applies to a cached
        // manifest as well, so the identity verdict never depends on cache
        // state.
        if member_str(&manifest, "name") != release.name {
            return Ok(Err(not_extension(release)));
        }
        return Ok(Ok((manifest, lock)));
    }
    let name = format!("gufo-registry-{}-{}", &release.revision[..12], random());
    let scratch = Scratch(temp_directory().join(name));
    let (manifest, lock) = match read(release, &scratch.0) {
        Ok(read) => read,
        Err(Error::Message(reason)) => {
            let source = [release.source.as_bytes(), b"@", release.revision.as_bytes()].concat();
            return Ok(Err([&b"cannot read "[..], &source, b": ", &reason].concat()));
        }
        Err(error) => return Err(error),
    };
    drop(scratch);
    if member_str(&manifest, "name") != release.name {
        return Ok(Err(not_extension(release)));
    }
    let Some(path) = cached_path else {
        return Ok(Ok((manifest, lock)));
    };
    let mut entry = Object::new();
    entry.push("manifest".to_owned(), manifest.clone())?;
    entry.push("lock".to_owned(), lock.clone())?;
    let text = dump(&Value::Object(entry))?;
    let mut partial = path.clone().into_os_string();
    partial.push(format!(".partial-{}", random()));
    let partial = PathBuf::from(partial);
    let _ = std::fs::create_dir_all(cache);
    if std::fs::write(&partial, text.as_bytes()).is_ok() {
        let _ = std::fs::rename(&partial, &path);
    }
    let _ = std::fs::remove_file(&partial);
    Ok(Ok((manifest, lock)))
}

/// `FetchMetadata` of every release concurrently, reported in index order.
pub fn fetch_all(releases: &[Release], cache: &Path) -> Result<Vec<Metadata>> {
    let results: Vec<Result<ReleaseMetadata>> = std::thread::scope(|scope| {
        let handles: Vec<_> =
            releases.iter().map(|release| scope.spawn(move || fetch(release, cache))).collect();
        handles.into_iter().map(|handle| handle.join().unwrap_or(Err(Error::Internal))).collect()
    });
    let mut list = Vec::new();
    list.try_reserve_exact(results.len())?;
    for result in results {
        list.push(match result? {
            Ok((manifest, lock)) => Ok((dump(&manifest)?.into_bytes(), dump(&lock)?.into_bytes())),
            Err(error) => Err(error),
        });
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_testing::TempDir;

    fn release(revision: &str) -> Release {
        Release {
            name: "demo".into(),
            version: "1.0.0".into(),
            source: "/nonexistent/demo".into(),
            revision: revision.into(),
            digest: String::new(),
        }
    }

    #[test]
    fn checks_the_revision_then_reads_the_cache() {
        let dir = TempDir::new("metadata");
        let short = fetch(&release("abc"), &dir).unwrap();
        assert_eq!(short, Err(b"reviewed revision is not a commit: abc".to_vec()));
        let revision = "0123456789abcdef0123456789abcdef01234567";
        std::fs::write(
            dir.join(format!("{revision}.json")),
            br#"{"manifest":{"name":"demo"},"lock":{"a":1}}"#,
        )
        .unwrap();
        let listed = fetch_all(&[release(revision)], &dir).unwrap();
        assert_eq!(listed, vec![Ok((br#"{"name":"demo"}"#.to_vec(), br#"{"a":1}"#.to_vec()))]);
        // The cache is keyed by revision alone: another name at the same
        // commit gets the cold fetch's name guard, not demo's manifest.
        let other = Release { name: "other".into(), ..release(revision) };
        let text = format!("/nonexistent/demo@{revision} is not extension other");
        assert_eq!(fetch(&other, &dir).unwrap(), Err(text.into_bytes()));
    }
}
