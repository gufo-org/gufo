//! `gufo model clean`: what in the store no kept model needs, deleted only
//! with `--delete`.
//!
//! The store holds installed.json, blobs/, downloads/ and one directory per
//! installed model. Clean deletes only what gufo model writes there:
//! installed models outside `--keep`, files in a kept model's directory that
//! it does not list, `*.staging` directories, installed.json.tmp, blobs no
//! kept model lists and partial downloads no kept model pins. Any other
//! top-level entry is listed but never deleted; hidden ones (the store lock,
//! locks of the tools that drive gufo) are not even listed.

use super::{Locked, bytes, catalog, find_installed, lock, store};
use crate::config::Config;
use crate::error::{Error, Result, fail};
use crate::fs;
use crate::host::{Host, Stream, print};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The store's own top-level entries; a model ID equal to one never names
/// a model directory clean may delete.
const RESERVED: [&[u8]; 3] = [b"installed.json", b"blobs", b"downloads"];

/// One listed path.
struct Entry {
    /// Relative to the store.
    path: PathBuf,
    /// `path` with '/' separators.
    shown: String,
    /// Bytes deleting it frees; `None` for a directory.
    size: Option<u64>,
    reason: &'static str,
    /// False for what clean lists but leaves to the user.
    deletable: bool,
    /// The installed model it removes from installed.json.
    model: Option<String>,
}

impl Entry {
    fn new(path: PathBuf, size: Option<u64>, reason: &'static str, deletable: bool) -> Self {
        Entry { shown: shown(&path), path, size, reason, deletable, model: None }
    }
}

/// The installed or offered model IDs of `names`; fails for a name that is
/// neither, so a typo never makes an installed model unwanted.
fn kept_ids(
    installed: &[store::Installed],
    models: &catalog::Catalog,
    names: &[&[u8]],
) -> Result<HashSet<String>> {
    let id = |&name: &&[u8]| match find_installed(installed, name) {
        Some(model) => Ok(model.id.clone()),
        None => match models.find(name) {
            Some(model) => Ok(model.id.clone()),
            None => {
                Err(fail(&[b"model ", name, b" is neither installed nor offered by an extension"]))
            }
        },
    };
    names.iter().map(id).collect()
}

fn shown(relative: &Path) -> String {
    let parts: Vec<_> = relative.iter().map(|part| part.to_string_lossy()).collect();
    parts.join("/")
}

fn size(entry: &std::fs::DirEntry, directory: bool) -> Option<u64> {
    (!directory).then(|| entry.metadata().map_or(0, |m| m.len()))
}

/// Entries under `relative` that no kept model accounts for. `files` are the
/// kept models' files and `walk` the directories holding them: neither is
/// listed, whatever its type, and only real directories in `walk` are
/// descended into. `skip` holds the directories listed otherwise.
fn strays(
    store: &Path,
    relative: &Path,
    files: &HashSet<PathBuf>,
    walk: &HashSet<PathBuf>,
    skip: &HashSet<PathBuf>,
    out: &mut Vec<Entry>,
) -> Result<()> {
    let Ok(entries) = std::fs::read_dir(store.join(relative)) else {
        return Ok(());
    };
    let top = relative.as_os_str().is_empty();
    for entry in entries {
        let entry =
            entry.map_err(|_| fail(&[b"cannot list ", fs::bytes(&store.join(relative))]))?;
        let child = relative.join(entry.file_name());
        let base = entry.file_name();
        let base = base.as_encoded_bytes();
        let hidden = base.starts_with(b".") || RESERVED.contains(&base);
        if top && hidden || skip.contains(&child) || files.contains(&child) {
            continue;
        }
        // Symbolic links are never followed: a kept model's directory may
        // be one, and it stays.
        let directory = entry.file_type().is_ok_and(|t| t.is_dir());
        if walk.contains(&child) {
            if directory {
                strays(store, &child, files, walk, skip, out)?;
            }
            continue;
        }
        let size = size(&entry, directory);
        out.push(match top {
            // Inside a kept model's directory, which materialize replaces.
            false => Entry::new(child, size, "not part of a kept model", true),
            true if base.ends_with(b".staging") || base == b"installed.json.tmp" => {
                Entry::new(child, size, "left by an interrupted install", true)
            }
            true => Entry::new(child, size, "not in installed.json; delete it yourself", false),
        });
    }
    Ok(())
}

/// The other files of directory `name`, listed for `reason` unless `keep`
/// says otherwise.
fn files_in(
    store: &Path,
    name: &str,
    keep: impl Fn(&str) -> bool,
    reason: &'static str,
    out: &mut Vec<Entry>,
) {
    let Ok(entries) = std::fs::read_dir(store.join(name)) else {
        return;
    };
    for entry in entries.flatten() {
        let file = entry.file_name();
        if keep(&file.to_string_lossy()) {
            continue;
        }
        let size = size(&entry, !entry.file_type().is_ok_and(|t| t.is_file()));
        out.push(Entry::new(Path::new(name).join(file), size, reason, true));
    }
}

/// `<count> entries, <size>`.
fn total(entries: &[&Entry]) -> String {
    let size = entries.iter().filter_map(|e| e.size).fold(0u64, u64::saturating_add);
    let count = match entries.len() {
        1 => "1 entry".to_owned(),
        n => format!("{n} entries"),
    };
    format!("{count}, {}", bytes(size))
}

pub fn clean(host: &mut impl Host, config: &Config, keep: &[&[u8]], delete: bool) -> Result<i32> {
    let models = catalog::load(host, config, false)?;
    let Locked { directory, mut installed } = lock(host, config)?;
    let kept = kept_ids(&installed, &models, keep)?;
    let wanted = |id: &str| keep.is_empty() || kept.contains(id);
    let (kept_models, unwanted): (Vec<_>, Vec<_>) =
        installed.iter().partition(|model| wanted(&model.id));

    let referenced: HashSet<String> = (kept_models.iter().flat_map(|m| &m.components))
        .flat_map(|c| &c.files)
        .map(|f| f.sha256.clone())
        .collect();
    let mut entries = Vec::new();
    let mut freed = HashSet::new();
    for model in &unwanted {
        // Blobs a kept model shares stay; each freed blob counts once.
        let mut size = 0u64;
        for file in model.components.iter().flat_map(|c| &c.files) {
            if !referenced.contains(&file.sha256) && freed.insert(file.sha256.clone()) {
                size = size.saturating_add(file.size);
            }
        }
        let path = fs::path(model.id.as_bytes());
        let reserved = RESERVED.contains(&model.id.as_bytes());
        let reason = match reserved {
            true => "installed, not kept; its ID is a store entry, so remove it by hand",
            false => "installed, not kept",
        };
        let mut entry = Entry::new(path, Some(size), reason, !reserved);
        entry.shown.push('/');
        entry.model = Some(model.id.clone());
        entries.push(entry);
    }

    let mut files = HashSet::new();
    let mut walk = HashSet::new();
    for model in &kept_models {
        let root = fs::path(model.id.as_bytes());
        for file in model.components.iter().flat_map(|c| &c.files) {
            let path = root.join(fs::path(file.path.as_bytes()));
            walk.extend(path.ancestors().skip(1).map(Path::to_path_buf));
            files.insert(path);
        }
        walk.extend(root.ancestors().map(Path::to_path_buf));
    }
    walk.remove(Path::new(""));
    let skip: HashSet<PathBuf> = unwanted.iter().map(|m| fs::path(m.id.as_bytes())).collect();
    strays(&directory, Path::new(""), &files, &walk, &skip, &mut entries)?;

    // A blob a listed model frees is counted in that model's line.
    let listed_or_freed = |blob: &str| referenced.contains(blob) || freed.contains(blob);
    files_in(&directory, "blobs", listed_or_freed, "no kept model lists it", &mut entries);
    let mut pinned = referenced.clone();
    for model in models.models.iter().filter(|m| wanted(&m.id)) {
        pinned.extend(model.components.iter().flat_map(|c| &c.files).map(|f| f.sha256.clone()));
    }
    // An update of a model installed from a repository downloads files its
    // record does not list yet; nothing names them, so all partials stay.
    if !kept_models.iter().any(|m| !m.source.is_empty()) {
        let partial = |file: &str| {
            let sha = file.strip_suffix(".part").or_else(|| file.strip_suffix(".progress"));
            sha.is_some_and(|sha| pinned.contains(sha))
        };
        files_in(&directory, "downloads", partial, "no kept model pins it", &mut entries);
    }
    entries.sort_by(|a, b| a.shown.cmp(&b.shown));

    if entries.is_empty() {
        host.write(Stream::Out, b"Nothing to clean\n")?;
        return Ok(0);
    }
    let (deletable, left): (Vec<&Entry>, Vec<&Entry>) = entries.iter().partition(|e| e.deletable);
    if !delete {
        for entry in &entries {
            let size = entry.size.map_or_else(|| "directory".to_owned(), bytes);
            say!(host, Out, "{}  {size}  {}\n", entry.shown, entry.reason)?;
        }
        if deletable.is_empty() {
            host.write(Stream::Out, b"Nothing to delete\n")?;
            return Ok(0);
        }
        say!(host, Out, "{} can be deleted from ", total(&deletable))?;
        print(host, Stream::Out, &[fs::bytes(&directory), b"\n"])?;
        host.write(Stream::Out, b"Run it again with --delete to delete them.\n")?;
        return Ok(0);
    }

    let left_alone = match left.len() {
        0 => String::new(),
        n => format!("Left {n} other {}; delete them yourself.\n", plural(n)),
    };
    if deletable.is_empty() {
        say!(host, Out, "Nothing to delete\n{left_alone}")?;
        return Ok(0);
    }
    // installed.json changes first: an interrupted run leaves files the next
    // clean lists, never a record without its files.
    let removed: HashSet<&str> = deletable.iter().filter_map(|e| e.model.as_deref()).collect();
    if !removed.is_empty() {
        installed.retain(|m| !removed.contains(m.id.as_str()));
        store::write(&directory, &installed)?;
    }
    let mut status = 0;
    let mut deleted = Vec::new();
    for entry in &deletable {
        match fs::remove_all(&directory.join(&entry.path)) {
            Ok(()) => {
                say!(host, Out, "Deleted {}\n", entry.shown)?;
                deleted.push(*entry);
            }
            Err(Error::Message(text)) => {
                print(host, Stream::Err, &[b"Error: ", &text, b"\n"])?;
                status = 1;
            }
            Err(error) => return Err(error),
        }
    }
    // The blobs of the models removed above.
    store::collect_garbage(&directory, &installed);
    let text = "Running gufo processes keep open files until they exit.";
    say!(host, Out, "Deleted {}. {text}\n", total(&deleted))?;
    host.write(Stream::Out, left_alone.as_bytes())?;
    Ok(status)
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "entry" } else { "entries" }
}
