//! `gufo model clean`: what in the store no kept model needs, deleted only
//! with `--delete`.
//!
//! The store holds installed.json, blobs/, downloads/ and one directory per
//! installed model; hidden top-level entries (the store lock, locks of the
//! tools that drive gufo) are never touched. Everything else is reported:
//! installed models outside `--keep`, blobs no kept model lists, partial
//! downloads no kept model pins, and any other file or directory.

use super::{Locked, bytes, catalog, find_installed, lock, store};
use crate::config::Config;
use crate::error::{Error, Result, fail};
use crate::fs;
use crate::host::{Host, Stream};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// One thing that can go.
struct Entry {
    /// Relative to the store.
    path: PathBuf,
    /// `path` with '/' separators.
    shown: String,
    /// Bytes deleting it frees; `None` for a directory.
    size: Option<u64>,
    reason: &'static str,
    /// The installed model it removes from installed.json.
    model: Option<String>,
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

/// Entries under `relative` that no kept model accounts for. `files` are the
/// kept models' files; `walk` the directories holding them, descended into;
/// `skip` the directories reported otherwise.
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
    for entry in entries {
        let entry =
            entry.map_err(|_| fail(&[b"cannot list ", fs::bytes(&store.join(relative))]))?;
        let child = relative.join(entry.file_name());
        let top = relative.as_os_str().is_empty();
        let base = entry.file_name();
        let base = base.as_encoded_bytes();
        let reserved = matches!(base, b"installed.json" | b"blobs" | b"downloads");
        if top && (base.starts_with(b".") || reserved) || skip.contains(&child) {
            continue;
        }
        // Symbolic links are never followed.
        let directory = entry.file_type().is_ok_and(|t| t.is_dir());
        if directory && walk.contains(&child) {
            strays(store, &child, files, walk, skip, out)?;
        } else if !files.contains(&child) {
            let size = (!directory).then(|| entry.metadata().map_or(0, |m| m.len()));
            let reason = "not part of a kept model";
            out.push(Entry { shown: shown(&child), path: child, size, reason, model: None });
        }
    }
    Ok(())
}

/// The other files of directory `name`, reported for `reason` unless `keep`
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
        let regular = entry.file_type().is_ok_and(|t| t.is_file());
        let size = regular.then(|| entry.metadata().map_or(0, |m| m.len()));
        let path = Path::new(name).join(file);
        out.push(Entry { shown: shown(&path), path, size, reason, model: None });
    }
}

pub fn clean(host: &mut impl Host, config: &Config, keep: &[&[u8]], delete: bool) -> Result<i32> {
    let models = catalog::load(host, config, false)?;
    let Locked { directory, mut installed } = lock(host, config)?;
    let kept = kept_ids(&installed, &models, keep)?;
    let wanted = |id: &str| keep.is_empty() || kept.contains(id);
    let (kept_models, unwanted): (Vec<_>, Vec<_>) =
        installed.iter().partition(|model| wanted(&model.id));

    let listed = |models: &[&store::Installed]| -> HashSet<String> {
        let files = models.iter().flat_map(|m| &m.components).flat_map(|c| &c.files);
        files.map(|f| f.sha256.clone()).collect()
    };
    let referenced = listed(&kept_models);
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
        entries.push(Entry {
            shown: format!("{}/", shown(&path)),
            path,
            size: Some(size),
            reason: "installed, not kept",
            model: Some(model.id.clone()),
        });
    }

    let mut files = HashSet::new();
    let mut walk = HashSet::new();
    for model in &kept_models {
        for file in model.components.iter().flat_map(|c| &c.files) {
            let path = fs::path(model.id.as_bytes()).join(fs::path(file.path.as_bytes()));
            walk.extend(path.ancestors().skip(1).map(Path::to_path_buf));
            files.insert(path);
        }
        walk.extend(fs::path(model.id.as_bytes()).ancestors().map(Path::to_path_buf));
    }
    let skip: HashSet<PathBuf> = unwanted.iter().map(|m| fs::path(m.id.as_bytes())).collect();
    // An ID with '/' nests: its parents hold it, they are not strays.
    walk.extend(skip.iter().flat_map(|path| path.ancestors().skip(1)).map(Path::to_path_buf));
    walk.remove(Path::new(""));
    strays(&directory, Path::new(""), &files, &walk, &skip, &mut entries)?;

    // A blob a reported model frees is counted in that model's line.
    let listed_or_freed = |blob: &str| referenced.contains(blob) || freed.contains(blob);
    files_in(&directory, "blobs", listed_or_freed, "no kept model lists it", &mut entries);
    let mut pinned = referenced.clone();
    for model in models.models.iter().filter(|m| wanted(&m.id)) {
        pinned.extend(model.components.iter().flat_map(|c| &c.files).map(|f| f.sha256.clone()));
    }
    let partial = |file: &str| {
        let sha = file.strip_suffix(".part").or_else(|| file.strip_suffix(".progress"));
        sha.is_some_and(|sha| pinned.contains(sha))
    };
    files_in(&directory, "downloads", partial, "no kept model pins it", &mut entries);
    entries.sort_by(|a, b| a.shown.cmp(&b.shown));

    if entries.is_empty() {
        host.write(Stream::Out, b"Nothing to clean\n")?;
        return Ok(0);
    }
    let total = |entries: &[&Entry]| {
        let size = entries.iter().filter_map(|e| e.size).fold(0u64, u64::saturating_add);
        let count = match entries.len() {
            1 => "1 entry".to_owned(),
            n => format!("{n} entries"),
        };
        format!("{count}, {}", bytes(size))
    };
    if !delete {
        for entry in &entries {
            let size = entry.size.map_or_else(|| "directory".to_owned(), bytes);
            say!(host, Out, "{}  {size}  {}\n", entry.shown, entry.reason)?;
        }
        let all: Vec<&Entry> = entries.iter().collect();
        say!(host, Out, "{} in {}\n", total(&all), directory.display())?;
        host.write(Stream::Out, b"Run it again with --delete to delete them.\n")?;
        return Ok(0);
    }

    // installed.json changes first: an interrupted run leaves files the next
    // clean reports, never a record without its files.
    let removed: HashSet<&str> = entries.iter().filter_map(|e| e.model.as_deref()).collect();
    if !removed.is_empty() {
        installed.retain(|m| !removed.contains(m.id.as_str()));
        store::write(&directory, &installed)?;
    }
    let mut status = 0;
    let mut deleted = Vec::new();
    for entry in &entries {
        match fs::remove_all(&directory.join(&entry.path)) {
            Ok(()) => {
                say!(host, Out, "Deleted {}\n", entry.shown)?;
                deleted.push(entry);
            }
            Err(Error::Message(text)) => {
                host.write(Stream::Err, &[&b"Error: "[..], &text, b"\n"].concat())?;
                status = 1;
            }
            Err(error) => return Err(error),
        }
    }
    // The blobs of the models removed above.
    store::collect_garbage(&directory, &installed);
    let text = "Running gufo processes keep open files until they exit.";
    say!(host, Out, "Deleted {}. {text}\n", total(&deleted))?;
    Ok(status)
}
