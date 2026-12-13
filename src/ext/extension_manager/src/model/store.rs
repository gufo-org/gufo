//! Installed model weights (store.cpp). The store lives in $GUFO_MODELS_DIR,
//! else <user data>/gufo/models:
//!
//!   installed.json   state, replaced by a rename
//!   blobs/<sha256>   each file once, named by its content
//!   <id>/<path>      the model directory: hard links to blobs
//!   downloads/       partial downloads, resumed by the next install
//!
//! Models that share a file share its blob; a blob no installed model lists
//! is deleted.

use super::catalog::{Component, File, safe_relative_path};
use crate::config::Config;
use crate::error::{Result, fail};
use crate::fields::{array, number, object, string, text};
use crate::fs;
use crate::host::Host;
use crate::store::{data_directory, read_state, write_state};
use gufo_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Installed {
    pub id: String,
    pub extension: String,
    pub extension_version: String,
    /// The repository a model source resolved it from; empty for a model an
    /// extension declares.
    pub source: String,
    pub components: Vec<Component>,
}

pub fn directory(config: &Config) -> Result<PathBuf> {
    data_directory(config, "GUFO_MODELS_DIR", "models")
}

/// The objects of array `key`, each read by `read`.
fn each<T>(value: &Value, key: &str, read: impl Fn(&Value) -> T) -> Vec<T> {
    let items = array(value, key).unwrap_or_default();
    items.iter().map(read).collect()
}

fn file(file: &Value) -> File {
    // `static_cast<std::uint64_t>(member_double)`, saturating.
    let size = file.get("size").and_then(Value::as_number);
    let size = size.map_or(0, |n| {
        n.token().and_then(super::catalog::byte_count).unwrap_or_else(|| n.value() as u64)
    });
    File { path: text(file, "path"), size, sha256: text(file, "sha256") }
}

fn component(item: &Value) -> Component {
    Component {
        role: text(item, "role"),
        option: text(item, "option"),
        install: "",
        repo: text(item, "repo"),
        revision: text(item, "revision"),
        entry: text(item, "entry"),
        files: each(item, "files", file),
        directory: String::new(),
    }
}

pub fn read(store: &Path) -> Result<Vec<Installed>> {
    let Some(state) = read_state(store)? else {
        return Ok(Vec::new());
    };
    let models = each(&state, "models", |entry| Installed {
        id: text(entry, "id"),
        extension: text(entry, "extension"),
        extension_version: text(entry, "extension_version"),
        source: text(entry, "source"),
        components: each(entry, "components", component),
    });
    let path = store.join("installed.json");
    match models.iter().all(|m| safe_relative_path(m.id.as_bytes())) {
        true => Ok(models),
        false => Err(fail(&[fs::bytes(&path), b": invalid model id"])),
    }
}

fn record(model: &Installed) -> Result<Value> {
    let mut components = Vec::new();
    for c in &model.components {
        let mut files = Vec::new();
        for f in &c.files {
            let size = if f.size <= 1 << 53 {
                number(f.size)?
            } else {
                crate::error::parse(f.size.to_string().as_bytes())?
            };
            files.push(object([
                ("path", string(&f.path)),
                ("size", size),
                ("sha256", string(&f.sha256)),
            ])?);
        }
        components.push(object([
            ("role", string(&c.role)),
            ("option", string(&c.option)),
            ("repo", string(&c.repo)),
            ("revision", string(&c.revision)),
            ("entry", string(&c.entry)),
            ("files", Value::Array(files)),
        ])?);
    }
    let mut members = vec![
        ("id", string(&model.id)),
        ("extension", string(&model.extension)),
        ("extension_version", string(&model.extension_version)),
    ];
    if !model.source.is_empty() {
        members.push(("source", string(&model.source)));
    }
    members.push(("components", Value::Array(components)));
    object(members)
}

pub fn write(store: &Path, installed: &[Installed]) -> Result<()> {
    let models = installed.iter().map(record).collect::<Result<Vec<_>>>()?;
    let state = object([("schema", number(1)?), ("models", Value::Array(models))])?;
    write_state(store, &state)
}

pub fn blob_path(store: &Path, sha256: &str) -> PathBuf {
    store.join("blobs").join(sha256)
}

/// The path a component's option takes.
pub fn entry_path(store: &Path, id: &str, component: &Component) -> PathBuf {
    match component.entry.as_str() {
        "." => store.join(id),
        // Lock paths use '/'; give commands the platform's separator.
        entry => fs::preferred(store.join(id).join(entry)),
    }
}

/// Links `target` to `blob`; where the file system has no hard link between
/// them, a reflink shares the data, and only then is it copied.
fn link(host: &mut impl Host, blob: &Path, target: &Path) -> Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_directories(parent)?;
    }
    if std::fs::hard_link(blob, target).is_ok() {
        return Ok(());
    }
    let _ = std::fs::remove_file(target);
    if !host.clone_file(blob, target)? {
        fs::copy_file(blob, target)?;
    }
    Ok(())
}

/// Install the files and record together while the model store is locked.
pub fn materialize(
    host: &mut impl Host,
    store: &Path,
    model: Installed,
    installed: &mut Vec<Installed>,
) -> Result<()> {
    let directory = store.join(&model.id);
    // Model IDs cannot start with "_". Clean recognizes the .staging suffix.
    let staging = store.join(format!("_{}.staging", model.id));
    // Keep a failed rollback out of the paths that clean and a retry remove.
    let previous = store.join(format!(".{}.previous", model.id));
    if fs::exists(&previous)? {
        return Err(fail(&[b"previous install still present at ", fs::bytes(&previous)]));
    }
    fs::remove_all(&staging)?;
    for file in model.components.iter().flat_map(|c| &c.files) {
        let target = staging.join(&file.path);
        if !fs::exists(&target)? {
            link(host, &blob_path(store, &file.sha256), &target)?;
        }
    }
    installed.retain(|m| m.id != model.id);
    installed.push(model);
    installed.sort_by(|a, b| a.id.cmp(&b.id));

    // Keep the old directory until installed.json has been replaced. A
    // failed write must not leave verify or clean looking at the new files.
    let replacing = fs::exists(&directory)?;
    if replacing {
        fs::rename(&directory, &previous)?;
    }
    if let Err(error) = fs::rename(&staging, &directory) {
        if replacing {
            fs::rename(&previous, &directory)?;
        }
        return Err(error);
    }
    if let Err(error) = write(store, installed) {
        fs::rename(&directory, &staging)?;
        if replacing {
            fs::rename(&previous, &directory)?;
        }
        let _ = fs::remove_all(&staging);
        return Err(error);
    }
    // The new record is committed. A cleanup error must not roll it back.
    if replacing {
        let _ = fs::remove_all(&previous);
    }
    Ok(())
}

/// Deletes the blobs no installed model lists.
pub fn collect_garbage(store: &Path, installed: &[Installed]) {
    let referenced: HashSet<&str> = installed
        .iter()
        .flat_map(|m| &m.components)
        .flat_map(|c| &c.files)
        .map(|f| f.sha256.as_str())
        .collect();
    let Ok(entries) = std::fs::read_dir(store.join("blobs")) else {
        return;
    };
    for entry in entries.flatten() {
        if !referenced.contains(entry.file_name().to_string_lossy().as_ref()) {
            let path = entry.path();
            let _ = std::fs::remove_file(&path).or_else(|_| std::fs::remove_dir(&path));
        }
    }
}
