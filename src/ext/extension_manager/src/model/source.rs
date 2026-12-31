//! Models resolved when they are installed (source.cpp). An extension
//! registers a model source for a Hugging Face owner; `gufo model install
//! <owner>/<name>` asks it for the model's components, then pins each file's
//! size and SHA-256 from the Hub: LFS files by their recorded SHA-256, other
//! files by downloading them and checking their Git object ID.

use super::catalog::{Component, File, Model, safe_relative_path, strings};
use super::{pattern, store};
use crate::error::{Result, fail, parse};
use crate::fields::{array, member_str, text};
use crate::fs;
use crate::host::Host;
use gufo_json::Value;
use std::path::Path;

/// `download::Get`'s default limit.
pub const API_LIMIT: u64 = 64 << 20;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The Git object ID of a file's content, as the Hub reports a non-LFS file.
pub fn git_blob_id(content: &[u8]) -> String {
    let mut hash = gufo_sha1::Sha1::new();
    hash.update(format!("blob {}\0", content.len()).as_bytes());
    hash.update(content);
    hex(&hash.finish())
}

fn glob(pattern: &[u8], text: &[u8]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((b'*', rest)) => {
            for skip in 0..=text.len() {
                if skip > 0 && text[skip - 1] == b'/' {
                    return false;
                }
                if glob(rest, &text[skip..]) {
                    return true;
                }
            }
            false
        }
        Some((c, rest)) => text.first() == Some(c) && glob(rest, &text[1..]),
    }
}

/// True when `path` or its file name matches `pattern`, in which `*`
/// matches any run of characters within one path part.
pub fn matches(pattern: &str, path: &str) -> bool {
    let (pattern, path) = (pattern.as_bytes(), path.as_bytes());
    glob(pattern, path)
        || path
            .iter()
            .rposition(|&c| c == b'/')
            .is_some_and(|slash| glob(pattern, &path[slash + 1..]))
}

/// Every registered source, owner and extension, by owner.
pub fn sources(host: &mut impl Host) -> Result<Vec<(String, String)>> {
    let mut sources = host.model_sources()?;
    sources.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(sources)
}

/// True when `reference` is `<owner>/<name>` and a source is registered for
/// the owner.
pub fn has_source(host: &mut impl Host, reference: &[u8]) -> Result<bool> {
    if !pattern::repo(reference) {
        return Ok(false);
    }
    let owner = reference.split(|&c| c == b'/').next().unwrap_or_default();
    Ok(host.model_sources()?.iter().any(|(name, _)| name.as_bytes() == owner))
}

/// The extension whose source resolves `reference`; empty when none does.
pub fn extension(host: &mut impl Host, reference: &[u8]) -> Result<String> {
    let owner = reference.split(|&c| c == b'/').next().unwrap_or_default();
    let sources = host.model_sources()?;
    let found = sources.into_iter().find(|(name, _)| name.as_bytes() == owner);
    Ok(found.map(|(_, extension)| extension).unwrap_or_default())
}

/// The SHA-256 of `data`, by the host.
fn sha256(host: &mut impl Host, data: &[u8]) -> Result<String> {
    let hasher = host.sha256_begin()?;
    host.sha256_update(hasher, data)?;
    Ok(String::from_utf8_lossy(&host.sha256_finish(hasher)?).into_owned())
}

/// Stores `content` as the blob `sha256` unless it is there.
fn write_blob(store: &Path, sha256: &str, content: &[u8]) -> Result<()> {
    let blob = store::blob_path(store, sha256);
    if std::fs::metadata(&blob).is_ok_and(|m| m.is_file()) {
        return Ok(());
    }
    fs::create_directories(&store.join("blobs"))?;
    let temporary = store::blob_path(store, &format!("{sha256}.tmp"));
    if std::fs::write(&temporary, content).is_err() {
        return Err(fail(&[b"cannot write ", fs::bytes(&temporary)]));
    }
    fs::rename(&temporary, &blob)
}

/// A file of a repository as the Hub lists it.
pub struct Listed<'a> {
    pub path: &'a str,
    pub size: Option<&'a Value>,
    /// Its SHA-256 when it is in LFS.
    pub lfs: Option<&'a str>,
    /// Its Git object ID.
    pub oid: &'a str,
}

/// The listed file with its size and SHA-256. A small file that is not in LFS
/// goes into the store's blobs here.
pub fn pin(
    host: &mut impl Host,
    repo: &str,
    revision: &str,
    listed: &Listed,
    store: &Path,
) -> Result<File> {
    let path = listed.path;
    if !safe_relative_path(path.as_bytes()) {
        return Err(message!("{repo} has an invalid path {path}"));
    }
    let size = listed.size.and_then(Value::as_number).map_or(0, |n| n.value() as u64);
    let file = |sha256: &str| File { path: path.to_owned(), size, sha256: sha256.to_owned() };
    if let Some(sha256) = listed.lfs {
        // It names the blob and the partial download in the store.
        if !pattern::hex(sha256.as_bytes(), 64) {
            return Err(message!("{repo}: no SHA-256 for {path}"));
        }
        return Ok(file(sha256));
    }
    let content = host.hub_file(repo, revision, path, size)?;
    if content.len() as u64 != size || git_blob_id(&content) != listed.oid {
        return Err(message!("{repo}: {path} does not match its Git object ID"));
    }
    let sha256 = sha256(host, &content)?;
    write_blob(store, &sha256, &content)?;
    Ok(file(&sha256))
}

/// The component's files at its revision, with their sizes and SHA-256.
/// Small files that are not in LFS go into the store's blobs here.
fn files(host: &mut impl Host, c: &Component, filter: &Value, store: &Path) -> Result<Vec<File>> {
    let (repo, revision) = (&c.repo, &c.revision);
    let (include, exclude) = (strings(filter, "include")?, strings(filter, "exclude")?);
    let listing = format!("models/{repo}/tree/{revision}?recursive=true");
    let tree = parse(&host.hub_api(listing.as_bytes(), API_LIMIT)?)?;
    let entries = tree.as_array().ok_or_else(|| message!("cannot list {repo}"))?;
    let mut files = Vec::new();
    for entry in entries.iter().filter(|e| member_str(*e, "type") == "file") {
        let path = member_str(entry, "path");
        let wanted = match include.is_empty() {
            true => !exclude.iter().any(|pattern| matches(pattern, path)),
            false => include.iter().any(|name| name == path),
        };
        if wanted {
            let lfs = entry.get("lfs").filter(|lfs| lfs.as_object().is_some());
            let listed = Listed {
                path,
                size: entry.get("size"),
                lfs: lfs.map(|lfs| member_str(lfs, "oid")),
                oid: member_str(entry, "oid"),
            };
            files.push(pin(host, repo, revision, &listed, store)?);
        }
    }
    if !include.is_empty() && files.len() != include.len() {
        let revision = &revision[..8];
        return Err(message!("{repo}@{revision} lacks files the package names"));
    }
    if files.is_empty() {
        return Err(message!("{repo} has no files to install"));
    }
    Ok(files)
}

/// The model `reference` resolves to, with every component required.
pub fn resolve(host: &mut impl Host, reference: &[u8], store: &Path) -> Result<Model> {
    if !pattern::repo(reference) {
        return Err(fail(&[b"no extension resolves ", reference]));
    }
    let resolved = parse(&host.resolve_model_source(reference)?)?;
    let reference = String::from_utf8_lossy(reference);
    let id = text(&resolved, "id");
    if !pattern::id(id.as_bytes()) {
        return Err(message!("{reference} resolved to an invalid ID '{id}'"));
    }
    let mut components = Vec::new();
    for item in array(&resolved, "components").unwrap_or_default() {
        let mut c = Component {
            role: text(item, "role"),
            option: text(item, "option"),
            install: "required",
            repo: text(item, "repo"),
            revision: text(item, "revision"),
            entry: text(item, "entry"),
            files: Vec::new(),
            directory: String::new(),
        };
        let entry = c.entry != "." && !safe_relative_path(c.entry.as_bytes());
        if !pattern::hex(c.revision.as_bytes(), 40) || !c.repo.contains('/') || entry {
            return Err(message!("{reference}: invalid component {}", c.role));
        }
        c.files = files(host, &c, item, store)?;
        components.push(c);
    }
    if components.iter().filter(|c| c.option == "--model").count() != 1 {
        return Err(message!("{reference} must resolve to exactly one --model component"));
    }
    Ok(Model {
        manual_download: false,
        id,
        provider: text(&resolved, "provider"),
        license: text(&resolved, "license"),
        description: text(&resolved, "description"),
        extension: text(&resolved, "extension"),
        extension_version: text(&resolved, "extension_version"),
        extension_status: "built-in",
        components,
    })
}
