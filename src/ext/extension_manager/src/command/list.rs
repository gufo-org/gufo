//! `gufo extension list` (extension.cpp `List`): every extension this gufo
//! knows about, one row per name: built in, installed as a module, or offered
//! by the registry. The registry is optional here: without it the local
//! extensions are still listed.

use crate::config::Config;
use crate::error::{Error, Result, dump};
use crate::fields::{object, string};
use crate::fs;
use crate::host::{Host, Stream, print};
use crate::index;
use crate::store::{self, Installed};
use crate::version;
use gufo_json::Value;

#[derive(Default)]
struct Row<'a> {
    name: String,
    /// Built-in or installed version.
    version: String,
    description: String,
    builtin: bool,
    installed: Option<&'a Installed>,
    /// Installed module: ready or needs update.
    status: &'static str,
    /// Newest registry release this gufo supports.
    newest: String,
    /// Why no registry release qualifies.
    reason: String,
    /// An installed registry release the registry no longer lists.
    unlisted: bool,
}

fn row<'r, 'a>(rows: &'r mut Vec<Row<'a>>, name: &str) -> Result<&'r mut Row<'a>> {
    let at = match rows.iter().position(|row| row.name == name) {
        Some(at) => at,
        None => {
            rows.try_reserve(1)?;
            rows.push(Row { name: name.to_owned(), ..Row::default() });
            rows.len() - 1
        }
    };
    Ok(&mut rows[at])
}

fn lossy(bytes: &[u8]) -> Value {
    Value::String(String::from_utf8_lossy(bytes).into_owned())
}

fn report(
    config: &Config,
    directory: &[u8],
    registry_error: &[u8],
    rows: &[Row],
) -> Result<Vec<u8>> {
    let mut extensions = Vec::new();
    for item in rows {
        let mut members = vec![
            ("name", string(&item.name)),
            ("version", string(&item.version)),
            ("description", string(&item.description)),
            ("builtin", Value::Bool(item.builtin)),
            ("installed", Value::Bool(item.installed.is_some())),
            ("status", string(item.status)),
            ("newest", string(&item.newest)),
            ("reason", string(&item.reason)),
        ];
        if let Some(installed) = item.installed {
            members.extend([
                ("sourceKind", string(&installed.source.kind)),
                ("source", string(&installed.source.location)),
                ("revision", string(&installed.source.revision)),
                ("digest", string(&installed.digest)),
                ("replaceBuiltin", Value::Bool(installed.replace_builtin)),
                ("unlisted", Value::Bool(item.unlisted)),
            ]);
        }
        let entry = object(members)?;
        extensions.try_reserve(1)?;
        extensions.push(entry);
    }
    // Non-UTF-8 store paths are written with U+FFFD; JSON cannot hold them.
    let report = object([
        ("buildId", string(&config.build_id)),
        ("store", lossy(directory)),
        ("registry", lossy(&index::location())),
        ("registryError", lossy(registry_error)),
        ("extensions", Value::Array(extensions)),
    ])?;
    let mut text = dump(&report)?.into_bytes();
    text.push(b'\n');
    Ok(text)
}

fn line(item: &Row) -> String {
    let version = if item.version.is_empty() { &item.newest } else { &item.version };
    let mut line = format!("  {} {version}", item.name);
    let mut marks = Vec::new();
    if let Some(installed) = item.installed {
        marks.push(format!("installed, {}", item.status));
        if item.unlisted {
            marks.push("no longer listed in the registry".into());
        }
        if installed.replace_builtin {
            marks.push("replaces built-in".into());
        }
    } else if item.builtin {
        marks.push("built-in".into());
    }
    if !item.version.is_empty()
        && !item.newest.is_empty()
        && version::newer(item.newest.as_bytes(), item.version.as_bytes())
    {
        marks.push(format!("{} available", item.newest));
    }
    if item.version.is_empty() && item.newest.is_empty() && !item.reason.is_empty() {
        marks.push(item.reason.clone());
    }
    if !marks.is_empty() {
        line += &format!("  [{}]", marks.join("; "));
    }
    if !item.description.is_empty() {
        line += &format!("  {}", item.description);
    }
    if let Some(installed) = item.installed.filter(|i| i.source.kind != "registry") {
        let source = &installed.source;
        let at = if source.revision.is_empty() { "" } else { "@" };
        line += &format!("  {}{at}{}\n", source.location, source.revision);
    } else {
        line.push('\n');
    }
    line
}

/// The registry's withdrawal policy promises this warning; the module stays
/// installed and loaded.
pub fn warn_unlisted(host: &mut impl Host, name: &[u8], version: &[u8]) -> Result<()> {
    print(
        host,
        Stream::Err,
        &[
            b"Warning: ",
            name,
            b" ",
            version,
            b" is no longer listed in the extension registry; it stays installed until 'gufo extension remove ",
            name,
            b"'\n",
        ],
    )
}

pub fn list(host: &mut impl Host, config: &Config, json: bool) -> Result<i32> {
    let mut rows: Vec<Row> = Vec::new();
    for (name, version) in host.builtin_extensions()? {
        let item = row(&mut rows, &name)?;
        item.builtin = true;
        item.version = version;
    }
    let directory = store::directory(config)?;
    let all = store::read(&directory)?;
    for installed in &all {
        let status = match store::installed_module_path(host, config, &directory, &installed.name) {
            Ok(module) => {
                if fs::exists(&module).unwrap_or(false) {
                    "ready"
                } else {
                    "needs update"
                }
            }
            // C++ caught every std::exception, std::bad_alloc too.
            Err(Error::Message(_) | Error::NoMemory) => "needs update",
            Err(error) => return Err(error),
        };
        let item = row(&mut rows, &installed.name)?;
        item.installed = Some(installed);
        item.version = installed.version.clone();
        item.status = status;
    }
    let mut registry_error = Vec::new();
    match index::fetch(host) {
        Ok(index) => {
            for item in &mut rows {
                item.unlisted = item.installed.is_some_and(|installed| {
                    installed.source.kind == "registry"
                        && !index::lists_release(
                            &index,
                            &installed.name,
                            &installed.source.revision,
                        )
                });
            }
            for listing in index::listings(&index, config) {
                let item = row(&mut rows, &listing.name)?;
                item.description = listing.description;
                match listing.release {
                    Ok(release) => {
                        item.newest = release.version;
                        item.reason.clear();
                    }
                    Err(reason) => {
                        item.newest.clear();
                        item.reason = reason;
                    }
                }
            }
        }
        Err(Error::Message(message)) => registry_error = message,
        // The C++ command caught std::bad_alloc with the registry's errors.
        Err(Error::NoMemory) => registry_error = b"std::bad_alloc".to_vec(),
        Err(error) => return Err(error),
    }
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    let directory = fs::bytes(&directory);
    if json {
        let report = report(config, directory, &registry_error, &rows)?;
        host.write(Stream::Out, &report)?;
        return Ok(0);
    }
    if !registry_error.is_empty() {
        print(host, Stream::Err, &[b"Warning: ", &registry_error, b"\n"])?;
    }
    for item in rows.iter().filter(|item| item.unlisted) {
        warn_unlisted(host, item.name.as_bytes(), item.version.as_bytes())?;
    }
    let mut out = [b"Extensions (installed in ", directory, b"):\n"].concat();
    for item in &rows {
        out.extend_from_slice(line(item).as_bytes());
    }
    host.write(Stream::Out, &out)?;
    Ok(0)
}
