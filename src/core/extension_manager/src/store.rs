//! Installed extension modules (gufo-org/gufo#1075). The store lives in
//! $GUFO_EXTENSIONS_DIR, else <user data>/gufo/extensions:
//!
//!   installed.json                 state, replaced by a rename
//!   <name>/source/                 pinned extension source
//!   <name>/modules/<build-id><ext> module built for one gufo build identity
//!
//! store.cpp keeps `SourceDirectory` and `InstalledModulePath` as one-line
//! mirrors of this layout for modules.cpp and catalog.cpp.

use crate::config::Config;
use crate::error::{Result, dump, fail, parse};
use crate::fields::{array, member_size, member_str, number, object, string};
use crate::fs;
use crate::host::Host;
use gufo_json::Value;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Source {
    /// "path", "git" or "registry".
    pub kind: String,
    pub location: String,
    /// The Git commit; empty for a path.
    pub revision: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Installed {
    pub name: String,
    pub version: String,
    pub source: Source,
    /// SHA-256 over the pinned source tree.
    pub digest: String,
    pub replace_builtin: bool,
}

/// A store directory: `$<variable>`, else `<user data>/gufo/<name>`.
pub fn data_directory(config: &Config, variable: &str, name: &str) -> Result<PathBuf> {
    if let Some(directory) = fs::env(variable) {
        return Ok(PathBuf::from(directory));
    }
    let unknown = b"cannot determine the user data directory; set ";
    match &config.user_data_directory {
        Some(data) => Ok(data.join("gufo").join(name)),
        None => Err(fail(&[unknown, variable.as_bytes()])),
    }
}

/// The store directory.
pub fn directory(config: &Config) -> Result<PathBuf> {
    data_directory(config, "GUFO_EXTENSIONS_DIR", "extensions")
}

/// A store's installed.json, parsed; `None` when it does not exist.
pub fn read_state(store: &Path) -> Result<Option<Value>> {
    let path = store.join("installed.json");
    if !fs::exists(&path)? {
        return Ok(None);
    }
    let state = parse(&fs::read_text(&path)?)?;
    if member_size(&state, "schema") != 1 {
        return Err(fail(&[fs::bytes(&path), b": unsupported schema"]));
    }
    Ok(Some(state))
}

/// Writes `state`, compact and with a newline, to installed.json.tmp, then
/// renames it over installed.json.
pub fn write_state(store: &Path, state: &Value) -> Result<()> {
    let text = dump(state)? + "\n";
    fs::create_directories(store)?;
    let temporary = store.join("installed.json.tmp");
    if std::fs::write(&temporary, text.as_bytes()).is_err() {
        return Err(fail(&[b"cannot write ", fs::bytes(&temporary)]));
    }
    fs::rename(&temporary, &store.join("installed.json"))
}

/// What installed.json records; empty when it does not exist.
pub fn read(store: &Path) -> Result<Vec<Installed>> {
    let mut installed = Vec::new();
    let Some(state) = read_state(store)? else {
        return Ok(installed);
    };
    if let Some(entries) = array(&state, "extensions") {
        for entry in entries {
            let mut item = Installed {
                name: member_str(entry, "name").to_owned(),
                version: member_str(entry, "version").to_owned(),
                digest: member_str(entry, "digest").to_owned(),
                replace_builtin: entry
                    .get("replace_builtin")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                ..Installed::default()
            };
            if let Some(source) = entry.get("source") {
                item.source = Source {
                    kind: member_str(source, "kind").to_owned(),
                    location: member_str(source, "location").to_owned(),
                    revision: member_str(source, "revision").to_owned(),
                };
            }
            installed.try_reserve(1)?;
            installed.push(item);
        }
    }
    Ok(installed)
}

/// Writes installed.json.
pub fn write(store: &Path, installed: &[Installed]) -> Result<()> {
    let mut entries = Vec::new();
    for item in installed {
        let source = object([
            ("kind", string(&item.source.kind)),
            ("location", string(&item.source.location)),
            ("revision", string(&item.source.revision)),
        ])?;
        entries.try_reserve(1)?;
        entries.push(object([
            ("name", string(&item.name)),
            ("version", string(&item.version)),
            ("source", source),
            ("digest", string(&item.digest)),
            ("replace_builtin", Value::Bool(item.replace_builtin)),
        ])?);
    }
    let state = object([
        ("schema", number(1)?),
        ("extensions", Value::Array(entries)),
    ])?;
    write_state(store, &state)
}

pub fn source_directory(store: &Path, name: &str) -> PathBuf {
    store.join(name).join("source")
}

/// The manifest text of a source tree; the caller parses it.
pub fn manifest_text(source: &Path) -> Result<Vec<u8>> {
    fs::read_text(&source.join("extension.json"))
}

/// The pinned manifest, parsed, with its text.
pub fn manifest(source: &Path) -> Result<(Value, Vec<u8>)> {
    let text = manifest_text(source)?;
    Ok((parse(&text)?, text))
}

/// `<store>/<name>/modules/<build_id><suffix>`.
pub fn module_path(store: &Path, name: &str, build_id: &[u8], config: &Config) -> PathBuf {
    let file = fs::path(&[build_id, config.module_suffix.as_bytes()].concat());
    store.join(name).join("modules").join(file)
}

/// The module path of installed extension `name` for this executable, from
/// its pinned manifest.
pub fn installed_module_path(
    host: &mut impl Host,
    config: &Config,
    store: &Path,
    name: &str,
) -> Result<PathBuf> {
    let text = manifest_text(&source_directory(store, name))?;
    let build_id = host.module_build_id(&text)?;
    Ok(module_path(store, name, &build_id, config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    const STATE: &str = concat!(
        r#"{"schema":1,"extensions":[{"name":"a","version":"0.1.0","source":{"kind":"path","#,
        r#""location":"/src/a \"q\" \u0001 é","revision":""},"digest":"d","replace_builtin":false},"#,
        r#"{"name":"b","version":"1.0.0","source":{"kind":"git","location":"https://x","#,
        r#""revision":"abc"},"digest":"e","replace_builtin":true}]}"#,
        "\n"
    );

    #[test]
    fn read_then_write_keeps_the_bytes() {
        let root = fs::scratch("store-roundtrip");
        std::fs::write(root.join("installed.json"), STATE).unwrap();
        let installed = read(&root).unwrap();
        assert_eq!(installed.len(), 2);
        assert_eq!(installed[0].source.location, "/src/a \"q\" \u{1} é");
        assert!(installed[1].replace_builtin);
        write(&root, &installed).unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("installed.json")).unwrap(),
            STATE
        );
        assert!(!root.join("installed.json.tmp").exists());
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn wrong_types_read_as_defaults() {
        let root = fs::scratch("store-defaults");
        let text = r#"{"schema":1.0,"extensions":[{"name":1,"replace_builtin":"true","source":"x"},{"source":{"kind":true}},2]}"#;
        std::fs::write(root.join("installed.json"), text).unwrap();
        let installed = read(&root).unwrap();
        assert_eq!(installed, vec![Installed::default(); 3]);
        for (text, entries) in [
            (r#"{"schema":1e0,"extensions":{}}"#, 0),
            (r#"{"schema":1}"#, 0),
        ] {
            std::fs::write(root.join("installed.json"), text).unwrap();
            assert_eq!(read(&root).unwrap().len(), entries, "{text}");
        }
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn schema_variants_and_truncations_fail_as_cpp() {
        let root = fs::scratch("store-schema");
        let path = root.join("installed.json");
        for schema in ["2", "\"1\"", "1.5", "-1", "null"] {
            std::fs::write(&path, format!(r#"{{"schema":{schema},"extensions":[]}}"#)).unwrap();
            let expected = [fs::bytes(&path), b": unsupported schema"].concat();
            assert_eq!(read(&root), Err(Error::Message(expected)), "{schema}");
        }
        std::fs::write(&path, "{}").unwrap();
        assert!(read(&root).is_err(), "an absent schema is 0");
        for end in 0..STATE.len() - 1 {
            if !STATE.is_char_boundary(end) {
                continue;
            }
            std::fs::write(&path, &STATE[..end]).unwrap();
            match read(&root) {
                Err(Error::Message(text)) => assert!(
                    text.starts_with(b"JSON parse error: "),
                    "{end}: {}",
                    String::from_utf8_lossy(&text)
                ),
                other => panic!("{end}: {other:?}"),
            }
        }
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn a_missing_store_or_a_file_store_is_empty() {
        let root = fs::scratch("store-missing");
        assert!(read(&root.join("missing")).unwrap().is_empty());
        std::fs::write(root.join("file"), b"x").unwrap();
        assert!(read(&root.join("file")).unwrap().is_empty());
        fs::remove_all(&root).unwrap();
    }

    #[test]
    fn layout() {
        let config = Config {
            module_suffix: ".so".into(),
            ..Config::default()
        };
        let store = Path::new("/s");
        assert_eq!(source_directory(store, "a"), Path::new("/s/a/source"));
        assert_eq!(
            module_path(store, "a", b"id", &config),
            Path::new("/s/a/modules/id.so")
        );
    }
}
