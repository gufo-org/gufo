//! `gufo model` against a scripted host over temporary stores.

use super::catalog::{self, Catalog, safe_relative_path};
use super::store::{self, Installed};
use super::*;
use crate::error::{Error, parse};
use crate::host::test::{Script, blob};
use gufo_testing::{TempDir, env};
use std::path::{Path, PathBuf};

const REV: &str = "0123456789abcdef0123456789abcdef01234567";

fn sha(n: u8) -> String {
    format!("{n:x}").repeat(64)
}

fn config(builtin: &str) -> Config {
    Config {
        user_data_directory: None,
        builtin_models: builtin.as_bytes().to_vec(),
        ..Config::default()
    }
}

/// A built-in extension `name` with one model of `files` (path, sha digit,
/// size) in a required `--model` component and an optional `extra` one.
fn builtin(name: &str, id: &str, files: &[(&str, u8, u64)]) -> String {
    let files: Vec<String> = files
        .iter()
        .map(|(path, n, size)| {
            format!(r#"{{"path":"{path}","sha256":"{}","size":{size}}}"#, sha(*n))
        })
        .collect();
    let source = format!(r#"{{"hf":"o/r","revision":"{REV}"}}"#);
    format!(
        r#"{{"name":"{name}","version":"1.0.0","models":[{{"id":"{id}","provider":"p","license":"mit","description":"d","components":[
          {{"role":"weights","option":"--model","install":"required","entry":".","source":{source}}},
          {{"role":"extra","option":"--extra","install":"optional","source":{source}}}]}}],
          "lock":{{"models":{{"{id}":{{"weights":{{"source":{source},"files":[{}]}},
          "extra":{{"source":{source},"files":[{{"path":"x.bin","sha256":"{}","size":5}}]}}}}}}}}}}"#,
        files.join(","),
        sha(9)
    )
}

/// A built-in model `d` with a DFlash2 and an MTP draft model, installed as
/// told, and a default projector.
fn drafting(dflash: &str, mtp: &str) -> String {
    let source = format!(r#"{{"hf":"o/r","revision":"{REV}"}}"#);
    let parts = [
        ("weights", "--model", "required"),
        ("dflash", "--dflash-model", dflash),
        ("mtp", "--mtp-model", mtp),
        ("mmproj", "--mmproj", "default"),
    ];
    let join =
        |each: &dyn Fn(usize) -> String| (0..parts.len()).map(each).collect::<Vec<_>>().join(",");
    let components = join(&|i| {
        let (role, option, install) = parts[i];
        format!(
            r#"{{"role":"{role}","option":"{option}","install":"{install}","source":{source}}}"#
        )
    });
    let locked = join(&|i| {
        let (role, sha) = (parts[i].0, sha(i as u8 + 1));
        format!(
            r#""{role}":{{"source":{source},"files":[{{"path":"{role}.gguf","sha256":"{sha}","size":5}}]}}"#
        )
    });
    format!(
        r#"{{"name":"e","version":"1.0.0","models":[{{"id":"d","provider":"p","license":"mit","components":[{components}]}}],"lock":{{"models":{{"d":{{{locked}}}}}}}}}"#
    )
}

struct Fixture {
    root: TempDir,
    _env: std::sync::MutexGuard<'static, ()>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let lock = env::lock();
        let root = TempDir::new(name);
        env::set("GUFO_MODELS_DIR", Some(&root.join("models")));
        env::set("GUFO_EXTENSIONS_DIR", Some(&root.join("extensions")));
        Fixture { root, _env: lock }
    }

    fn store(&self) -> PathBuf {
        self.root.join("models")
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        env::set("GUFO_MODELS_DIR", None);
        env::set("GUFO_EXTENSIONS_DIR", None);
    }
}

fn run_with(host: &mut Script, config: &Config, args: &[&str]) -> i32 {
    let args: Vec<&[u8]> = args.iter().map(|a| a.as_bytes()).collect();
    run(host, config, &args).unwrap()
}

fn message(result: crate::error::Result<impl std::fmt::Debug>) -> String {
    match result {
        Err(Error::Message(text)) => String::from_utf8(text).unwrap(),
        other => panic!("{other:?}"),
    }
}

fn parse_one(text: &str) -> crate::error::Result<Vec<catalog::Model>> {
    let entry = parse(text.as_bytes()).unwrap();
    let empty = catalog::empty();
    let lock = entry.get("lock").and_then(|l| l.get("models")).unwrap_or(&empty);
    catalog::parse_models(entry.get("models").unwrap(), lock, "e", "1")
}

#[test]
fn catalog_validation_messages() {
    let good = builtin("e", "m", &[("a.bin", 1, 3)]);
    assert_eq!(parse_one(&good).unwrap()[0].components[0].files[0].size, 3);
    for (token, expected) in [
        ("9007199254740993", Some(9007199254740993)),
        ("18446744073709551615", Some(u64::MAX)),
        ("18446744073709551616", None),
        ("9007199254740993.1", None),
        ("3.0000000000000001", None),
        ("184467440737095516150e-1", Some(u64::MAX)),
        ("0.3e1", Some(3)),
        ("-0.00", Some(0)),
    ] {
        let input = good.replace(r#""size":3"#, &format!(r#""size":{token}"#));
        assert_eq!(
            parse_one(&input).ok().map(|m| m[0].components[0].files[0].size),
            expected,
            "{token}"
        );
    }
    for (from, to, expected) in [
        (r#""id":"m""#, r#""id":"M""#, "invalid model id 'M'"),
        (r#""id":"m""#, r#""id":"a..b""#, "invalid model id 'a..b'"),
        (r#""provider":"p""#, r#""provider":"""#, "model m: missing provider"),
        (
            r#""provider":"p""#,
            r#""provider":"p","automatic_download":"no""#,
            "model m: automatic_download must be true or false",
        ),
        (r#""role":"weights""#, r#""role":"9""#, "model m: invalid component role '9'"),
        (
            r#""option":"--extra""#,
            r#""option":"x""#,
            "model m: component extra: invalid option 'x'",
        ),
        (
            r#""install":"optional""#,
            r#""install":"x""#,
            "model m: install must be required, default or optional",
        ),
        (
            r#""install":"required""#,
            r#""install":"default""#,
            "model m: the --model component must be required",
        ),
        (
            r#""option":"--extra","install":"optional""#,
            r#""option":"--model","install":"required""#,
            "model m: exactly one component must fill --model",
        ),
        (r#""role":"extra""#, r#""role":"weights""#, "model m: duplicate component weights"),
        (
            r#""entry":".""#,
            r#""entry":"b.bin""#,
            "model m: component weights: entry b.bin is not one of its files",
        ),
        (r#""size":3"#, r#""size":-1"#, "model m: component weights: a.bin has no size"),
        (r#""size":3"#, r#""size":"3""#, "model m: component weights: a.bin has no size"),
        (
            r#""path":"a.bin""#,
            r#""path":"../a""#,
            "model m: component weights: unsafe file path '../a'",
        ),
    ] {
        let text = good.replacen(from, to, 1);
        assert_eq!(message(parse_one(&text)), expected, "{to}");
    }
    for (dflash, mtp) in [("default", "default"), ("required", "default")] {
        assert_eq!(
            message(parse_one(&drafting(dflash, mtp))),
            "model d: only one draft model can be installed by default, not dflash and mtp; make the others optional"
        );
    }
    for (dflash, mtp) in [("default", "optional"), ("optional", "optional")] {
        assert_eq!(parse_one(&drafting(dflash, mtp)).unwrap().len(), 1);
    }
    let stale = good.replacen(
        r#""files":[{"path":"a.bin""#,
        r#""include":["a"],"files":[{"path":"a.bin""#,
        1,
    );
    assert_eq!(
        message(parse_one(&stale)),
        "model m: component weights: models.lock.json is stale; run tools/models/lock.py"
    );
    let unlocked = good.replacen(r#""m":{"weights""#, r#""m":{"other""#, 1);
    assert_eq!(
        message(parse_one(&unlocked)),
        "model m: component weights: not in models.lock.json; run tools/models/lock.py"
    );
    let several =
        builtin("e", "m", &[("a.bin", 1, 3), ("b.bin", 2, 3)]).replacen(r#""entry":".","#, "", 1);
    assert!(
        message(parse_one(&several))
            .ends_with("several files: name the entry, or \".\" for the model directory")
    );
    let clash = builtin("e", "m", &[("x.bin", 1, 3)]);
    assert_eq!(message(parse_one(&clash)), "model m: two files at x.bin");
    let entry = parse(br#"{"models":{}}"#).unwrap();
    let models = catalog::parse_models(entry.get("models").unwrap(), &catalog::empty(), "e", "1");
    assert_eq!(message(models), "models must be an array");
}

#[test]
fn catalog_load_orders_sources_and_problems() {
    let fixture = Fixture::new("model-catalog");
    let builtins = format!(
        "[{},{},{}]",
        builtin("b", "shared", &[("a.bin", 1, 3)]),
        builtin("a", "shared", &[("a.bin", 1, 3)]),
        builtin("c", "own", &[("a.bin", 1, 3)])
    );
    let extensions = fixture.root.join("extensions");
    std::fs::create_dir_all(extensions.join("c/source")).unwrap();
    std::fs::write(
        extensions.join("installed.json"),
        r#"{"schema":1,"extensions":[{"name":"c","version":"2.0.0"}]}"#,
    )
    .unwrap();
    std::fs::write(extensions.join("c/source/extension.json"), r#"{"name":"c","models":[]}"#)
        .unwrap();
    let mut host = Script::default();
    let catalog = catalog::load(&mut host, &config(&builtins), false).unwrap();
    let ids: Vec<(&str, &str, &str)> = catalog
        .models
        .iter()
        .map(|m| (m.id.as_str(), m.extension.as_str(), m.extension_status))
        .collect();
    assert_eq!(ids, [("shared", "b", "built-in")], "the installed c replaces the built-in");
    assert_eq!(catalog.problems, [b"a: model shared is already provided by b".to_vec()]);
    std::fs::write(extensions.join("installed.json"), "{").unwrap();
    let catalog = catalog::load(&mut host, &config(&builtins), false).unwrap();
    assert_eq!(catalog.models.len(), 2);
    assert!(catalog.problems[0].starts_with(b"installed extensions: JSON parse error"));
    assert!(
        catalog::load(&mut host, &config("{"), false).is_err(),
        "the built-in catalog must parse"
    );
}

#[test]
fn registry_models_dedupe_recognition_ids() {
    let fixture = Fixture::new("model-registry");
    let index = fixture.root.join("index.json");
    let release = r#"{"version":"1.0.0","revision":"r","api_version":">= 0.0.0","platforms":[""]}"#;
    let text = format!(
        r#"{{"schema":1,"extensions":{{"r":{{"description":"R","releases":[{release}]}},"bad":{{"releases":[{release}]}}}}}}"#
    );
    std::fs::write(&index, text).unwrap();
    env::set("GUFO_EXTENSION_REGISTRY", Some(&index));
    let mut host = Script::default();
    let manifest = br#"{"providers":[{"id":"p","model_ids":["Own","own","Other"]},{"id":"q"}]}"#;
    host.metadata.insert("r".into(), Ok((manifest.to_vec(), b"{}".to_vec())));
    let builtins = format!("[{}]", builtin("b", "own", &[("a.bin", 1, 3)]));
    let mut config = config(&builtins);
    config.api_version = "0.0.0".into();
    let catalog = catalog::load(&mut host, &config, true).unwrap();
    env::set("GUFO_EXTENSION_REGISTRY", None);
    let ids: Vec<(&str, &str)> =
        catalog.models.iter().map(|m| (m.id.as_str(), m.description.as_str())).collect();
    assert_eq!(ids, [("Other", "R"), ("own", "d")]);
    assert_eq!(catalog.problems, [b"bad: no metadata for bad".to_vec()]);
    assert!(host.calls.iter().any(|c| c == "registry_metadata r,bad"));
}

#[test]
fn safe_relative_paths() {
    for (path, safe) in [
        ("a", true),
        ("a/b.c", true),
        ("..a", true),
        ("", false),
        ("/a", false),
        ("a/", false),
        ("a//b", false),
        ("./a", false),
        ("a/..", false),
        ("a\\b", false),
        ("c:a", false),
        ("a\0", false),
    ] {
        assert_eq!(safe_relative_path(path.as_bytes()), safe, "{path:?}");
    }
}

#[test]
fn source_matches_and_blob_ids() {
    use super::source::{git_blob_id, matches};
    assert!(matches("*.md", "README.md") && matches("*.md", "docs/a.md"));
    assert!(!matches("*.md", "docs/a.mdx") && !matches("d*", "docs/a.md"));
    assert!(matches("docs/*", "docs/a.md") && !matches("docs/*", "docs/x/a.md"));
    assert!(matches("", "") && !matches("", "a") && matches("*", ""));
    assert_eq!(git_blob_id(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
    assert_eq!(git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
}

fn resolved(components: &str) -> String {
    format!(
        r#"{{"id":"pkg","license":"apache-2.0","description":"D","provider":"loom","extension":"loom","extension_version":"0.2.0","components":[{components}]}}"#
    )
}

fn package(entry: &str, include: &str) -> String {
    format!(
        r#"{{"role":"model","option":"--model","repo":"o/pkg","revision":"{REV}","entry":"{entry}","include":[{include}],"exclude":["*.md"]}}"#
    )
}

#[test]
fn resolve_pins_lfs_and_git_files() {
    let fixture = Fixture::new("model-resolve");
    let store = fixture.store();
    let mut host = Script::default();
    let tree = format!(
        r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}},{{"type":"file","path":"c.json","size":6,"oid":"ce013625030ba8dba906f756967f9e9ca394464a"}},{{"type":"file","path":"R.md","size":1}},{{"type":"directory","path":"d"}}]"#,
        sha(1)
    );
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.hub.insert(format!("o/pkg/{REV}/c.json").into_bytes(), b"hello\n".to_vec());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    let model = source::resolve(&mut host, b"o/pkg", &store).unwrap();
    let files: Vec<(&str, u64)> =
        model.components[0].files.iter().map(|f| (f.path.as_str(), f.size)).collect();
    assert_eq!(files, [("w.bin", 4), ("c.json", 6)]);
    let digest = &model.components[0].files[1].sha256;
    assert_eq!(std::fs::read(store::blob_path(&store, digest)).unwrap(), b"hello\n");
    assert_eq!((model.extension_status, model.license.as_str()), ("built-in", "apache-2.0"));
    for (components, expected) in [
        (package("../x", ""), "o/pkg: invalid component model"),
        (package(".", "").replace(REV, "x"), "o/pkg: invalid component model"),
        (package(".", r#""w.bin","gone""#), "o/pkg@01234567 lacks files the package names"),
        (
            package(".", "").replace("--model", "--other"),
            "o/pkg must resolve to exactly one --model component",
        ),
    ] {
        host.resolved.insert(b"o/pkg".to_vec(), resolved(&components).into_bytes());
        assert_eq!(message(source::resolve(&mut host, b"o/pkg", &store)), expected);
    }
    host.resolved.insert(
        b"o/pkg".to_vec(),
        resolved(&package(".", "")).replace(r#""pkg""#, r#""P""#).into_bytes(),
    );
    assert_eq!(
        message(source::resolve(&mut host, b"o/pkg", &store)),
        "o/pkg resolved to an invalid ID 'P'"
    );
    host.hub.insert(format!("o/pkg/{REV}/c.json").into_bytes(), b"hellO\n".to_vec());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    assert_eq!(
        message(source::resolve(&mut host, b"o/pkg", &store)),
        "o/pkg: c.json does not match its Git object ID"
    );
    assert_eq!(
        message(source::resolve(&mut host, b"no-slash", &store)),
        "no extension resolves no-slash"
    );
}

fn installed_model(id: &str, files: &[(&str, u8)]) -> Installed {
    let files = files
        .iter()
        .map(|(path, n)| catalog::File { path: path.to_string(), size: 1, sha256: sha(*n) })
        .collect();
    let component = catalog::Component {
        role: "weights".into(),
        option: "--model".into(),
        entry: "a/b".into(),
        files,
        ..Default::default()
    };
    Installed { id: id.into(), components: vec![component], ..Default::default() }
}

#[test]
fn store_round_trip_and_checks() {
    let fixture = Fixture::new("model-store");
    let store = fixture.store();
    let mut model = installed_model("m", &[("a/b", 1)]);
    model.source = "o/m".into();
    store::write(&store, &[model.clone(), installed_model("n", &[])]).unwrap();
    let text = std::fs::read_to_string(store.join("installed.json")).unwrap();
    assert!(text.starts_with(r#"{"schema":1,"models":[{"id":"m","extension":"","extension_version":"","source":"o/m","components":[{"role":"weights","option":"--model","repo":"","revision":"","entry":"a/b","files":[{"path":"a/b","size":1,"#));
    assert!(text.ends_with("}\n"));
    assert_eq!(store::read(&store).unwrap(), [model.clone(), installed_model("n", &[])]);
    model.components[0].files[0].size = u64::MAX - 2;
    store::write(&store, &[model.clone()]).unwrap();
    assert_eq!(store::read(&store).unwrap(), [model]);
    let path = store.join("installed.json");
    for (text, expected) in [
        (r#"{"schema":2}"#, ": unsupported schema"),
        (r#"{"schema":1,"models":[{"id":"../x"}]}"#, ": invalid model id"),
    ] {
        std::fs::write(&path, text).unwrap();
        assert_eq!(message(store::read(&store)), format!("{}{expected}", path.display()));
    }
    std::fs::write(&path, r#"{"schema":1,"models":[{"id":"m","components":[{"files":[{"size":-5},{"size":1e30}]}]}]}"#).unwrap();
    let sizes: Vec<u64> =
        store::read(&store).unwrap()[0].components[0].files.iter().map(|f| f.size).collect();
    assert_eq!(sizes, [0, u64::MAX], "difference (a): sizes saturate");
    let entry = store::entry_path(&store, "m", &installed_model("m", &[]).components[0]);
    assert_eq!(entry, store.join("m").join("a").join("b"));
}

#[test]
fn materialize_links_then_clones_then_copies() {
    let fixture = Fixture::new("model-materialize");
    let store = fixture.store();
    std::fs::create_dir_all(store.join("blobs")).unwrap();
    for n in [1, 2] {
        std::fs::write(store::blob_path(&store, &sha(n)), blob(&sha(n))).unwrap();
    }
    let model = installed_model("m", &[("a/b", 1), ("c", 2), ("c", 2)]);
    let mut host = Script::default();
    store::materialize(&mut host, &store, model, &mut Vec::new()).unwrap();
    assert_eq!(std::fs::read(store.join("m/a/b")).unwrap(), blob(&sha(1)));
    assert!(host.calls.is_empty(), "hard links need no clone");
    assert!(!store.join("_m.staging").exists());
    store::collect_garbage(&store, &[installed_model("m", &[("c", 2)])]);
    assert!(
        !store::blob_path(&store, &sha(1)).exists() && store::blob_path(&store, &sha(2)).exists()
    );
    // A missing blob cannot be linked, so the clone and then the copy run.
    let mut host = Script { reflinks: true, ..Script::default() };
    let missing = installed_model("x", &[("y", 7)]);
    assert!(store::materialize(&mut host, &store, missing, &mut Vec::new()).is_err());
    assert_eq!(host.names(), ["clone_file"]);
}

#[test]
fn failed_install_keeps_files_and_records_together() {
    let fixture = Fixture::new("model-install-write-error");
    let store = fixture.store();
    let old = config(&format!("[{}]", builtin("e", "m", &[("old.bin", 1, 3)])));
    let new = config(&format!("[{}]", builtin("e", "m", &[("new.bin", 2, 3)])));
    let mut host = Script::default();
    let temporary = store.join("installed.json.tmp");

    // Force a write failure after the new files have been linked.
    std::fs::create_dir_all(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &old, &["install", "m"]), 1);
    assert!(!store.join("m").exists());
    assert!(store::read(&store).unwrap().is_empty());

    std::fs::remove_dir(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &old, &["install", "m"]), 0);
    let installed = store::read(&store).unwrap();

    // A file cannot also be a directory. Staging must fail before recording it.
    let bad = config(&format!("[{}]", builtin("e", "m", &[("a", 2, 3), ("a/b", 3, 3)])));
    assert_eq!(run_with(&mut host, &bad, &["install", "m"]), 1);
    assert_eq!(store::read(&store).unwrap(), installed);

    std::fs::create_dir(&temporary).unwrap();
    assert_eq!(run_with(&mut host, &new, &["install", "m"]), 1);
    assert_eq!(store::read(&store).unwrap(), installed);
    assert!(!store.join("m/new.bin").exists());
    assert_eq!(std::fs::read(store.join("m/old.bin")).unwrap(), blob(&sha(1)));

    // A leftover backup may be the only copy after a rollback failure.
    std::fs::remove_dir(&temporary).unwrap();
    let backup = store.join(".m.previous");
    std::fs::create_dir(&backup).unwrap();
    assert_eq!(run_with(&mut host, &new, &["install", "m"]), 1);
    assert_eq!(run_with(&mut host, &new, &["clean", "--delete"]), 0);
    std::fs::remove_dir(&backup).unwrap();
    assert_eq!(run_with(&mut host, &new, &["update", "m"]), 0);
    assert!(!backup.exists());
    assert_eq!(std::fs::read(store.join("m/new.bin")).unwrap(), blob(&sha(2)));
    assert!(!store.join("m/old.bin").exists());
    assert!(!store::blob_path(&store, &sha(1)).exists());
}

#[test]
fn connections_take_one_to_sixty_four() {
    let fixture = Fixture::new("model-connections");
    let mut host = Script::default();
    for bad in ["0", "65", "1000x", "", "-1", "99999999999999999999"] {
        assert_eq!(run_with(&mut host, &config("[]"), &["update", "--connections", bad]), 2);
    }
    let err = host.err_text();
    assert_eq!(err.matches("for '--connections <N>': takes a number from 1 to 64\n").count(), 6);
    assert_eq!(run_with(&mut host, &config("[]"), &["update", "--connections", "064"]), 0);
    drop(fixture);
}

#[test]
fn install_update_remove_verify() {
    let fixture = Fixture::new("model-commands");
    let store = fixture.store();
    let builtins = format!("[{}]", builtin("e", "m", &[("a.bin", 1, 3)]));
    let with = config(&builtins);
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["install", "m", "--connections", "3"]), 0);
    let blobs: Vec<&str> = host.fetched.iter().map(|i| i.path.as_str()).collect();
    assert_eq!(blobs, ["a.bin"]);
    let out = host.out_text();
    assert!(out.starts_with("Installing m from e 1.0.0, license mit: weights (0 MB)\n"), "{out}");
    assert!(out.contains(&format!(
        "Installed m in {}\nUse it with --model m\n",
        store.join("m").display()
    )));
    assert!(host.calls.contains(&"fetch_models 3".to_string()));
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["update"]), 0);
    assert_eq!(host.out_text(), "m is up to date\n");
    // A component the extension no longer pins moves the model.
    let moved = format!("[{}]", builtin("e", "m", &[("a.bin", 2, 3)]));
    let mut host = Script::default();
    assert_eq!(
        run_with(
            &mut host,
            &Config { builtin_models: moved.into_bytes(), ..with.clone() },
            &["update", "M"]
        ),
        1
    );
    assert_eq!(host.err_text(), "Error: model M is not installed\n");
    // The scripted blobs do not match the lock's sizes.
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["verify", "m"]), 1);
    assert_eq!(
        host.out_text(),
        "m: a.bin: wrong size\nRun gufo model install <ID> again to repair a model.\n"
    );
    assert!(!store::blob_path(&store, &sha(1)).exists(), "the damaged blob goes");
    std::fs::remove_file(store.join("m/a.bin")).unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["verify"]), 1);
    assert!(host.out_text().starts_with("m: a.bin: missing\n"));
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &config("[]"), &["update"]), 1);
    assert_eq!(
        host.err_text(),
        "m: no loaded extension offers it any more (e 1.0.0); keeping the installed files\n"
    );
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    std::fs::write(store.join("downloads").join(sha(9) + ".part"), b"x").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 0);
    assert!(host.out_text().starts_with("Removed m. Running gufo processes"));
    assert!(!store.join("downloads").join(sha(9) + ".part").exists());
    std::fs::write(store.join("downloads").join(sha(9) + ".progress"), b"x").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 0);
    assert_eq!(host.out_text(), "Removed the partial download of m\n");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["remove", "m"]), 1);
    assert_eq!(host.err_text(), "Error: model m is not installed\n");
}

/// What `resolve_arguments` reports for `gufo serve --model id`: the options
/// of the other components, after `missing provider extension` for a model
/// that is not installed.
fn resolved_options(host: &mut Script, config: &Config, id: &str) -> Vec<String> {
    let mut found = Vec::new();
    let args: [&[u8]; 4] = [b"gufo", b"serve", b"--model", id.as_bytes()];
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    resolve_arguments(host, config, &args, true, &mut |event| match event {
        Found::Replace(..) => {}
        Found::Component(c) => {
            assert!(c.present);
            found.push(text(c.option));
        }
        Found::Missing(m) => {
            assert_eq!(text(m.id), id);
            found.push(format!("missing {} {}", text(m.provider), text(m.extension)));
        }
    })
    .unwrap();
    found
}

#[test]
fn the_default_draft_model_is_reported_first() {
    let _fixture = Fixture::new("model-drafts");
    let host = &mut Script::default();
    for (dflash, mtp, optional, expected) in [
        ("default", "optional", "mtp", ["--dflash-model", "--mtp-model"]),
        ("optional", "default", "dflash", ["--mtp-model", "--dflash-model"]),
    ] {
        let config = config(&format!("[{}]", drafting(dflash, mtp)));
        assert_eq!(run_with(host, &config, &["install", "d"]), 0, "{}", host.err_text());
        // One installed draft model runs, whichever it is.
        assert_eq!(resolved_options(host, &config, "d"), [expected[0], "--mmproj"]);
        assert_eq!(run_with(host, &config, &["install", "d", "--component", optional]), 0);
        let mut both = resolved_options(host, &config, "d");
        both.retain(|option| option != "--mmproj");
        assert_eq!(both, expected);
        assert_eq!(run_with(host, &config, &["remove", "d"]), 0);
    }
}

#[test]
fn the_model_is_found_in_every_spelling() {
    let _fixture = Fixture::new("model-spellings");
    let host = &mut Script::default();
    let config = config(&format!("[{}]", drafting("default", "optional")));
    assert_eq!(run_with(host, &config, &["install", "d"]), 0, "{}", host.err_text());
    for (words, prefix) in [
        (&[&b"--model"[..], b"d"][..], &b""[..]),
        (&[b"--model=d"], b"--model="),
        (&[b"-m", b"d"], b""),
        (&[b"-m=d"], b"-m="),
        (&[b"-md"], b"-m"),
    ] {
        let args = [&[&b"gufo"[..], b"serve"], words].concat();
        let mut path = None;
        resolve_arguments(host, &config, &args, false, &mut |event| {
            if let Found::Replace(index, value) = event {
                assert_eq!(index, args.len() - 1);
                path = value.strip_prefix(prefix).map(<[u8]>::to_vec);
            }
        })
        .unwrap();
        let path = path.expect("the model is found");
        assert!(std::fs::metadata(crate::fs::path(&path)).is_ok(), "{words:?}");
    }
}

#[test]
fn a_component_the_extension_keeps_from_a_command_is_not_reported() {
    let fixture = Fixture::new("model-commands");
    let (host, config) = (&mut Script::default(), config("[]"));
    let store = fixture.store();
    std::fs::create_dir_all(&store).unwrap();
    std::fs::write(
        store.join("installed.json"),
        r#"{"schema":1,"models":[{"id":"d","extension":"e","components":[{"role":"weights","option":"--model","entry":"w"},{"role":"dflash","option":"--dflash-model","entry":"d"},{"role":"mmproj","option":"--mmproj","entry":"p"}]}]}"#,
    )
    .unwrap();
    let source = fixture.root.join("extensions").join("e").join("source");
    std::fs::create_dir_all(&source).unwrap();
    let mut options = |command: &[u8], commands: &str| {
        let manifest = format!(
            r#"{{"schema":1,"name":"e","version":"1.0.0","options":[{{"name":"--dflash-model","commands":[{commands}]}}]}}"#
        );
        std::fs::write(source.join("extension.json"), manifest).unwrap();
        let (mut found, args) = (Vec::new(), [&b"gufo"[..], command, b"--model", b"d"]);
        resolve_arguments(host, &config, &args, false, &mut |event| {
            if let Found::Component(c) = event {
                found.push(String::from_utf8_lossy(c.option).into_owned());
            }
        })
        .unwrap();
        found
    };
    let both = ["--dflash-model", "--mmproj"];
    for command in [&b"chat"[..], b"prompt", b"bench"] {
        assert_eq!(options(command, r#""serve""#), ["--mmproj"]);
    }
    assert_eq!(options(b"serve", r#""serve""#), both);
    assert_eq!(options(b"serve", r#""serve asr""#), both);
    assert_eq!(options(b"chat", r#""serve","prompt""#), both);
}

#[test]
fn a_missing_model_is_reported_with_what_an_install_adds() {
    let fixture = Fixture::new("model-missing");
    let host = &mut Script { sources: vec![("own".into(), "loomish".into())], ..Script::default() };
    let config = config(&format!("[{}]", drafting("default", "optional")));
    // The optional draft model comes last, for `--speculative mtp`.
    assert_eq!(
        resolved_options(host, &config, "d"),
        ["missing p e", "--dflash-model", "--mmproj", "--mtp-model"]
    );
    assert_eq!(resolved_options(host, &config, "own/repo"), ["missing  loomish"]);
    // Neither a typo nor a repository without a source is a known model.
    for unknown in ["dd", "other/repo", "own"] {
        assert!(resolved_options(host, &config, unknown).is_empty(), "{unknown}");
    }
    assert!(host.fetched.is_empty() && !fixture.store().exists());
    // `serve` refuses a model its extension keeps from automatic downloads.
    let manual = drafting("default", "optional");
    let manual = manual.replacen("\"provider\"", "\"automatic_download\":false,\"provider\"", 1);
    let args: [&[u8]; 4] = [b"gufo", b"serve", b"--model", b"d"];
    let manual = self::config(&format!("[{manual}]"));
    let refused = resolve_arguments(host, &manual, &args, true, &mut |_| panic!());
    assert_eq!(message(refused), "model d is not installed; run gufo model install d");
    // Every other command refuses it.
    let args: [&[u8]; 4] = [b"gufo", b"chat", b"--model", b"d"];
    let refused = resolve_arguments(host, &config, &args, false, &mut |_| panic!());
    assert_eq!(message(refused), "model d is not installed; run gufo model install d");
}

#[test]
fn ensure_installs_a_missing_model_once() {
    let fixture = Fixture::new("model-ensure");
    let config = config(&format!("[{}]", drafting("default", "optional")));
    let installed = |host: &mut Script| -> Vec<String> {
        let mut options = resolved_options(host, &config, "d");
        options.sort();
        options
    };
    let host = &mut Script::default();
    ensure(host, &config, b"d", b"").unwrap();
    assert_eq!(
        host.out_text(),
        format!(
            "Model d is not installed; downloading it to {} (--no-download turns this off)\n\
             Installing d from e 1.0.0, license mit: weights, dflash, mmproj (0 MB)\n\
             Installed d\n",
            fixture.store().display()
        )
    );
    assert_eq!(installed(host), ["--dflash-model", "--mmproj"]);
    // The server keeps running: another process must get the lock.
    assert_eq!(host.locks, 0);
    // Installed since: nothing is fetched or replaced, not even for a draft
    // model that is not there.
    let host = &mut Script::default();
    ensure(host, &config, b"d", b"--mtp-model").unwrap();
    assert!(host.fetched.is_empty() && host.out.is_empty() && host.locks == 0);
    assert_eq!(installed(host), ["--dflash-model", "--mmproj"]);

    // A requested draft model is installed beside the default one.
    assert_eq!(run_with(host, &config, &["remove", "d"]), 0);
    let host = &mut Script::default();
    ensure(host, &config, b"d", b"--mtp-model").unwrap();
    assert_eq!(installed(host), ["--dflash-model", "--mmproj", "--mtp-model"]);
}

#[test]
fn a_component_without_an_option_is_only_installed_by_role() {
    let _fixture = Fixture::new("model-optionless");
    let model = drafting("default", "optional").replacen(r#""option":"--mtp-model","#, "", 1);
    let config = config(&format!("[{model}]"));
    let host = &mut Script::default();
    ensure(host, &config, b"d", b"").unwrap();
    assert!(host.out_text().contains(": weights, dflash, mmproj ("));

    let host = &mut Script::default();
    assert_eq!(run_with(host, &config, &["install", "d", "--component", "mtp"]), 0);
    let out = host.out_text();
    assert!(out.contains("mtp") && !out.contains("mtp.gguf"), "{out}");
    let mut options = resolved_options(host, &config, "d");
    options.sort();
    assert_eq!(options, ["--dflash-model", "--mmproj"]);

    let directory = model.replacen(r#""role":"mtp","#, r#""role":"mtp","entry":".","#, 1);
    assert_eq!(
        message(parse_one(&directory)),
        "model d: component mtp: without an option, name the entry the model looks for"
    );
}

#[test]
fn ensure_uses_what_another_process_installed_meanwhile() {
    let fixture = Fixture::new("model-meanwhile");
    let config = config(&format!("[{}]", drafting("default", "optional")));
    let host = &mut Script::default();
    host.meanwhile = Some(|store| {
        let record = r#"{"schema":1,"models":[{"id":"d","components":[{"role":"weights","option":"--model","entry":"w"}]}]}"#;
        std::fs::write(store.join("installed.json"), record).unwrap();
    });
    ensure(host, &config, b"d", b"").unwrap();
    assert!(host.fetched.is_empty() && host.out.is_empty(), "{}", host.out_text());
    assert!(!fixture.store().join("d").exists());
}

#[test]
fn ensure_reports_a_store_it_cannot_write() {
    let _fixture = Fixture::new("model-readonly");
    let config = config(&format!("[{}]", drafting("default", "optional")));
    let host = &mut Script::default();
    host.failures.insert("lock_store", Error::Message(b"cannot write to /m: x".to_vec()));
    assert_eq!(message(ensure(host, &config, b"d", b"")), "cannot write to /m: x");
    assert!(host.fetched.is_empty());
}

#[test]
fn whole_repository_components_install_beside_the_model() {
    // Two repositories that both hold config.json: the second, a decoder the
    // model's own `--vae` option names, goes into a directory of its role.
    let source = format!(r#"{{"hf":"o/r","revision":"{REV}"}}"#);
    let vae = format!(r#"{{"hf":"o/vae","revision":"{REV}"}}"#);
    let file = |path: &str, n: u8| format!(r#"{{"path":"{path}","sha256":"{}","size":3}}"#, sha(n));
    let catalog = format!(
        r#"[{{"name":"e","version":"1.0.0","models":[{{"id":"m","provider":"p","license":"mit","description":"d","components":[
          {{"role":"weights","option":"--model","install":"required","entry":".","source":{source}}},
          {{"role":"vae","option":"--vae","install":"required","entry":".","source":{vae}}}]}}],
          "lock":{{"models":{{"m":{{"weights":{{"source":{source},"files":[{},{}]}},
          "vae":{{"source":{vae},"files":[{},{}]}}}}}}}}}}]"#,
        file("config.json", 1),
        file("model.bin", 2),
        file("config.json", 3),
        file("decoder/model.bin", 4),
    );
    let models = parse_one(&catalog[1..catalog.len() - 1]).unwrap();
    let vae = &models[0].components[1];
    assert_eq!(vae.entry, "vae");
    let paths: Vec<&str> = vae.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["vae/config.json", "vae/decoder/model.bin"]);
    assert_eq!(vae.repository_path(&vae.files[1]), "decoder/model.bin");

    let fixture = Fixture::new("model-whole-repositories");
    let store = fixture.store();
    let with = config(&catalog);
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["install", "m"]), 0);
    let fetched: Vec<(&str, &str)> =
        host.fetched.iter().map(|i| (i.repo.as_str(), i.path.as_str())).collect();
    assert_eq!(
        fetched,
        [
            ("o/r", "config.json"),
            ("o/r", "model.bin"),
            ("o/vae", "config.json"),
            ("o/vae", "decoder/model.bin")
        ]
    );
    let vae_directory = store.join("m").join("vae");
    assert!(host.out_text().ends_with(&format!("  --vae {}\n", vae_directory.display())));
    for path in ["config.json", "model.bin", "vae/config.json", "vae/decoder/model.bin"] {
        assert!(store.join("m").join(path).is_file(), "{path}");
    }
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["update"]), 0);
    assert_eq!(host.out_text(), "m is up to date\n");
}

#[test]
fn clean_lists_then_deletes() {
    let fixture = Fixture::new("model-clean");
    let store = fixture.store();
    let builtins = format!(
        "[{},{}]",
        builtin("e", "m", &[("a.bin", 1, 3)]),
        builtin("f", "n", &[("b.bin", 2, 3)])
    );
    let with = config(&builtins);
    for id in ["m", "n"] {
        assert_eq!(run_with(&mut Script::default(), &with, &["install", id]), 0);
    }
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
    std::fs::write(store.join("m/stale.bin"), b"xy").unwrap();
    std::fs::create_dir_all(store.join("old/sub")).unwrap();
    std::fs::write(store.join("my.gguf"), b"mine").unwrap();
    std::fs::create_dir_all(store.join("m.staging")).unwrap();
    std::fs::write(store.join(".sync.lock"), b"").unwrap();
    std::fs::write(store::blob_path(&store, &sha(7)), b"seven").unwrap();
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    for n in [8, 9] {
        std::fs::write(store.join("downloads").join(sha(n) + ".part"), b"p").unwrap();
    }
    let report = |model: &str| {
        format!(
            "blobs/{}  0 MB  no kept model lists it\n\
             downloads/{}.part  0 MB  no kept model pins it\n\
             m.staging  directory  left by an interrupted install\n\
             {model}\
             my.gguf  0 MB  not in installed.json; delete it yourself\n\
             old  directory  not in installed.json; delete it yourself\n",
            sha(7),
            sha(8)
        )
    };
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean"]), 0);
    let out = host.out_text();
    assert!(out.starts_with(&report("m/stale.bin  0 MB  not part of a kept model\n")), "{out}");
    assert!(out.contains("\n4 entries, 0 MB can be deleted from "), "{out}");
    assert!(out.ends_with("Run it again with --delete to delete them.\n"), "{out}");
    // The stray file goes with the model that holds it.
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n"]), 0);
    let out = host.out_text();
    assert!(out.starts_with(&report("m/  0 MB  installed, not kept\n")), "{out}");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "z", "--delete"]), 1);
    assert_eq!(
        host.err_text(),
        "Error: model z is neither installed nor offered by an extension\n"
    );
    assert!(store.join("m.staging").exists(), "a bad name deletes nothing");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n", "--delete"]), 0);
    let out = host.out_text();
    assert!(
        out.ends_with(
            "Deleted 4 entries, 0 MB. Running gufo processes keep open files until they exit.\n\
             Left 2 other entries; delete them yourself.\n"
        ),
        "{out}"
    );
    let ids: Vec<String> = store::read(&store).unwrap().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["n"]);
    assert!(!store.join("m").exists() && !store::blob_path(&store, &sha(1)).exists());
    assert!(store::blob_path(&store, &sha(2)).exists() && store.join("n/b.bin").exists());
    assert!(store.join(".sync.lock").exists(), "hidden entries stay");
    assert!(store.join("my.gguf").exists() && store.join("old/sub").exists(), "unknown ones too");
    assert!(store.join("downloads").join(sha(9) + ".part").exists(), "n pins it");
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n", "--delete"]), 0);
    assert_eq!(host.out_text(), "Nothing to delete\nLeft 2 other entries; delete them yourself.\n");
    std::fs::remove_file(store.join("my.gguf")).unwrap();
    std::fs::remove_dir_all(store.join("old")).unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &with, &["clean", "--keep", "n"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
}

#[test]
fn clean_keeps_repository_downloads_and_linked_models() {
    let fixture = Fixture::new("model-clean-source");
    let store = fixture.store();
    let mut model = installed_model("s", &[("w", 3)]);
    model.source = "o/s".into();
    model.components[0].entry = ".".into();
    store::write(&store, &[model]).unwrap();
    // The model directory moved to another disk, linked back.
    let disk = fixture.root.join("disk");
    std::fs::create_dir_all(&disk).unwrap();
    std::fs::write(disk.join("w"), b"abc").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&disk, store.join("s")).unwrap();
    // Windows symlinks need a privilege: the model directory stays in place.
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(store.join("s")).unwrap();
        std::fs::write(store.join("s").join("w"), b"abc").unwrap();
    }
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    // An update of o/s downloads files its record does not list yet.
    std::fs::write(store.join("downloads").join(sha(8) + ".part"), b"p").unwrap();
    let mut host = Script::default();
    assert_eq!(run_with(&mut host, &config("[]"), &["clean", "--keep", "o/s", "--delete"]), 0);
    assert_eq!(host.out_text(), "Nothing to clean\n");
    assert_eq!(std::fs::read(store.join("s/w")).unwrap(), b"abc");
    assert!(store.join("downloads").join(sha(8) + ".part").exists());
}

#[cfg(unix)]
#[test]
fn clean_reports_what_it_cannot_delete() {
    use std::os::unix::fs::PermissionsExt;
    let fixture = Fixture::new("model-clean-fail");
    let store = fixture.store();
    let locked = store.join("x.staging/locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::write(locked.join("f"), b"f").unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
    // Root ignores the mode; there is nothing to test then.
    let root = std::fs::write(locked.join("probe"), b"").is_ok();
    let mut host = Script::default();
    let status = run_with(&mut host, &config("[]"), &["clean", "--delete"]);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    if root {
        return;
    }
    assert_eq!(status, 1);
    assert!(host.err_text().starts_with("Error: cannot remove "), "{}", host.err_text());
    assert_eq!(
        host.out_text(),
        "Deleted 0 entries, 0 MB. Running gufo processes keep open files until they exit.\n"
    );
}

#[test]
fn update_of_resolved_models() {
    let fixture = Fixture::new("model-update-resolved");
    let store = fixture.store();
    let tree =
        format!(r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}}]"#, sha(1));
    let mut host = Script { sources: vec![("o".into(), "loom".into())], ..Script::default() };
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.resolved.insert(b"o/pkg".to_vec(), resolved(&package(".", "")).into_bytes());
    let config = config("[]");
    assert_eq!(run_with(&mut host, &config, &["install", "o/pkg"]), 0);
    assert!(host.out_text().starts_with("Resolving o/pkg\nInstalling o/pkg (loom 0.2.0, license apache-2.0): model o/pkg@01234567 (0 MB)\n"));
    assert_eq!(run_with(&mut host, &config, &["install", "o/pkg", "--component", "x"]), 1);
    assert!(host.err_text().ends_with(
        "Error: --component applies to declared models; a resolved model installs every component\n"
    ));
    // The source now names another ID: the old record goes.
    host.resolved.insert(
        b"o/pkg".to_vec(),
        resolved(&package(".", "")).replace(r#""pkg""#, r#""pkg2""#).into_bytes(),
    );
    let tree =
        format!(r#"[{{"type":"file","path":"w.bin","size":4,"lfs":{{"oid":"{}"}}}}]"#, sha(2));
    host.hub
        .insert(format!("models/o/pkg/tree/{REV}?recursive=true").into_bytes(), tree.into_bytes());
    host.out.clear();
    assert_eq!(run_with(&mut host, &config, &["update", "O/PKG"]), 0);
    assert_eq!(host.out_text(), "Updating o/pkg\nUpdated o/pkg\n");
    let ids: Vec<String> = store::read(&store).unwrap().into_iter().map(|m| m.id).collect();
    assert_eq!(ids, ["pkg2"]);
    assert!(!store.join("pkg").exists());
    // An unresolvable source keeps its files with status 1.
    host.resolved.clear();
    host.err.clear();
    assert_eq!(run_with(&mut host, &config, &["update"]), 1);
    assert_eq!(
        host.err_text(),
        "o/pkg: no extension resolves o/pkg; keeping the installed files\n"
    );
}

const ADAPTER: &str = "https://huggingface.co/O/N/blob/main/lora/Style.gguf";

/// The Hub's answer for `O/N` at branch `main`, whose folder `lora` holds
/// `files` (name, sha digit).
fn adapter_hub(host: &mut Script, commit: &str, files: &[(&str, u8)]) {
    let files: Vec<String> = (files.iter())
        .map(|(name, n)| {
            let sha = sha(*n);
            format!(r#"{{"rfilename":"lora/{name}","size":4,"lfs":{{"sha256":"{sha}"}}}}"#)
        })
        .chain([r#"{"rfilename":"lora/card.json","size":4,"blobId":"x"}"#.to_owned()])
        .collect();
    let siblings = files.join(",");
    let about =
        format!(r#"{{"sha":"{commit}","cardData":{{"license":"mit"}},"siblings":[{siblings}]}}"#);
    host.hub.insert(b"models/O/N/revision/main?blobs=true".to_vec(), about.into_bytes());
}

#[test]
fn an_adapter_installs_and_updates_by_its_link() {
    let fixture = Fixture::new("model-adapter");
    let (store, config) = (fixture.store(), config("[]"));
    let host = &mut Script::default();
    adapter_hub(host, REV, &[("Style.gguf", 1)]);
    let other_spelling = "https://hf.co/O/N/resolve/main/lora/Style.gguf?download=true";
    assert_eq!(run_with(host, &config, &["install", other_spelling]), 0, "{}", host.err_text());
    assert_eq!(
        host.out_text(),
        format!(
            "Resolving {ADAPTER}\nInstalling {ADAPTER} (license mit): lora O/N@01234567 (0 MB)\nInstalled style in {}\nUse it with --lora style\n",
            store.join("style").display()
        )
    );
    assert_eq!(std::fs::read(store.join("style/lora/Style.gguf")).unwrap(), blob(&sha(1)));
    assert_eq!(store::read(&store).unwrap()[0].source, ADAPTER);
    // Installing it again keeps its ID; the same file in another repository gets a longer one.
    assert_eq!(run_with(host, &config, &["install", ADAPTER]), 0, "{}", host.err_text());
    let body = host.hub[&b"models/O/N/revision/main?blobs=true"[..]].clone();
    host.hub.insert(b"models/P/N/revision/main?blobs=true".to_vec(), body);
    assert_eq!(run_with(host, &config, &["install", &ADAPTER.replace("/O/", "/P/")]), 0);
    let ids = || store::read(&store).unwrap().into_iter().map(|m| m.id).collect::<Vec<_>>();
    assert_eq!(ids(), ["p-n-style", "style"]);

    // The branch moves without changing the file, then with another one.
    host.out.clear();
    let commit = REV.replace('0', "a");
    adapter_hub(host, &commit, &[("Style.gguf", 1)]);
    assert_eq!(run_with(host, &config, &["update", "style"]), 0);
    adapter_hub(host, &commit, &[("Style.gguf", 2)]);
    assert_eq!(run_with(host, &config, &["update", ADAPTER]), 0, "{}", host.err_text());
    assert_eq!(host.out_text(), "style is up to date\nUpdating style\nUpdated style\n");
    assert_eq!(std::fs::read(store.join("style/lora/Style.gguf")).unwrap(), blob(&sha(2)));
    // A file that is gone keeps the installed one.
    host.err.clear();
    adapter_hub(host, &commit, &[]);
    assert_eq!(run_with(host, &config, &["update", "style"]), 1);
    assert_eq!(
        host.err_text(),
        format!("style: {ADAPTER} does not exist; keeping the installed files\n")
    );

    host.out.clear();
    assert_eq!(run_with(host, &config, &["list", "--json"]), 0);
    assert!(host.out_text().contains(&format!(r#""source":"{ADAPTER}","path":""#)));
    assert_eq!(run_with(host, &config, &["clean", "--keep", ADAPTER, "--delete"]), 0);
    assert_eq!(ids(), ["style"]);
    assert_eq!(run_with(host, &config, &["remove", ADAPTER]), 0, "{}", host.err_text());
    assert!(ids().is_empty() && !store.join("style").exists());
}

#[test]
fn a_link_must_name_one_adapter() {
    let fixture = Fixture::new("model-adapter-link");
    let (store, config) = (fixture.store(), config("[]"));
    let host = &mut Script::default();
    let folder = "https://huggingface.co/O/N/tree/main/lora";
    let mut refused = |files: &[(&str, u8)], link: &str| {
        adapter_hub(host, REV, files);
        host.err.clear();
        assert_eq!(run_with(host, &config, &["install", link]), 1, "{link}");
        host.err_text().to_string()
    };
    for (files, link, expected) in [
        (&[][..], folder, "holds no .gguf or .safetensors file"),
        (&[("a.gguf", 1), ("b.gguf", 2)], folder, "holds 2 adapters; link to one file"),
        (&[("m-00001-of-00002.gguf", 1)], folder, "is a part of a model, not a LoRA adapter"),
        (&[], &ADAPTER.replace("Style.gguf", "card.json"), "card.json is no LoRA adapter"),
        (&[], "https://huggingface.co/O/N", "links to no LoRA adapter; give https://"),
    ] {
        let error = refused(files, link);
        assert!(error.contains(expected), "{error}");
    }
    assert!(store::read(&store).unwrap().is_empty());
    // A folder follows its only adapter, whose ID stays.
    adapter_hub(host, REV, &[("Style.gguf", 1)]);
    assert_eq!(run_with(host, &config, &["install", folder]), 0, "{}", host.err_text());
    adapter_hub(host, REV, &[("Style-v2.gguf", 2)]);
    assert_eq!(run_with(host, &config, &["update"]), 0, "{}", host.err_text());
    let model = store::read(&store).unwrap().remove(0);
    assert_eq!((&model.id[..], &model.components[0].entry[..]), ("style", "lora/Style-v2.gguf"));
}

#[test]
fn adapters_stay_apart_from_each_other_and_from_models() {
    let fixture = Fixture::new("model-adapter-apart");
    let store = fixture.store();
    let host = &mut Script::default();
    adapter_hub(host, REV, &[("Style.gguf", 1), ("style.gguf", 2), ("Bad.gguf", 3)]);
    let lower = ADAPTER.replace("Style", "style");
    for link in [ADAPTER, &lower] {
        assert_eq!(run_with(host, &config("[]"), &["install", link]), 0, "{}", host.err_text());
    }
    let ids = || store::read(&store).unwrap().into_iter().map(|m| m.id).collect::<Vec<_>>();
    assert_eq!(ids(), ["o-n-style", "style"]);

    // An extension offers a model `style` later: neither stands for the other.
    let offered = config(&format!("[{}]", builtin("e", "style", &[("a.bin", 1, 3)])));
    host.out.clear();
    assert_eq!(run_with(host, &offered, &["list"]), 0);
    let listed = host.out_text();
    assert!(listed.contains("available") && !listed.contains("update available"), "{listed}");
    assert!(listed.contains(ADAPTER), "{listed}");
    host.err.clear();
    assert_eq!(run_with(host, &offered, &["install", "style"]), 1);
    assert_eq!(
        host.err_text(),
        "Error: style is the ID of an installed LoRA adapter; remove that first\n"
    );
    assert_eq!(run_with(host, &offered, &["remove", "style"]), 0);
    assert_eq!(run_with(host, &offered, &["install", "style"]), 0, "{}", host.err_text());

    // A link to a commit needs no network to be up to date.
    let body = host.hub[&b"models/O/N/revision/main?blobs=true"[..]].clone();
    let pinned = format!("models/O/N/revision/{REV}?blobs=true").into_bytes();
    host.hub.insert(pinned, body.clone());
    let commit = lower.replace("/main/", &format!("/{REV}/"));
    assert_eq!(run_with(host, &offered, &["remove", "o-n-style"]), 0);
    assert_eq!(run_with(host, &offered, &["install", &commit]), 0, "{}", host.err_text());
    host.hub.clear();
    host.out.clear();
    assert_eq!(run_with(host, &offered, &["update", &commit]), 0, "{}", host.err_text());
    assert_eq!(host.out_text(), "o-n-style is up to date\n");

    // The Hub's SHA-256 names a file in the store.
    let hostile = String::from_utf8(body).unwrap().replace(&sha(3), &"../".repeat(22)[..64]);
    host.hub.insert(b"models/O/N/revision/main?blobs=true".to_vec(), hostile.into_bytes());
    host.err.clear();
    let bad = ADAPTER.replace("Style", "Bad");
    assert_eq!(run_with(host, &offered, &["install", &bad]), 1);
    assert_eq!(host.err_text(), "Error: O/N: no SHA-256 for lora/Bad.gguf\n");
}

#[test]
fn lora_options_take_an_installed_adapter() {
    let fixture = Fixture::new("model-adapter-option");
    let config = config("[]");
    let host = &mut Script::default();
    adapter_hub(host, REV, &[("Style.gguf", 1)]);
    assert_eq!(run_with(host, &config, &["install", ADAPTER]), 0, "{}", host.err_text());
    let path = fixture.store().join("style").join(crate::fs::path(b"lora/Style.gguf"));
    let path = crate::fs::preferred(path).display().to_string();
    let mut resolve = |words: &[&str]| {
        let mut args: Vec<Vec<u8>> = [&["gufo", "serve", "llm"], words]
            .concat()
            .iter()
            .map(|word| word.as_bytes().to_vec())
            .collect();
        let given = args.clone();
        let given: Vec<&[u8]> = given.iter().map(Vec::as_slice).collect();
        resolve_arguments(host, &config, &given, false, &mut |event| match event {
            Found::Replace(index, value) => args[index] = value.to_vec(),
            other => panic!("{other:?}"),
        })?;
        let args = args[3..].iter().map(|arg| String::from_utf8(arg.clone()).unwrap());
        Ok::<_, Error>(args.collect::<Vec<_>>())
    };
    let link = format!("{ADAPTER}:-0.5");
    for (words, expected) in [
        (&["--lora", "style"][..], vec!["--lora".to_owned(), path.clone()]),
        (&["--lora=style"], vec![format!("--lora={path}")]),
        (&["--lora", ADAPTER], vec!["--lora".to_owned(), path.clone()]),
        (&["--lora", "mine=style"], vec!["--lora".to_owned(), format!("mine={path}")]),
        (&["--lora-scaled=style:0.5"], vec![format!("--lora-scaled={path}:0.5")]),
        (&["--lora-scaled", &link], vec!["--lora-scaled".to_owned(), format!("{path}:-0.5")]),
        (&["--lora", "other.gguf,style"], vec!["--lora".to_owned(), format!("other.gguf,{path}")]),
        (&["--lora", "\"style\""], vec!["--lora".to_owned(), "\"style\"".to_owned()]),
        (&["--", "--lora", "style"], ["--", "--lora", "style"].map(str::to_owned).to_vec()),
        (&["--lora", "unknown"], vec!["--lora".to_owned(), "unknown".to_owned()]),
        (&["--lora"], vec!["--lora".to_owned()]),
    ] {
        assert_eq!(resolve(words).unwrap(), expected, "{words:?}");
    }
    let missing = ADAPTER.replace("Style", "Other");
    let expected = format!("adapter {missing} is not installed; run gufo model install {missing}");
    assert_eq!(message(resolve(&["--lora", &missing])), expected);
    let expected = "style is a LoRA adapter, not a model; pass it with --lora";
    assert_eq!(message(resolve(&["--model", "style"])), expected);
}

#[test]
fn list_widths_and_json() {
    let fixture = Fixture::new("model-list");
    let builtins = format!(
        "[{}]",
        builtin("extension-name", "a-long-model-id", &[("a.bin", 1, 2_500_000_000)])
    );
    let mut host = Script {
        sources: vec![("z".into(), "zz".into()), ("o".into(), "loom".into())],
        ..Script::default()
    };
    assert_eq!(run_with(&mut host, &config(&builtins), &["list"]), 0);
    let store = fixture.store();
    let expected = format!(
        "Models (installed in {}):\n  ID               EXTENSION       SIZE      STATUS     DESCRIPTION\n  a-long-model-id  extension-name  2.5 GB    available  d\n\nAny loom model installs by its repository: gufo model install o/<NAME>\n(https://huggingface.co/o)\n\nAny zz model installs by its repository: gufo model install z/<NAME>\n(https://huggingface.co/z)\n",
        store.display()
    );
    assert_eq!(host.out_text(), expected);
    host.out.clear();
    assert_eq!(run_with(&mut host, &config(&builtins), &["list", "--json"]), 0);
    assert!(
        host.out_text().contains(r#""defaultBytes":2500000000,"components":[{"role":"weights""#)
    );
    assert_eq!(run_with(&mut host, &config(&builtins), &["list", "x"]), 2);
    assert_eq!(bytes(999_999_999), "1000 MB");
    assert_eq!(bytes(1_050_000_000), "1.1 GB");
    assert_eq!(bytes(0), "0 MB");
    let _ = Catalog::default();
    let _ = Path::new("");
}
