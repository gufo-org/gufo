//! Command flows over the scripted host: messages, call order, cleanup on
//! failure and the store files.

use crate::config::Config;
use crate::digest;
use crate::error::Error;
use crate::fs;
use crate::host::test::Script;
use crate::host::{Stream, env};
use std::path::{Path, PathBuf};
use std::sync::MutexGuard;

struct Fixture {
    root: PathBuf,
    store: PathBuf,
    sdk: PathBuf,
    registry: PathBuf,
    _env: MutexGuard<'static, ()>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
        for name in ["GUFO_EXTENSIONS_DIR", "GUFO_SDK_DIR", "GUFO_EXTENSION_REGISTRY"] {
            env::set(name, None);
        }
    }
}

fn fixture(name: &str) -> Fixture {
    let guard = env::lock();
    let root = fs::scratch(&format!("command-{name}"));
    let store = root.join("store");
    let sdk = root.join("sdk");
    let registry = root.join("index.json");
    std::fs::create_dir_all(&sdk).unwrap();
    let cmake = root.join("cmake");
    std::fs::write(&cmake, b"").unwrap();
    std::fs::write(
        sdk.join("sdk.json"),
        format!(
            r#"{{"build_id":"bid","cmake":{},"generator":"Unix Makefiles","host_extensions":["base"]}}"#,
            quoted(&cmake)
        ),
    )
    .unwrap();
    std::fs::write(&registry, br#"{"schema":1,"extensions":{}}"#).unwrap();
    env::set("GUFO_EXTENSIONS_DIR", Some(&store));
    env::set("GUFO_SDK_DIR", Some(&sdk));
    env::set("GUFO_EXTENSION_REGISTRY", Some(&registry));
    Fixture { root, store, sdk, registry, _env: guard }
}

pub fn config() -> Config {
    Config {
        build_id: "bid".into(),
        api_version: "0.3.2".into(),
        os_name: "Linux".into(),
        module_suffix: ".so".into(),
        user_data_directory: None,
        builtin_models: Vec::new(),
        user_cache_directory: None,
    }
}

fn host() -> Script {
    Script { builtins: vec![("core".into(), "1.0.0".into())], ..Script::default() }
}

fn run(host: &mut Script, args: &[&str]) -> Result<i32, Error> {
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    super::run(host, &config(), &args)
}

fn source(root: &Path, name: &str, version: &str) -> PathBuf {
    let source = root.join(format!("src-{name}-{version}"));
    std::fs::create_dir_all(source.join(".git")).unwrap();
    std::fs::write(source.join(".git/config"), b"ignored").unwrap();
    std::fs::write(
        source.join("extension.json"),
        format!(r#"{{"name":"{name}","version":"{version}","providers":[]}}"#),
    )
    .unwrap();
    source
}

fn digest_of(tree: &Path) -> String {
    let copy = tree.with_extension("copy");
    let mut script = Script::default();
    crate::host::Host::copy_source(&mut script, tree, &copy).unwrap();
    let digest = digest::tree(&mut script, &copy).unwrap();
    std::fs::remove_dir_all(copy).unwrap();
    digest
}

/// `path` as a quoted JSON string, as installed.json and `list --json` write it:
/// a Windows path escapes its backslashes.
fn quoted(path: &Path) -> String {
    let value = crate::fields::string(path.to_str().unwrap());
    gufo_json::dump(&value, gufo_json::Numbers::AsParsed).unwrap()
}

fn text(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn usage_and_argument_errors() {
    let _fixture = fixture("usage");
    let mut host = self::host();
    assert_eq!(run(&mut host, &[]), Ok(2));
    assert!(host.err_text().starts_with("error: 'gufo extension' requires a subcommand"));
    for help in ["--help", "-h"] {
        let mut host = Script::default();
        assert_eq!(run(&mut host, &[help, "ignored"]), Ok(0));
        assert!(host.out_text().contains("Usage: gufo extension <COMMAND>"), "{}", host.out_text());
        assert!(host.out_text().contains("install"));
    }
    for (args, message) in [
        (&["install"][..], "error: the following required arguments were not provided"),
        (&["install", "--yes"], "error: the following required arguments were not provided"),
        (&["install", "a", "b"], "error: unexpected argument 'b' found"),
        (&["install", "--force", "a"], "error: unexpected argument '--force' found"),
        (&["install", "", "B"], "error: unexpected argument 'B' found"),
        (&["list", "x"], "error: unexpected argument 'x' found"),
        (&["remove"], "error: the following required arguments were not provided"),
        (&["remove", "a", "b"], "error: unexpected argument 'b' found"),
        (&["bogus"], "error: unrecognized subcommand 'bogus'"),
    ] {
        let mut host = self::host();
        assert_eq!(run(&mut host, args), Ok(2), "{args:?}");
        assert!(host.err_text().starts_with(message), "{args:?}: {}", host.err_text());
        assert!(host.out.is_empty());
    }
    for (args, message) in [
        (
            &["install", "update"][..],
            "'update' is a command: did you mean 'gufo extension update'?",
        ),
        (&["update", "missing"], "extension missing is not installed"),
        (&["remove", "missing"], "extension missing is not installed"),
        // A repeated flag is accepted, as before the clap parser.
        (
            &["install", "update", "--yes", "--yes"],
            "'update' is a command: did you mean 'gufo extension update'?",
        ),
    ] {
        let mut host = self::host();
        assert_eq!(run(&mut host, args), Ok(1), "{args:?}");
        assert_eq!(host.err_text(), format!("Error: {message}\n"), "{args:?}");
        assert!(host.out.is_empty());
    }
}

#[test]
fn installs_updates_lists_and_removes_a_local_source() {
    let f = fixture("local");
    let source = source(&f.root, "demo", "0.1.0");
    let canonical = std::fs::canonicalize(&source).unwrap();
    let mut host = self::host();
    let source_arg = source.to_str().unwrap();
    assert_eq!(run(&mut host, &["install", source_arg, "--yes"]), Ok(0), "{}", host.err_text());
    let digest = digest_of(&source);
    assert_eq!(
        host.out_text(),
        format!("Installed demo 0.1.0 ({}, sha256 {})\n", canonical.display(), &digest[..12])
    );
    assert!(
        host.err_text()
            .starts_with(&format!("WARNING: {} has not been validated", canonical.display()))
    );
    assert_eq!(
        host.names(),
        [
            "canonical",
            "lock_store",
            "copy_source",
            "sha256_begin",
            "sha256_finish",
            "builtin_extensions",
            "check_conflicts_builtin",
            "check_dependencies",
            "module_build_id",
            "run",
            "run",
            "verify_module",
        ]
    );
    assert_eq!(host.locks, 1);
    assert!(host.calls.contains(&"check_dependencies base|".to_string()));
    let module = f.store.join("demo/modules/build.so");
    assert_eq!(std::fs::read(&module).unwrap(), b"module");
    assert!(!f.store.join(".staging").exists());
    assert!(!f.store.join("demo/source/.git").exists());
    let state = format!(
        r#"{{"schema":1,"extensions":[{{"name":"demo","version":"0.1.0","source":{{"kind":"path","location":{},"revision":""}},"digest":"{digest}","replace_builtin":false}}]}}"#,
        quoted(&canonical)
    ) + "\n";
    assert_eq!(text(&f.store.join("installed.json")), state);
    let configure = &host.calls[9];
    assert_eq!(
        configure,
        &format!(
            "run {} -S {} -B {} -G Unix Makefiles -C {} -DGUFO_EXTENSION_DIRS={} -DGUFO_EXTENSION_MODULES=demo",
            f.root.join("cmake").display(),
            f.sdk.display(),
            f.store.join(".staging").join("build").display(),
            f.sdk.join("profile.cmake").display(),
            f.store.join(".staging").join("source").display(),
        )
    );
    // Let CMake honor CMAKE_BUILD_PARALLEL_LEVEL or its native default.
    assert_eq!(
        host.calls[10],
        format!(
            "run {} --build {} --target gufo_ext_module_demo",
            f.root.join("cmake").display(),
            f.store.join(".staging").join("build").display(),
        )
    );

    // A second extension conflicts with the first through the host.
    let other = self::source(&f.root, "other", "0.2.0");
    let mut host = self::host();
    run(&mut host, &["install", other.to_str().unwrap(), "--yes"]).unwrap();
    assert!(host.calls.contains(&"check_conflicts_installed demo".to_string()));

    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert_eq!(
        host.out_text(),
        format!(
            "Extensions (installed in {}):\n  core 1.0.0  [built-in]\n  demo 0.1.0  [installed, ready]  {}\n  other 0.2.0  [installed, ready]  {}\n",
            f.store.display(),
            canonical.display(),
            std::fs::canonicalize(&other).unwrap().display()
        )
    );

    std::fs::remove_file(&module).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list", "--json"]), Ok(0));
    let json = host.out_text();
    assert!(json.starts_with(&format!(
        r#"{{"buildId":"bid","store":{},"registry":{},"registryError":"","extensions":[{{"name":"core","version":"1.0.0","description":"","builtin":true,"installed":false,"status":"","newest":"","reason":""}},{{"name":"demo","version":"0.1.0","description":"","builtin":false,"installed":true,"status":"needs update","newest":"","reason":"","sourceKind":"path","source":"#,
        quoted(&f.store),
        quoted(&f.registry)
    )), "{json}");
    assert!(json.ends_with("}]}\n"));

    let mut host = self::host();
    assert_eq!(run(&mut host, &["update"]), Ok(0), "{}", host.err_text());
    assert_eq!(host.out_text(), "other 0.2.0 is up to date\nUpdated demo 0.1.0 for this gufo\n");
    assert_eq!(std::fs::read(&module).unwrap(), b"module");
    assert!(host.calls.contains(&format!(
        "run {} --build {} --target gufo_ext_module_demo",
        f.root.join("cmake").display(),
        f.store.join("demo").join("build").display(),
    )));
    assert!(!f.store.join("demo/modules/build.so.new").exists());
    assert!(!f.store.join("demo/build").exists());
    let mut host = self::host();
    assert_eq!(run(&mut host, &["update", "demo"]), Ok(0));
    assert_eq!(host.out_text(), "demo 0.1.0 is up to date\n");
    assert!(!host.names().contains(&"run"));

    let mut host = self::host();
    assert_eq!(run(&mut host, &["remove", "demo"]), Ok(0));
    assert_eq!(host.out_text(), "Removed demo. Running gufo processes keep it until they exit.\n");
    assert!(!f.store.join("demo").exists());
    assert!(text(&f.store.join("installed.json")).contains(r#""name":"other""#));
    assert!(!text(&f.store.join("installed.json")).contains(r#""name":"demo""#));
}

#[test]
fn confirmation_and_refusals_stop_before_the_store() {
    let f = fixture("confirm");
    let source = source(&f.root, "demo", "0.1.0");
    let mut host = self::host();
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap()]), Ok(1));
    assert!(host.err_text().ends_with(
        "Review the source before continuing.\nError: pass --yes to install unvalidated code without a terminal\n"
    ));
    let mut host = self::host();
    host.answers.push_back(Some(b"n".to_vec()));
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap()]), Ok(1));
    assert!(host.err_text().ends_with("Continue? [y/N] Not installed.\n"));
    assert_eq!(host.locks, 0);
    assert!(!f.store.exists());

    for (builtin, flag, message) in [
        ("demo", None, "demo is built into this gufo; pass --replace-builtin to replace it"),
        ("core", Some("--replace-builtin"), "--replace-builtin: this gufo has no built-in demo"),
    ] {
        let mut host = self::host();
        host.builtins = vec![(builtin.into(), "1.0.0".into())];
        let mut args = vec!["install", source.to_str().unwrap(), "--yes"];
        args.extend(flag);
        assert_eq!(run(&mut host, &args), Ok(1));
        assert!(host.err_text().ends_with(&format!("Error: {message}\n")), "{}", host.err_text());
        assert!(!f.store.join("installed.json").exists());
    }
    let mut host = self::host();
    host.builtins = vec![("demo".into(), "1.0.0".into())];
    run(&mut host, &["install", source.to_str().unwrap(), "--yes", "--replace-builtin"]).unwrap();
    assert!(host.calls.contains(&"check_conflicts_builtin demo".to_string()));
    assert!(text(&f.store.join("installed.json")).contains(r#""replace_builtin":true"#));

    std::fs::write(source.join("extension.json"), br#"{"name":"Bad"}"#).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert!(host.err_text().ends_with("Error: invalid extension name 'Bad'\n"));
    std::fs::write(source.join("extension.json"), b"{").unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert!(host.err_text().contains("Error: JSON parse error: "), "{}", host.err_text());
}

#[test]
fn failures_keep_the_store() {
    let f = fixture("failures");
    let source = source(&f.root, "demo", "0.1.0");
    let mut host = self::host();
    host.statuses.insert(b"-S".to_vec(), 1);
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert!(host.err_text().ends_with("Error: configuring extension demo failed: exit\n"));
    assert!(!f.store.join("installed.json").exists());
    assert!(!f.store.join("demo").exists());

    let mut host = self::host();
    host.failures.insert("verify_module", Error::Message(b"bad module".to_vec()));
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert!(host.err_text().ends_with("Error: bad module\n"));
    assert!(!f.store.join("installed.json").exists());

    // A non-std exception ends the call with nothing more written.
    let mut host = self::host();
    host.failures.insert("check_conflicts_builtin", Error::Stopped);
    assert_eq!(
        run(&mut host, &["install", source.to_str().unwrap(), "--yes"]),
        Err(Error::Stopped)
    );
    assert!(!host.err_text().contains("Error:"));
    assert!(host.out.is_empty());
}

#[test]
fn installs_git_sources_and_registry_releases() {
    let f = fixture("git");
    let repository = source(&f.root, "demo", "0.1.0");
    let digest = digest_of(&repository);
    let mut host = self::host();
    host.repository = Some(repository.clone());
    host.head = b"0123abcd\nrest".to_vec();
    assert_eq!(run(&mut host, &["install", "https://h/demo@v1", "--yes"]), Ok(1));
    assert!(host.err_text().contains("  - Git (git)\n"), "{}", host.err_text());
    host.executables.insert(b"git".to_vec(), b"/bin/git".to_vec());
    host.err.clear();
    assert_eq!(
        run(&mut host, &["install", "https://h/demo@v1", "--yes"]),
        Ok(0),
        "{}",
        host.err_text()
    );
    assert_eq!(host.out_text(), "Installed demo 0.1.0 (https://h/demo@0123abcd)\n");
    let clone = f.store.join(".fetch").join("clone");
    assert!(host.calls.contains(&format!(
        "run git -c core.autocrlf=false clone --quiet --config core.autocrlf=false https://h/demo {}",
        clone.display()
    )));
    assert!(
        host.calls
            .contains(&format!("run git -C {} checkout --quiet --detach v1", clone.display()))
    );
    assert!(!f.store.join(".fetch").exists());

    let mut host = self::host();
    host.executables.insert(b"git".to_vec(), b"/bin/git".to_vec());
    host.statuses.insert(b"-c".to_vec(), 128);
    assert_eq!(run(&mut host, &["install", "https://h/demo@v2", "--yes"]), Ok(1));
    assert!(host.err_text().ends_with("Error: cannot fetch https://h/demo@v2: exit\n"));

    // Registry: a tampered tree is refused before building.
    let index = |digest: &str| {
        format!(
            r#"{{"schema":1,"extensions":{{"demo":{{"source":"https://h/demo","description":"Demo","releases":[
              {{"version":"0.2.0","revision":"r2","digest":"sha256:{digest}","api_version":">= 0.3.0","platforms":["linux"]}}]}}}}}}"#
        )
    };
    std::fs::write(&f.registry, index(&"0".repeat(64))).unwrap();
    let mut host = self::host();
    host.executables.insert(b"git".to_vec(), b"/bin/git".to_vec());
    host.repository = Some(repository.clone());
    host.head = b"r2\n".to_vec();
    assert_eq!(run(&mut host, &["install", "demo"]), Ok(1));
    assert_eq!(
        host.err_text(),
        format!(
            "Installing demo 0.2.0, reviewed at r2, from {}\nError: demo at r2 does not match its reviewed release: sha256 {digest}, the registry lists {}\n",
            f.registry.display(),
            "0".repeat(64)
        )
    );
    assert!(!host.names().contains(&"verify_module"));

    std::fs::write(&f.registry, index(&digest)).unwrap();
    let mut host = self::host();
    host.executables.insert(b"git".to_vec(), b"/bin/git".to_vec());
    host.repository = Some(repository.clone());
    host.head = b"r2\n".to_vec();
    assert_eq!(run(&mut host, &["install", "demo"]), Ok(0), "{}", host.err_text());
    assert_eq!(
        host.out_text(),
        "Installed demo 0.1.0 (reviewed release from the extension registry, https://h/demo@r2)\n"
    );
    let mut host = self::host();
    host.executables.insert(b"git".to_vec(), b"/bin/git".to_vec());
    host.repository = Some(repository.clone());
    host.head = b"r2\n".to_vec();
    assert_eq!(run(&mut host, &["update"]), Ok(0), "{}", host.err_text());
    assert_eq!(
        host.out_text(),
        "Updated demo 0.1.0 to 0.1.0 (reviewed release from the extension registry, https://h/demo@r2)\n"
    );
    assert!(!host.names().contains(&"ask"));

    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert!(
        host.out_text().contains("  demo 0.1.0  [installed, ready; 0.2.0 available]  Demo\n"),
        "{}",
        host.out_text()
    );
    assert_eq!(run(&mut host, &["install", "demo@9.9.9"]), Ok(1));
    assert!(host.err_text().ends_with("Error: the extension registry has no demo release 9.9.9\n"));
}

#[test]
fn warns_about_an_installed_release_the_registry_no_longer_lists() {
    // Issue #1620: a ready registry install whose release the
    // registry withdrew. It is reported, never removed or disabled.
    let f = fixture("unlisted");
    std::fs::create_dir_all(f.store.join("demo/source")).unwrap();
    std::fs::create_dir_all(f.store.join("demo/modules")).unwrap();
    std::fs::write(f.store.join("demo/source/extension.json"), br#"{"name":"demo"}"#).unwrap();
    let module = f.store.join("demo/modules/build.so");
    std::fs::write(&module, b"module").unwrap();
    std::fs::write(
        f.store.join("installed.json"),
        br#"{"schema":1,"extensions":[{"name":"demo","version":"0.1.0","source":{"kind":"registry","location":"https://h/demo","revision":"r1"},"digest":"d","replace_builtin":false}]}"#,
    )
    .unwrap();
    let warning = "Warning: demo 0.1.0 is no longer listed in the extension registry; it stays installed until 'gufo extension remove demo'\n";
    let index = |revision: &str| {
        format!(
            r#"{{"schema":1,"extensions":{{"demo":{{"source":"https://h/demo","releases":[
              {{"version":"0.1.0","revision":"{revision}","digest":"sha256:d","api_version":">= 0.3.0","platforms":["linux"]}}]}}}}}}"#
        )
    };

    // Withdrawn: the extension is gone, then only another revision is listed.
    for registry in [r#"{"schema":1,"extensions":{}}"#.to_owned(), index("r2")] {
        std::fs::write(&f.registry, &registry).unwrap();
        let mut host = self::host();
        assert_eq!(run(&mut host, &["list"]), Ok(0));
        assert_eq!(host.err_text(), warning, "{registry}");
        assert!(
            host.out_text()
                .contains("  demo 0.1.0  [installed, ready; no longer listed in the registry]\n"),
            "{}",
            host.out_text()
        );
        let mut host = self::host();
        assert_eq!(run(&mut host, &["list", "--json"]), Ok(0));
        assert!(host.out_text().contains(r#""unlisted":true"#), "{}", host.out_text());
        assert!(host.err.is_empty());
        let mut host = self::host();
        assert_eq!(run(&mut host, &["update"]), Ok(0), "{}", host.err_text());
        assert_eq!(host.err_text(), warning);
        assert!(host.out.is_empty(), "{}", host.out_text());
        assert_eq!(std::fs::read(&module).unwrap(), b"module");
        assert!(text(&f.store.join("installed.json")).contains(r#""revision":"r1""#));
    }

    // Still listed at its revision: up to date, no warning.
    std::fs::write(&f.registry, index("r1")).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["update"]), Ok(0));
    assert_eq!(host.out_text(), "demo 0.1.0 is up to date\n");
    assert!(host.err.is_empty());
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list", "--json"]), Ok(0));
    assert!(host.out_text().contains(r#""unlisted":false"#), "{}", host.out_text());
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert!(host.err.is_empty(), "{}", host.err_text());

    // An unreadable registry proves nothing about withdrawal.
    std::fs::write(&f.registry, b"{").unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert!(!host.err_text().contains("no longer listed"), "{}", host.err_text());
    assert!(host.out_text().contains("  demo 0.1.0  [installed, ready]\n"));
}

#[test]
fn list_survives_a_broken_registry_and_manifest() {
    let f = fixture("list-broken");
    std::fs::create_dir_all(f.store.join("demo/source")).unwrap();
    std::fs::write(
        f.store.join("installed.json"),
        br#"{"schema":1,"extensions":[{"name":"demo","version":"1.0.0","source":{"kind":"registry","location":"https://h","revision":"r"},"digest":"d","replace_builtin":true}]}"#,
    )
    .unwrap();
    std::fs::write(&f.registry, b"{").unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert!(host.err_text().starts_with("Warning: JSON parse error: "));
    assert_eq!(host.console[0].0, Stream::Err);
    assert!(
        host.out_text().ends_with("  demo 1.0.0  [installed, needs update; replaces built-in]\n")
    );

    let mut host = self::host();
    std::fs::write(f.store.join("demo/source/extension.json"), b"{}").unwrap();
    host.failures.insert("module_build_id", Error::Stopped);
    assert_eq!(run(&mut host, &["list"]), Err(Error::Stopped));
    assert!(host.out.is_empty() && host.err.is_empty());

    env::set("GUFO_EXTENSION_REGISTRY", Some(Path::new("https://example.invalid/index.json")));
    let mut host = self::host();
    host.bodies.insert(
        b"https://example.invalid/index.json".to_vec(),
        br#"{"schema":1,"extensions":{"x":{"releases":[]}}}"#.to_vec(),
    );
    assert_eq!(run(&mut host, &["list"]), Ok(0));
    assert!(
        host.out_text().contains("  x   [the extension registry has no x release ]\n"),
        "{}",
        host.out_text()
    );
    env::set("GUFO_EXTENSION_REGISTRY", Some(Path::new("/no/such/index.json")));
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list", "--json"]), Ok(0));
    assert!(host.out_text().contains(
        r#""registry":"/no/such/index.json","registryError":"cannot fetch the extension registry /no/such/index.json""#
    ));
}

#[test]
fn store_and_sdk_errors_name_their_paths() {
    let f = fixture("errors");
    std::fs::create_dir_all(&f.store).unwrap();
    std::fs::write(f.store.join("installed.json"), br#"{"schema":2}"#).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["list"]), Ok(1));
    assert_eq!(
        host.err_text(),
        format!("Error: {}: unsupported schema\n", f.store.join("installed.json").display())
    );
    std::fs::remove_file(f.store.join("installed.json")).unwrap();

    let source = source(&f.root, "demo", "0.1.0");
    std::fs::write(f.sdk.join("sdk.json"), br#"{"build_id":"other"}"#).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert_eq!(
        host.err_text(),
        format!("Error: the SDK in {} belongs to another gufo build\n", f.sdk.display())
    );
    std::fs::remove_file(f.sdk.join("sdk.json")).unwrap();
    let mut host = self::host();
    assert_eq!(run(&mut host, &["install", source.to_str().unwrap(), "--yes"]), Ok(1));
    assert_eq!(
        host.err_text(),
        "Error: this gufo has no extension SDK: install it with gufo (lib/gufo/sdk) or set GUFO_SDK_DIR\n"
    );

    env::set("GUFO_EXTENSIONS_DIR", None);
    let mut host = self::host();
    assert_eq!(run(&mut host, &["remove", "x"]), Ok(1));
    assert_eq!(
        host.err_text(),
        "Error: cannot determine the user data directory; set GUFO_EXTENSIONS_DIR\n"
    );
    let mut with_data = config();
    with_data.user_data_directory = Some(f.root.join("data"));
    let mut host = self::host();
    assert_eq!(super::run(&mut host, &with_data, &[b"list"]), Ok(0));
    assert!(host.out_text().starts_with(&format!(
        "Extensions (installed in {}):\n",
        f.root.join("data").join("gufo").join("extensions").display()
    )));
}
