//! GF0005: the release-to-manifest identity decision of `FetchMetadata`
//! must not depend on cache state.
//!
//! The tests drive the real production entry point `model_run`
//! (`gufo model list --registry --json`) over the C host table, so the
//! registry index (`$GUFO_EXTENSION_REGISTRY`, a documented local-file
//! override), `model::registry::add`, `abi::host::Callbacks::registry_metadata`
//! and `transfer::metadata::fetch_all`/`fetch` all run unchanged. Pure CPU:
//! one local Git fixture repository, no network, no target hardware.
//!
//! The oracle, derived independently from `transfer/metadata.rs`: its
//! non-cached guard turns any manifest whose `name` differs from
//! `release.name` into `Ok(Err("<source>@<revision> is not extension
//! <name>"))` and returns before the cache write, so the cold run against
//! a commit declaring another extension's name must record exactly that
//! problem and no models. The same release against a warm, revision-keyed
//! cache must reach the same verdict: the identity of a release and its
//! manifest is one decision, not two depending on whether
//! `<store>/.registry-metadata/<revision>.json` exists.
//!
//! `warm_cache_hit_applies_the_release_name_guard` emits exactly one
//! `GUFO_CHECK` record for this fixed contract after checking the warm
//! verdict; `matching_release_and_revision_boundaries_hold_across_cache_states`
//! is the nearby passing control over the same entry point (matching-name
//! cold-vs-warm identity, the revision guard ahead of a poisoned cache
//! entry, and no cache write for a mismatched cold fetch).

use gufo_extension_manager::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionStatus, model_run,
};
use gufo_json::{Limits, Value, parse_value};
use std::ffi::{c_int, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The fixed oracle contract; `CONTRACT_SHA256` is the SHA-256 of exactly
/// these bytes, printed unchanged in every GUFO_CHECK record.
const CONTRACT_SHA256: &str = "66c141f8c029fb8a76439b3e14f0201698db826c44f2dc61c31a2ec73fbada77";
#[allow(dead_code)]
const CONTRACT: &str = r#"{"case":"GF0005","oracle":"gufo model list --registry --json through the public model_run entry with $GUFO_EXTENSION_REGISTRY and $GUFO_MODELS_DIR pointed at a scratch fixture","contract":"a release whose commit manifest declares a different extension name must yield the problem '<source>@<revision> is not extension <name>' with no catalog models, identically for a cold and a warm revision-keyed metadata cache; a matching release returns its manifest with its models","invariants":["the revision check precedes the cache lookup","a mismatched cold fetch writes no cache entry","a matching fetch warms <store>/.registry-metadata/<revision>.json"],"scope":"cpu"}"#;

/// The command mutates the process-global store and index environment;
/// both tests serialize on this lock and never touch the environment while
/// another thread runs.
fn exclusive() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Capture {
    out: Vec<u8>,
    err: Vec<u8>,
    message: Vec<u8>,
}

// SAFETY: `model_run` calls its callbacks with the host context while it
// runs and not after; the Capture behind this context is alive for the
// call and not borrowed by Rust meanwhile.
unsafe extern "C" fn write_cb(
    context: *mut c_void,
    stream: c_int,
    text: GufoExtensionBytes,
) -> c_int {
    let capture = unsafe { &mut *context.cast::<Capture>() };
    // SAFETY: the callee passes readable bytes for the call.
    let bytes = unsafe { std::slice::from_raw_parts(text.data, text.len) };
    match stream {
        1 => capture.out.extend_from_slice(bytes),
        2 => capture.err.extend_from_slice(bytes),
        _ => {}
    }
    0 // GUFO_EXTENSION_HOST_OK
}

// SAFETY: as in `write_cb`; the sink may be called with its own context
// for the call.
unsafe extern "C" fn message_cb(
    context: *mut c_void,
    sink: Option<unsafe extern "C" fn(*mut c_void, *const u8, usize)>,
    sink_context: *mut c_void,
) {
    let capture = unsafe { &mut *context.cast::<Capture>() };
    if let Some(sink) = sink {
        unsafe { sink(sink_context, capture.message.as_ptr(), capture.message.len()) };
    }
}

/// No model sources are registered.
unsafe extern "C" fn model_sources_cb(
    _context: *mut c_void,
    _each: Option<
        unsafe extern "C" fn(*mut c_void, GufoExtensionBytes, GufoExtensionBytes) -> c_int,
    >,
    _sink: *mut c_void,
) -> c_int {
    0 // GUFO_EXTENSION_HOST_OK
}

fn host(capture: &mut Capture) -> GufoExtensionHost {
    GufoExtensionHost {
        context: capture as *mut Capture as *mut c_void,
        message: Some(message_cb),
        write: Some(write_cb),
        ask: None,
        set_env: None,
        canonical: None,
        copy_source: None,
        lock_store: None,
        find_executable: None,
        run: None,
        module_build_id: None,
        builtin_extensions: None,
        check_conflicts_builtin: None,
        check_conflicts_installed: None,
        check_dependencies: None,
        verify_module: None,
        clone_file: None,
        model_sources: Some(model_sources_cb),
        resolve_model_source: None,
        available_space: None,
    }
}

/// One production command run: its status, exit code and console text.
struct Run {
    status: GufoExtensionStatus,
    code: i32,
    out: String,
    err: String,
}

/// `gufo model list --registry --json` over the scratch stores and index.
/// The extension store (`$GUFO_EXTENSIONS_DIR`, as `catalog::load` reads)
/// holds the revision-keyed metadata cache; the model store is separate.
fn run_model(extensions: &Path, models: &Path, index: &Path, index_body: &str) -> Run {
    std::fs::write(index, index_body).expect("write the scratch index");
    // SAFETY: the caller holds `exclusive()`; no other thread reads the
    // environment while these run.
    unsafe {
        std::env::set_var("GUFO_EXTENSIONS_DIR", extensions);
        std::env::set_var("GUFO_MODELS_DIR", models);
        std::env::set_var("GUFO_EXTENSION_REGISTRY", index);
    }
    let mut capture = Capture { out: Vec::new(), err: Vec::new(), message: Vec::new() };
    let host = host(&mut capture);
    let config = GufoExtensionConfig {
        build_id: GufoExtensionBytes::new(b"gf0005-validate"),
        api_version: GufoExtensionBytes::new(b"0.3.2"),
        os_name: GufoExtensionBytes::new(b"Linux"),
        module_suffix: GufoExtensionBytes::new(b".so"),
        user_data_directory: GufoExtensionBytes::EMPTY,
        builtin_models: GufoExtensionBytes::new(b"[]"),
        user_cache_directory: GufoExtensionBytes::EMPTY,
    };
    // SAFETY: `config` and `host` are valid values alive for the call, and
    // the callbacks honour their C contract above.
    let (status, code) = unsafe { model_run(&[b"list", b"--registry", b"--json"], &config, &host) };
    Run {
        status,
        code,
        out: String::from_utf8_lossy(&capture.out).into_owned(),
        err: String::from_utf8_lossy(&capture.err).into_owned(),
    }
}

impl Run {
    /// Asserts the command itself completed, then parses its JSON report.
    fn report(&self, step: &str) -> Value {
        assert_eq!(
            (self.status as i32, self.code),
            (GufoExtensionStatus::Ok as i32, 0),
            "{step}: command did not complete: status={:?} code={} err={} out={}",
            self.status,
            self.code,
            self.err,
            self.out
        );
        parse_value(self.out.as_bytes(), Limits::NONE)
            .unwrap_or_else(|failure| panic!("{step}: no JSON report ({failure:?}): {}", self.out))
    }
}

fn problems(report: &Value) -> Vec<String> {
    report
        .get("problems")
        .and_then(Value::as_array)
        .expect("problems array")
        .iter()
        .map(|problem| problem.as_str().expect("string problem").to_owned())
        .collect()
}

/// (id, extension) of each catalog row.
fn models(report: &Value) -> Vec<(String, String)> {
    report
        .get("models")
        .and_then(Value::as_array)
        .expect("models array")
        .iter()
        .map(|model| {
            (
                model.get("id").and_then(Value::as_str).unwrap_or("").to_owned(),
                model.get("extension").and_then(Value::as_str).unwrap_or("").to_owned(),
            )
        })
        .collect()
}

fn scratch(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let directory =
        std::env::temp_dir().join(format!("gufo-gf0005-{tag}-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create the scratch directory");
    directory
}

/// One hermetic `git` call; its trimmed standard output.
fn git(directory: &Path, arguments: &[&str]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(directory)
        .args(arguments)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_SYSTEM", "/dev/null")
        .output()
        .expect("run git");
    assert!(
        output.status.success(),
        "git {arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("UTF-8 git output").trim().to_owned()
}

/// A committed extension tree whose manifest declares `alpha`; its HEAD.
fn fixture_repository(directory: &Path) -> String {
    std::fs::create_dir_all(directory).expect("create the fixture directory");
    std::fs::write(
        directory.join("extension.json"),
        br#"{"name":"alpha","version":"0.1.0","providers":[{"id":"alpha-provider","model_ids":["alpha-model"]}]}"#,
    )
    .expect("write extension.json");
    git(directory, &["init", "--quiet"]);
    git(directory, &["add", "--", "extension.json"]);
    git(
        directory,
        &[
            "-c",
            "user.name=gufo-fixture",
            "-c",
            "user.email=fixture@gufo.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
    );
    let revision = git(directory, &["rev-parse", "HEAD"]);
    assert!(
        revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "HEAD {revision} is not a commit"
    );
    revision
}

/// An index listing only `name` at `revision` of `source`.
fn index_entry(name: &str, source: &str, revision: &str) -> String {
    format!(
        r#"{{"schema":1,"extensions":{{"{name}":{{"source":"{source}","description":"{name} entry","releases":[{{"version":"0.1.0","revision":"{revision}","digest":"sha256:0000000000000000000000000000000000000000000000000000000000000000","api_version":">= 0.3.0","platforms":["linux"]}}]}}}}}}"#
    )
}

fn emit(pass: bool) {
    let status = if pass { "pass" } else { "fail" };
    println!(
        "GUFO_CHECK {{\"case_id\":\"GF0005\",\"status\":\"{status}\",\"contract_sha256\":\"{CONTRACT_SHA256}\",\"executed\":true}}"
    );
    std::io::stdout().flush().expect("flush the check record");
}

/// The contract: a release at an already-cached revision must not adopt
/// another extension's manifest. Cold, the guard records the problem;
/// warm, the same input must record the same problem and no models.
#[test]
fn warm_cache_hit_applies_the_release_name_guard() {
    let _guard = exclusive();
    let directory = scratch("warm-guard");
    let repository = directory.join("alpha-source");
    let repository_text = repository.to_str().expect("UTF-8 fixture path").to_owned();
    let revision = fixture_repository(&repository);
    let extensions = directory.join("extensions");
    let models_directory = directory.join("models");
    let index = directory.join("index.json");
    let cache = extensions.join(".registry-metadata").join(format!("{revision}.json"));
    let expected = format!("beta: {repository_text}@{revision} is not extension beta");

    // Cold cache: beta is reviewed at a commit whose manifest says alpha.
    let cold = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("beta", &repository_text, &revision),
    );
    let cold = cold.report("cold mismatch");
    assert_eq!(problems(&cold), vec![expected.clone()], "the cold guard text");
    assert!(models(&cold).is_empty(), "a mismatched release adds no models: {:?}", models(&cold));
    assert!(!cache.exists(), "a mismatched cold fetch must not write the cache");

    // Control premise: alpha at the same commit passes the guard, lists its
    // model and warms the revision-keyed cache.
    let alpha = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("alpha", &repository_text, &revision),
    );
    let alpha = alpha.report("matching warm-up");
    assert!(
        problems(&alpha).is_empty(),
        "the matching release has no problem: {:?}",
        problems(&alpha)
    );
    assert_eq!(models(&alpha), vec![("alpha-model".to_owned(), "alpha".to_owned())]);
    assert!(cache.exists(), "the matching fetch warms the revision-keyed cache");

    // The contract: beta against the now-warm cache reaches the same
    // verdict as cold; the decision may not depend on cache state.
    let warm = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("beta", &repository_text, &revision),
    );
    let warm = warm.report("warm mismatch");
    let matched = problems(&warm) == vec![expected.clone()] && models(&warm).is_empty();
    println!(
        "diagnostic warm verdict: problems={:?} models={:?} (cold verdict: problems=[{:?}] models=[])",
        problems(&warm),
        models(&warm),
        expected
    );
    emit(matched);
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        matched,
        "the warm cache returned a different identity verdict than the cold run: problems={:?} models={:?}, expected problems=[{:?}] with no models",
        problems(&warm),
        models(&warm),
        expected
    );
}

/// The nearby passing control on the same entry point: a matching release
/// keeps one verdict across cache states, the revision check precedes the
/// cache, and a mismatched cold fetch writes no cache entry.
#[test]
fn matching_release_and_revision_boundaries_hold_across_cache_states() {
    let _guard = exclusive();
    let directory = scratch("boundaries");
    let repository = directory.join("alpha-source");
    let repository_text = repository.to_str().expect("UTF-8 fixture path").to_owned();
    let revision = fixture_repository(&repository);
    let extensions = directory.join("extensions");
    let models_directory = directory.join("models");
    let index = directory.join("index.json");
    let cache = extensions.join(".registry-metadata");

    // A matching release: cold, then warm, one verdict (Ok with its model).
    let cold = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("alpha", &repository_text, &revision),
    );
    let cold = cold.report("matching cold");
    let warm = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("alpha", &repository_text, &revision),
    );
    let warm = warm.report("matching warm");
    assert!(problems(&cold).is_empty() && problems(&warm).is_empty());
    assert_eq!(models(&cold), vec![("alpha-model".to_owned(), "alpha".to_owned())]);
    assert_eq!(models(&warm), models(&cold), "a warm hit changed a matching release");
    assert!(cache.join(format!("{revision}.json")).exists());

    // The revision check precedes the cache: a poisoned entry at a
    // non-commit name is never applied.
    std::fs::create_dir_all(&cache).expect("create the cache directory");
    std::fs::write(cache.join("xyz.json"), br#"{"manifest":{"name":"alpha"},"lock":{}}"#)
        .expect("poison the cache");
    let bad = run_model(
        &extensions,
        &models_directory,
        &index,
        &index_entry("beta", &repository_text, "xyz"),
    );
    let bad = bad.report("non-commit revision");
    assert_eq!(problems(&bad), vec!["beta: reviewed revision is not a commit: xyz".to_owned()]);
    assert!(models(&bad).is_empty(), "a non-commit revision adds no models: {:?}", models(&bad));

    // A mismatched cold fetch writes no cache entry: a fresh extension
    // store stays without a cache file for the revision.
    let other = directory.join("other-extensions");
    let clean = run_model(
        &other,
        &models_directory,
        &index,
        &index_entry("beta", &repository_text, &revision),
    );
    let clean = clean.report("cold mismatch, fresh store");
    assert_eq!(
        problems(&clean),
        vec![format!("beta: {repository_text}@{revision} is not extension beta")]
    );
    assert!(models(&clean).is_empty());
    assert!(
        !other.join(".registry-metadata").join(format!("{revision}.json")).exists(),
        "a mismatched cold fetch wrote the cache"
    );

    emit(true);
    let _ = std::fs::remove_dir_all(&directory);
}
