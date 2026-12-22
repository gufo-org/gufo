//! The entry points through a C host table: null handling, panics, statuses
//! and early stops. tests/ext/extension_manager/http_client_golden.py drives
//! the Hugging Face exports from C++.

use super::types::*;
use super::*;
use crate::host::env;
use crate::model::Found;
use std::ffi::{c_int, c_void};
use std::ptr;

/// What the test callbacks see and answer.
#[derive(Default)]
struct State {
    out: Vec<u8>,
    err: Vec<u8>,
    /// `write` answers this.
    write_status: c_int,
    message: Vec<u8>,
    directories: Vec<Vec<u8>>,
    entries: Vec<Vec<u8>>,
    /// The `replace` calls of `model_resolve_arguments`.
    replaced: Vec<(usize, Vec<u8>)>,
    /// Its `component` calls: option, path and whether the file exists.
    components: Vec<(Vec<u8>, Vec<u8>, bool)>,
    /// `entry` answers this.
    stop: c_int,
}

fn state(context: *mut c_void) -> &'static mut State {
    // SAFETY: every test passes a live `State` as the context.
    unsafe { &mut *context.cast::<State>() }
}

fn view(bytes: GufoExtensionBytes) -> Vec<u8> {
    // SAFETY: the crate passes readable ranges for the call.
    unsafe { gufo_ffi::input(bytes.data, bytes.len) }.unwrap().to_vec()
}

unsafe extern "C" fn message(
    context: *mut c_void,
    sink: GufoExtensionSink,
    sink_context: *mut c_void,
) {
    let text = state(context).message.clone();
    // SAFETY: the crate passes a sink valid for the call.
    unsafe { sink.unwrap()(sink_context, text.as_ptr(), text.len()) };
}

unsafe extern "C" fn write(context: *mut c_void, stream: c_int, text: GufoExtensionBytes) -> c_int {
    let state = state(context);
    let out = if stream == 1 { &mut state.out } else { &mut state.err };
    out.extend(view(text));
    state.write_status
}

unsafe extern "C" fn builtins(
    _context: *mut c_void,
    each: Option<Each>,
    each_context: *mut c_void,
) -> c_int {
    for name in [&b"zeta"[..], b"alpha"] {
        // SAFETY: the crate passes a callback valid for the call.
        if unsafe {
            each.unwrap()(
                each_context,
                GufoExtensionBytes::new(name),
                GufoExtensionBytes::new(b"1.0.0"),
            )
        } != 0
        {
            break;
        }
    }
    HOST_OK
}

unsafe extern "C" fn directory(context: *mut c_void, path: GufoExtensionBytes) -> c_int {
    state(context).directories.push(view(path));
    0
}

unsafe extern "C" fn entry(
    context: *mut c_void,
    installed: *const GufoExtensionInstalled,
) -> c_int {
    // SAFETY: the crate passes a valid entry for the call.
    let installed = unsafe { &*installed };
    let state = state(context);
    state.entries.push(view(installed.name));
    state.stop
}

unsafe extern "C" fn sink(context: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: the crate passes `len` readable bytes.
    let bytes = unsafe { gufo_ffi::input(data, len) }.unwrap();
    state(context).message = bytes.to_vec();
}

fn table(state: &mut State) -> GufoExtensionHost {
    GufoExtensionHost {
        context: (state as *mut State).cast(),
        message: Some(message),
        write: Some(write),
        ask: None,
        set_env: None,
        canonical: None,
        copy_source: None,
        lock_store: None,
        unlock_stores: None,
        find_executable: None,
        run: None,
        module_build_id: None,
        builtin_extensions: Some(builtins),
        check_conflicts_builtin: None,
        check_conflicts_installed: None,
        check_dependencies: None,
        verify_module: None,
        clone_file: None,
        model_sources: None,
        resolve_model_source: None,
        available_space: None,
    }
}

fn config(suffix: &'static [u8]) -> GufoExtensionConfig {
    let empty = GufoExtensionBytes::new(b"");
    GufoExtensionConfig {
        build_id: GufoExtensionBytes::new(b"bid"),
        api_version: GufoExtensionBytes::new(b"0.3.2"),
        os_name: GufoExtensionBytes::new(b"Linux"),
        module_suffix: GufoExtensionBytes::new(suffix),
        user_data_directory: empty,
        builtin_models: GufoExtensionBytes::new(b"[]"),
        user_cache_directory: empty,
    }
}

fn run(args: &[&[u8]], host: &GufoExtensionHost) -> (GufoExtensionStatus, i32) {
    let config = config(b".so");
    // SAFETY: every pointer is valid for the call.
    unsafe { extension_run(args, &config, host) }
}

#[test]
fn run_refuses_null_hosts() {
    let mut state = State::default();
    let host = table(&mut state);
    let config = config(b".so");
    // SAFETY: valid pointers.
    let result = unsafe { extension_run(&[], &config, &host) };
    assert_eq!(result, (GufoExtensionStatus::Ok, 2));
    assert!(state.err.starts_with(b"error: 'gufo extension' requires a subcommand"));
    // SAFETY: null pointers are refused before any use.
    let result = unsafe { extension_run(&[], ptr::null(), &host) };
    assert_eq!(result.0, GufoExtensionStatus::Internal);
    // SAFETY: as above.
    let result = unsafe { extension_run(&[], &config, ptr::null()) };
    assert_eq!(result.0, GufoExtensionStatus::Internal);
}

#[test]
fn a_panic_is_internal() {
    let mut state = State::default();
    let host = table(&mut state);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = run(&[b"--test-panic"], &host);
    std::panic::set_hook(hook);
    assert_eq!(result.0, GufoExtensionStatus::Internal);
}

#[test]
fn host_statuses_reach_the_caller() {
    let mut state = State { write_status: HOST_STOPPED, ..State::default() };
    let host = table(&mut state);
    assert_eq!(run(&[b"--help"], &host).0, GufoExtensionStatus::Stopped);
    let mut state = State::default();
    let mut host = table(&mut state);
    host.write = None;
    assert_eq!(run(&[b"--help"], &host).0, GufoExtensionStatus::Internal);

    // A missing callback the command needs is a caller bug.
    let _env = env::lock();
    let root = crate::fs::scratch("abi-missing");
    env::set("GUFO_EXTENSIONS_DIR", Some(&root));
    let mut state = State::default();
    let host = table(&mut state);
    assert_eq!(run(&[b"remove", b"x"], &host).0, GufoExtensionStatus::Internal);
    env::set("GUFO_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn store_read_reports_the_directory_then_entries() {
    let _env = env::lock();
    let root = crate::fs::scratch("abi-store");
    env::set("GUFO_EXTENSIONS_DIR", Some(&root));
    let call = |state: &mut State| {
        let config = config(b".so");
        // SAFETY: every pointer is valid for the call.
        unsafe {
            gufo_extension_store_read(
                &config,
                Some(directory),
                Some(entry),
                Some(sink),
                (state as *mut State).cast(),
            )
        }
    };
    let mut state = State::default();
    assert_eq!(call(&mut state), GufoExtensionStatus::Ok);
    assert_eq!(state.directories, [crate::fs::bytes(&root)]);
    assert!(state.entries.is_empty());
    std::fs::write(
        root.join("installed.json"),
        br#"{"schema":1,"extensions":[{"name":"a"},{"name":"b"}]}"#,
    )
    .unwrap();
    let mut state = State::default();
    assert_eq!(call(&mut state), GufoExtensionStatus::Ok);
    assert_eq!(state.entries, [b"a".to_vec(), b"b".to_vec()]);
    let mut state = State { stop: 1, ..State::default() };
    assert_eq!(call(&mut state), GufoExtensionStatus::Stopped);
    assert_eq!(state.entries, [b"a".to_vec()]);
    std::fs::write(root.join("installed.json"), br#"{"schema":2}"#).unwrap();
    let mut state = State::default();
    assert_eq!(call(&mut state), GufoExtensionStatus::Rejected);
    assert_eq!(state.directories.len(), 1, "the directory survives a failed read");
    assert!(state.message.ends_with(b"installed.json: unsupported schema"));

    let config = config(b".so");
    // SAFETY: null callbacks are refused before any call.
    let status = unsafe {
        gufo_extension_store_read(&config, None, Some(entry), Some(sink), ptr::null_mut())
    };
    assert_eq!(status, GufoExtensionStatus::Internal);
    env::set("GUFO_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn model_run_checks_like_extension_run() {
    let mut state = State::default();
    let host = table(&mut state);
    let config = config(b".so");
    // SAFETY: valid pointers.
    let result = unsafe { model_run(&[], &config, &host) };
    assert_eq!(result, (GufoExtensionStatus::Ok, 2));
    assert!(state.err.starts_with(b"error: 'gufo model' requires a subcommand"));
    // SAFETY: a null host is refused before any use.
    let result = unsafe { model_run(&[], &config, ptr::null()) };
    assert_eq!(result.0, GufoExtensionStatus::Internal);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // SAFETY: as above.
    let result = unsafe { model_run(&[b"--test-panic"], &config, &host) };
    std::panic::set_hook(hook);
    assert_eq!(result.0, GufoExtensionStatus::Internal);

    // `list` needs the model sources, which this table leaves out.
    let _env = env::lock();
    let root = crate::fs::scratch("abi-model");
    env::set("GUFO_MODELS_DIR", Some(&root));
    env::set("GUFO_EXTENSIONS_DIR", Some(&root.join("extensions")));
    // SAFETY: as above.
    let result = unsafe { model_run(&[b"list"], &config, &host) };
    assert_eq!(result.0, GufoExtensionStatus::Internal);
    env::set("GUFO_MODELS_DIR", None);
    env::set("GUFO_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn resolve_arguments_reports_each_replacement() {
    let _env = env::lock();
    let root = crate::fs::scratch("abi-arguments");
    env::set("GUFO_MODELS_DIR", Some(&root));
    env::set("GUFO_EXTENSIONS_DIR", Some(&root.join("extensions")));
    std::fs::write(
        root.join("installed.json"),
        br#"{"schema":1,"models":[{"id":"m","components":[{"option":"--model","entry":"a/b"},{"option":"--dflash-model","entry":"d.gguf"},{"option":"--mmproj","entry":"p.gguf"}]},{"id":"r","source":"o/r","components":[{"option":"--model","entry":"w.gguf"},{"option":"--mmproj","entry":"p.gguf"}]}]}"#,
    )
    .unwrap();
    std::fs::create_dir_all(root.join("m")).unwrap();
    std::fs::write(root.join("m").join("d.gguf"), b"").unwrap();
    let call = |state: &mut State, args: &[&[u8]]| {
        let (config, host) = (config(b".so"), table(state));
        let (mut replaced, mut components) = (Vec::new(), Vec::new());
        // SAFETY: every pointer is valid for the call.
        let result = unsafe {
            model_resolve_arguments(args, &config, &host, false, &mut |found| match found {
                Found::Replace(index, value) => replaced.push((index, value.to_vec())),
                Found::Component(c) => {
                    components.push((c.option.to_vec(), c.path.to_vec(), c.present))
                }
                Found::Missing(model) => panic!("{model:?}"),
            })
        };
        state.replaced = replaced;
        state.components = components;
        result
    };
    let args: [&[u8]; 8] = [b"gufo", b"serve", b"--model", b"m", b"-m", b"x", b"--model=m", b"-m"];
    let mut state = State::default();
    assert_eq!(call(&mut state, &args).0, GufoExtensionStatus::Ok);
    let path = crate::fs::bytes(&root.join("m").join("a").join("b")).to_vec();
    let prefixed = [&b"--model="[..], &path].concat();
    assert_eq!(state.replaced, [(3, path.clone()), (6, prefixed)]);
    // The last `--model` reports its other components; p.gguf is missing.
    let dflash = (
        b"--dflash-model".to_vec(),
        crate::fs::bytes(&root.join("m").join("d.gguf")).to_vec(),
        true,
    );
    let mmproj =
        (b"--mmproj".to_vec(), crate::fs::bytes(&root.join("m").join("p.gguf")).to_vec(), false);
    assert_eq!(state.components, [dflash, mmproj]);
    // Another model's components never join the one that runs.
    let path = crate::fs::bytes(&root.join("installed.json")).to_vec();
    for last in [&path[..], b"r"] {
        let mut state = State::default();
        let args: [&[u8]; 6] = [b"gufo", b"serve", b"--model", b"m", b"--model", last];
        assert_eq!(call(&mut state, &args).0, GufoExtensionStatus::Ok);
        assert!(
            !state.replaced.is_empty() && state.components.is_empty(),
            "{:?}",
            state.components
        );
    }
    // A resolved model's runner finds its own files.
    let mut state = State::default();
    let resolved: [&[u8]; 4] = [b"gufo", b"serve", b"-m", b"r"];
    assert_eq!(call(&mut state, &resolved).0, GufoExtensionStatus::Ok);
    assert_eq!(state.replaced.len(), 1);
    assert!(state.components.is_empty());
    // A reference asks for the model sources, which this table leaves out.
    let mut state = State::default();
    let reference: [&[u8]; 4] = [b"gufo", b"serve", b"-m", b"a/b"];
    assert_eq!(call(&mut state, &reference).0, GufoExtensionStatus::Internal);
    // A known model that is not installed.
    std::fs::write(root.join("installed.json"), br#"{"schema":1,"models":[]}"#).unwrap();
    let mut state = State::default();
    let missing: [&[u8]; 4] = [b"gufo", b"serve", b"-m", b"Qwen/x"];
    let _ = call(&mut state, &missing);
    for skipped in [&b"model"[..], b"extension", b"help"] {
        let mut state = State::default();
        let args: [&[u8]; 4] = [b"gufo", skipped, b"--model", b"m"];
        assert_eq!(call(&mut state, &args).0, GufoExtensionStatus::Ok);
        assert!(state.replaced.is_empty() && state.components.is_empty());
    }
    env::set("GUFO_MODELS_DIR", None);
    env::set("GUFO_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

unsafe extern "C" fn space(_: *mut c_void, _: GufoExtensionBytes, bytes: *mut u64) -> c_int {
    // SAFETY: the crate passes a writable value.
    unsafe { *bytes = 1 << 40 };
    HOST_OK
}

#[test]
fn hub_exports_answer_through_sinks() {
    let mut state = State::default();
    let context = (&mut state as *mut State).cast();
    let some_sink = Some(sink as unsafe extern "C" fn(*mut c_void, *const u8, usize));
    // SAFETY: valid ranges, and a sink valid for the call.
    let status =
        unsafe { gufo_model_hub_escape(GufoExtensionBytes::new(b"a b/c"), some_sink, context) };
    assert_eq!((status, state.message.as_slice()), (GufoExtensionStatus::Ok, &b"a%20b/c"[..]));
    let _env = env::lock();
    env::set("HF_ENDPOINT", Some(std::path::Path::new("https://hub.test/")));
    // SAFETY: as above.
    let status = unsafe { gufo_model_hub_endpoint(some_sink, context) };
    assert_eq!(
        (status, state.message.as_slice()),
        (GufoExtensionStatus::Ok, &b"https://hub.test"[..])
    );
    env::set("HF_ENDPOINT", None);
    let config = config(b".so");
    // SAFETY: as above; a non-UTF-8 URL fails before any connection.
    let status = unsafe {
        gufo_model_hub_get(
            &config,
            GufoExtensionBytes::new(b"\xff"),
            10,
            some_sink,
            some_sink,
            context,
        )
    };
    assert_eq!(status, GufoExtensionStatus::Rejected);
    assert_eq!(state.message, b"cannot read \xff: invalid_request");
    // SAFETY: a null sink is refused.
    let status = unsafe { gufo_model_hub_endpoint(None, context) };
    assert_eq!(status, GufoExtensionStatus::Internal);

    // A fetch of nothing needs no transfer, and a broken item is refused.
    let root = crate::fs::scratch("abi-fetch");
    let mut host = table(&mut state);
    host.available_space = Some(space);
    let store = GufoExtensionBytes::new(crate::fs::bytes(&root));
    // SAFETY: as above.
    let status = unsafe {
        gufo_model_fetch(ptr::null(), 0, store, 4, 1 << 20, &config, &host, some_sink, context)
    };
    assert_eq!(status, GufoExtensionStatus::Ok);
    assert!(root.join("blobs").is_dir() && root.join("downloads").is_dir());
    let broken = [GufoModelItem {
        repo: GufoExtensionBytes { data: ptr::null(), len: 1 },
        revision: GufoExtensionBytes::new(b""),
        path: GufoExtensionBytes::new(b""),
        sha256: GufoExtensionBytes::new(b""),
        size: 0,
    }];
    // SAFETY: as above; the null range is refused.
    let status = unsafe {
        gufo_model_fetch(broken.as_ptr(), 1, store, 4, 1 << 20, &config, &host, some_sink, context)
    };
    assert_eq!(status, GufoExtensionStatus::Internal);
    let _ = std::fs::remove_dir_all(root);
}
