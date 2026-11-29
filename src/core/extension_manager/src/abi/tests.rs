//! The exports through a C host table: null handling, panics, statuses and
//! early stops. tests/cli/extension_manager_test.cpp drives them from C++.

use super::types::*;
use super::*;
use crate::host::env;
use std::ffi::{c_int, c_void};
use std::ptr;

/// A listing's name, release version and reason.
type Listed = (Vec<u8>, Option<Vec<u8>>, Vec<u8>);

/// What the test callbacks see and answer.
#[derive(Default)]
struct State {
    out: Vec<u8>,
    err: Vec<u8>,
    /// `write` answers this.
    write_status: c_int,
    /// `http_get` fails with this message when set.
    http_error: Option<Vec<u8>>,
    body: Vec<u8>,
    message: Vec<u8>,
    directories: Vec<Vec<u8>>,
    entries: Vec<Vec<u8>>,
    /// The `replace` calls of `gufo_model_resolve_arguments`.
    replaced: Vec<(usize, Vec<u8>)>,
    listings: Vec<Listed>,
    /// `entry` and `replace` answer this.
    stop: c_int,
}

fn state(context: *mut c_void) -> &'static mut State {
    // SAFETY: every test passes a live `State` as the context.
    unsafe { &mut *context.cast::<State>() }
}

fn view(bytes: GufoExtensionBytes) -> Vec<u8> {
    // SAFETY: the crate passes readable ranges for the call.
    unsafe { gufo_ffi::input(bytes.data, bytes.len) }
        .unwrap()
        .to_vec()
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
    let out = if stream == 1 {
        &mut state.out
    } else {
        &mut state.err
    };
    out.extend(view(text));
    state.write_status
}

unsafe extern "C" fn http_get(
    context: *mut c_void,
    _url: GufoExtensionBytes,
    sink: GufoExtensionSink,
    sink_context: *mut c_void,
) -> c_int {
    let state = state(context);
    if let Some(error) = &state.http_error {
        state.message = error.clone();
        return HOST_FAILED;
    }
    // SAFETY: the crate passes a sink valid for the call.
    unsafe { sink.unwrap()(sink_context, state.body.as_ptr(), state.body.len()) };
    HOST_OK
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
                GufoExtensionBytes::of(name),
                GufoExtensionBytes::of(b"1.0.0"),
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

unsafe extern "C" fn replace(
    context: *mut c_void,
    index: usize,
    value: GufoExtensionBytes,
) -> c_int {
    let state = state(context);
    state.replaced.push((index, view(value)));
    state.stop
}

unsafe extern "C" fn each(context: *mut c_void, listing: *const GufoExtensionListing) -> c_int {
    // SAFETY: the crate passes a valid listing for the call.
    let listing = unsafe { &*listing };
    // SAFETY: a non-null release is valid for the call.
    let release = unsafe { listing.release.as_ref() }.map(|release| view(release.version));
    let state = state(context);
    state
        .listings
        .push((view(listing.name), release, view(listing.reason)));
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
        find_executable: None,
        run: None,
        http_get: Some(http_get),
        sha256_begin: None,
        sha256_update: None,
        sha256_finish: None,
        module_build_id: None,
        builtin_extensions: Some(builtins),
        check_conflicts_builtin: None,
        check_conflicts_installed: None,
        check_dependencies: None,
        verify_module: None,
        hub_api: None,
        hub_file: None,
        fetch_models: None,
        clone_file: None,
        model_sources: None,
        resolve_model_source: None,
        registry_metadata: None,
    }
}

fn config(suffix: &'static [u8]) -> GufoExtensionConfig {
    let empty = GufoExtensionBytes::of(b"");
    GufoExtensionConfig {
        build_id: GufoExtensionBytes::of(b"bid"),
        api_version: GufoExtensionBytes::of(b"0.3.2"),
        os_name: GufoExtensionBytes::of(b"Linux"),
        module_suffix: GufoExtensionBytes::of(suffix),
        user_data_directory: empty,
        builtin_models: GufoExtensionBytes::of(b"[]"),
    }
}

fn run(args: &[&[u8]], host: &GufoExtensionHost) -> (GufoExtensionStatus, i32) {
    let views: Vec<GufoExtensionBytes> =
        args.iter().map(|arg| GufoExtensionBytes::of(arg)).collect();
    let config = config(b".so");
    let mut code = -1;
    // SAFETY: every pointer is valid for the call.
    let status =
        unsafe { gufo_extension_run(views.as_ptr(), views.len(), &config, host, &mut code) };
    (status, code)
}

#[test]
fn run_accepts_null_only_when_empty() {
    let mut state = State::default();
    let host = table(&mut state);
    let config = config(b".so");
    let mut code = -1;
    // SAFETY: null with a zero count, and valid other pointers.
    let status = unsafe { gufo_extension_run(ptr::null(), 0, &config, &host, &mut code) };
    assert_eq!((status, code), (GufoExtensionStatus::Ok, 2));
    assert!(state.out.starts_with(b"Usage: gufo extension <COMMAND>"));
    // SAFETY: as above; the crate must refuse the nonzero count.
    let status = unsafe { gufo_extension_run(ptr::null(), 1, &config, &host, &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    let null_argument = [GufoExtensionBytes {
        data: ptr::null(),
        len: 3,
    }];
    // SAFETY: as above.
    let status =
        unsafe { gufo_extension_run(null_argument.as_ptr(), 1, &config, &host, &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    // SAFETY: as above.
    let status = unsafe { gufo_extension_run(ptr::null(), 0, ptr::null(), &host, &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    // SAFETY: as above.
    let status = unsafe { gufo_extension_run(ptr::null(), 0, &config, ptr::null(), &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    // SAFETY: as above.
    let status = unsafe { gufo_extension_run(ptr::null(), 0, &config, &host, ptr::null_mut()) };
    assert_eq!(status, GufoExtensionStatus::Internal);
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
    let mut state = State {
        write_status: HOST_STOPPED,
        ..State::default()
    };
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
    assert_eq!(
        run(&[b"remove", b"x"], &host).0,
        GufoExtensionStatus::Internal
    );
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
    let mut state = State {
        stop: 1,
        ..State::default()
    };
    assert_eq!(call(&mut state), GufoExtensionStatus::Stopped);
    assert_eq!(state.entries, [b"a".to_vec()]);
    std::fs::write(root.join("installed.json"), br#"{"schema":2}"#).unwrap();
    let mut state = State::default();
    assert_eq!(call(&mut state), GufoExtensionStatus::Rejected);
    assert_eq!(
        state.directories.len(),
        1,
        "the directory survives a failed read"
    );
    assert!(
        state
            .message
            .ends_with(b"installed.json: unsupported schema")
    );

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
    let mut code = -1;
    // SAFETY: null with a zero count, and valid other pointers.
    let status = unsafe { gufo_model_run(ptr::null(), 0, &config, &host, &mut code) };
    assert_eq!((status, code), (GufoExtensionStatus::Ok, 2));
    assert!(state.out.starts_with(b"Usage: gufo model <COMMAND>"));
    // SAFETY: as above; the crate must refuse the nonzero count.
    let status = unsafe { gufo_model_run(ptr::null(), 1, &config, &host, &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    // SAFETY: as above.
    let status = unsafe { gufo_model_run(ptr::null(), 0, &config, &host, ptr::null_mut()) };
    assert_eq!(status, GufoExtensionStatus::Internal);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panic = [GufoExtensionBytes::of(b"--test-panic")];
    // SAFETY: as above.
    let status = unsafe { gufo_model_run(panic.as_ptr(), 1, &config, &host, &mut code) };
    std::panic::set_hook(hook);
    assert_eq!(status, GufoExtensionStatus::Internal);

    // `list` needs the model sources, which this table leaves out.
    let _env = env::lock();
    let root = crate::fs::scratch("abi-model");
    env::set("GUFO_MODELS_DIR", Some(&root));
    env::set("GUFO_EXTENSIONS_DIR", Some(&root.join("extensions")));
    let list = [GufoExtensionBytes::of(b"list")];
    // SAFETY: as above.
    let status = unsafe { gufo_model_run(list.as_ptr(), 1, &config, &host, &mut code) };
    assert_eq!(status, GufoExtensionStatus::Internal);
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
        br#"{"schema":1,"models":[{"id":"m","components":[{"option":"--model","entry":"a/b"}]}]}"#,
    )
    .unwrap();
    let call = |state: &mut State, args: &[&[u8]]| {
        let views: Vec<GufoExtensionBytes> =
            args.iter().map(|arg| GufoExtensionBytes::of(arg)).collect();
        let (config, host) = (config(b".so"), table(state));
        let context = host.context;
        // SAFETY: every pointer is valid for the call.
        unsafe {
            let (args, count) = (views.as_ptr(), views.len());
            let sink = Some(sink as unsafe extern "C" fn(*mut c_void, *const u8, usize));
            gufo_model_resolve_arguments(args, count, &config, &host, Some(replace), sink, context)
        }
    };
    let args: [&[u8]; 8] = [
        b"gufo",
        b"serve",
        b"--model",
        b"m",
        b"-m",
        b"x",
        b"--model=m",
        b"-m",
    ];
    let mut state = State::default();
    assert_eq!(call(&mut state, &args), GufoExtensionStatus::Ok);
    let path = crate::fs::bytes(&root.join("m").join("a").join("b")).to_vec();
    let prefixed = [&b"--model="[..], &path].concat();
    assert_eq!(state.replaced, [(3, path.clone()), (6, prefixed)]);
    let mut state = State {
        stop: 1,
        ..State::default()
    };
    assert_eq!(call(&mut state, &args), GufoExtensionStatus::Stopped);
    assert_eq!(state.replaced.len(), 1);
    // A reference asks for the model sources, which this table leaves out.
    let mut state = State::default();
    let reference: [&[u8]; 4] = [b"gufo", b"serve", b"-m", b"a/b"];
    assert_eq!(call(&mut state, &reference), GufoExtensionStatus::Internal);
    for skipped in [&b"model"[..], b"extension", b"help"] {
        let mut state = State::default();
        let args: [&[u8]; 4] = [b"gufo", skipped, b"--model", b"m"];
        assert_eq!(call(&mut state, &args), GufoExtensionStatus::Ok);
        assert!(state.replaced.is_empty());
    }
    let config = config(b".so");
    // SAFETY: a null `replace` is refused before any call.
    let status = unsafe {
        let host = table(&mut state);
        gufo_model_resolve_arguments(
            ptr::null(),
            0,
            &config,
            &host,
            None,
            Some(sink),
            ptr::null_mut(),
        )
    };
    assert_eq!(status, GufoExtensionStatus::Internal);
    env::set("GUFO_MODELS_DIR", None);
    env::set("GUFO_EXTENSIONS_DIR", None);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn registry_list_stops_when_asked() {
    let _env = env::lock();
    env::set(
        "GUFO_EXTENSION_REGISTRY",
        Some(std::path::Path::new("https://example.invalid/index.json")),
    );
    let call = |state: &mut State| {
        let config = config(b".so");
        let host = table(state);
        // SAFETY: every pointer is valid for the call.
        unsafe {
            gufo_extension_registry_list(&config, &host, Some(each), Some(sink), host.context)
        }
    };
    let mut state = State {
        body: br#"{"schema":1,"extensions":{"a":{"releases":[{"version":"1.0.0","api_version":">= 0.3.0","platforms":["linux"]}]},"b":{}}}"#.to_vec(),
        ..State::default()
    };
    assert_eq!(call(&mut state), GufoExtensionStatus::Ok);
    assert_eq!(
        state.listings,
        [
            (b"a".to_vec(), Some(b"1.0.0".to_vec()), Vec::new()),
            (
                b"b".to_vec(),
                None,
                b"the extension registry has no b release ".to_vec()
            ),
        ]
    );
    state.listings.clear();
    state.stop = 1;
    assert_eq!(call(&mut state), GufoExtensionStatus::Stopped);
    assert_eq!(state.listings.len(), 1);
    let mut state = State {
        http_error: Some(b"cannot fetch the extension registry".to_vec()),
        ..State::default()
    };
    assert_eq!(call(&mut state), GufoExtensionStatus::Rejected);
    assert_eq!(state.message, b"cannot fetch the extension registry");
    env::set("GUFO_EXTENSION_REGISTRY", None);
}
