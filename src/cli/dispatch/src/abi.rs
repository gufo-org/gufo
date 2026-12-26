//! The C ABI: the host table and the run of a command line with it; see
//! include/gufo/cli.h.

use std::ffi::c_void;
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::time::Duration;

use gufo_api::{GufoApiDecisionRunner, GufoServedModel};
use gufo_extension_manager::{
    Found, GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionStatus,
    extension_run, model_ensure, model_resolve_arguments, model_run,
};

use crate::benchmark::{GufoCliAllocationFn, GufoCliBandwidthFn, GufoCliReadMemoryFn};
use crate::dispatch::{Host, Missing, Registry, Resolved, dispatch};
use crate::extensions::GufoCliListExtensionsFn;
use crate::machine::GufoCliMachineFn;
use crate::parser::Implied;
use crate::prompt::TextCommand;
use crate::provider::Declared;
use crate::serve::GufoCliServeRequest;
use crate::text_host::{GufoCliTextHost, HostModel};
use crate::transcribe_host::{GufoCliTranscribeHost, HostEngine};
use crate::video_host::{
    self, Generation, GufoCliVideoDescribeFn, GufoCliVideoGenerateFn, GufoCliVideoPresetFn,
};
use crate::{
    bench, bench_run, benchmark, decide, prompt, serve, speak, text_run, transcribe, transcription,
};
use gufo_diagnostic_artifacts::validator::Validation;
use gufo_serve_host::ServedNames;
use gufo_video_parameters::Parameters;

/// `GufoCliBytes`: a byte range borrowed for the call.
pub use gufo_ffi::Text as GufoCliBytes;

pub type GufoCliStderrIsTerminalFn = Option<unsafe extern "C" fn() -> bool>;
pub type GufoCliPrintFn = Option<unsafe extern "C" fn()>;
pub type GufoCliExitOnSignalFn = Option<unsafe extern "C" fn(enabled: bool)>;
pub type GufoCliOpenRegistryFn = Option<unsafe extern "C" fn() -> *mut c_void>;
pub type GufoCliCloseRegistryFn = Option<unsafe extern "C" fn(registry: *mut c_void)>;

/// An option a provider declares for a command.
#[repr(C)]
pub struct GufoCliProviderOption {
    pub name: GufoCliBytes,
    pub boolean: bool,
    pub value_hint: GufoCliBytes,
    pub description: GufoCliBytes,
}

pub type GufoCliProviderOptionFn =
    Option<unsafe extern "C" fn(context: *mut c_void, option: *const GufoCliProviderOption)>;
pub type GufoCliProviderOptionsFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        command: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ),
>;
pub type GufoCliParseFloatFn =
    Option<unsafe extern "C" fn(text: GufoCliBytes, value: *mut f32) -> bool>;

#[repr(C)]
pub struct GufoCliDecideRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: u64,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
}

pub type GufoCliDecisionRunFn =
    unsafe extern "C" fn(context: *mut c_void, runner: *const GufoApiDecisionRunner);
pub type GufoCliDecisionErrorFn =
    unsafe extern "C" fn(context: *mut c_void, message: GufoCliBytes, status: i32);
pub type GufoCliDecideFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliDecideRequest,
        context: *mut c_void,
        run: GufoCliDecisionRunFn,
        error: GufoCliDecisionErrorFn,
    ),
>;

#[repr(C)]
pub struct GufoCliSpeakRequest {
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub text: GufoCliBytes,
    pub audio: GufoCliBytes,
    pub mode: GufoCliBytes,
    pub system: GufoCliBytes,
    pub tools: GufoCliBytes,
    pub reasoning: bool,
    pub language: GufoCliBytes,
    pub voice: GufoCliBytes,
    pub output: GufoCliBytes,
    pub format: GufoCliBytes,
    pub max_frames: u64,
    pub context: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub seed: u64,
    pub positionals: *const GufoCliBytes,
    pub positional_count: usize,
}

#[repr(C)]
pub struct GufoCliSpeakProvider {
    pub id: GufoCliBytes,
    pub has_driver: bool,
    pub has_create: bool,
}
pub type GufoCliSpeakProviderFn =
    Option<unsafe extern "C" fn(context: *mut c_void, provider: *const GufoCliSpeakProvider)>;
pub type GufoCliSpeakProbeFn = Option<
    unsafe extern "C" fn(
        model: GufoCliBytes,
        context: *mut c_void,
        provider: GufoCliSpeakProviderFn,
    ) -> bool,
>;
pub type GufoCliSpeakDriverFn = Option<
    unsafe extern "C" fn(provider: GufoCliBytes, request: *const GufoCliSpeakRequest) -> i32,
>;

pub type GufoCliOpenServerFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliServeRequest,
        served: *mut GufoServedModel,
        exit_code: *mut i32,
        print_usage: *mut bool,
    ) -> *mut c_void,
>;
pub type GufoCliCloseServerFn = Option<unsafe extern "C" fn(server: *mut c_void)>;
#[repr(C)]
pub struct GufoCliHipDevice {
    pub name: GufoCliBytes,
    pub architecture: GufoCliBytes,
    pub major: i32,
    pub minor: i32,
    pub total_global_mem: u64,
    pub index: i32,
}

#[repr(C)]
pub struct GufoCliHipProbe {
    pub supported: bool,
    pub major: i32,
    pub minor: i32,
    pub patch: i32,
    pub device_count: i32,
    pub error_name: GufoCliBytes,
    pub error_storage: [std::os::raw::c_char; 256],
}

pub type GufoCliHipDeviceFn = Option<unsafe extern "C" fn(*mut c_void, *const GufoCliHipDevice)>;
pub type GufoCliHipProbeFn =
    Option<unsafe extern "C" fn(*mut c_void, *mut GufoCliHipProbe, GufoCliHipDeviceFn)>;

/// The GPU memory of this process.
#[repr(C)]
#[derive(Default)]
pub struct GufoCliPeersMemory {
    pub held_bytes: u64,
    pub managed_bytes: u64,
    pub promised_bytes: u64,
    pub need_bytes: u64,
    pub need_managed_bytes: u64,
    /// `u64::MAX` when it was never measured.
    pub need_error_bytes: u64,
    pub need_weight_bytes: u64,
    pub need_state_bytes: u64,
    pub releasable_bytes: u64,
}

/// The memory of the machine.
#[repr(C)]
#[derive(Default)]
pub struct GufoCliPeersMachine {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub gpu_used_bytes: u64,
    pub gpu_free_bytes: u64,
    pub hidden_cache: bool,
}

/// What a server that tells the others about itself needs (`gufo_peers`).
#[repr(C)]
pub struct GufoCliPeersHost {
    pub beat_ms: u32,
    pub log: Option<unsafe extern "C" fn(level: u32, component: GufoCliBytes, text: GufoCliBytes)>,
    pub memory: Option<unsafe extern "C" fn(found: *mut GufoCliPeersMemory)>,
    pub machine: Option<unsafe extern "C" fn(found: *mut GufoCliPeersMachine) -> bool>,
    pub observe_need: Option<unsafe extern "C" fn(announced: extern "C" fn())>,
}

#[repr(C)]
pub struct GufoCliHost {
    pub release_version: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub eval_source_data: GufoCliBytes,
    pub eval_installed_data: GufoCliBytes,
    pub list_extensions: GufoCliListExtensionsFn,
    pub text: *const GufoCliTextHost,
    pub extension_config: *const GufoExtensionConfig,
    pub extension_host: *const GufoExtensionHost,
    pub disable_extension_modules: GufoCliPrintFn,
    pub open_registry: GufoCliOpenRegistryFn,
    pub close_registry: GufoCliCloseRegistryFn,
    pub provider_options: GufoCliProviderOptionsFn,
    pub parse_float: GufoCliParseFloatFn,
    pub transcribe: *const GufoCliTranscribeHost,
    pub video_preset: GufoCliVideoPresetFn,
    pub video_describe: GufoCliVideoDescribeFn,
    pub video_generate: GufoCliVideoGenerateFn,
    pub parse_float_chars: GufoCliParseFloatFn,
    pub prepare_serve_process: GufoCliPrintFn,
    pub open_server: GufoCliOpenServerFn,
    pub close_server: GufoCliCloseServerFn,
    pub exit_on_signal: GufoCliExitOnSignalFn,
    pub stderr_is_terminal: GufoCliStderrIsTerminalFn,
    pub probe_hip: GufoCliHipProbeFn,
    pub decide: GufoCliDecideFn,
    pub flush_output: Option<unsafe extern "C" fn()>,
    pub probe_speak: GufoCliSpeakProbeFn,
    pub speak_driver: GufoCliSpeakDriverFn,
    pub read_memory: GufoCliReadMemoryFn,
    pub measure_bandwidth: GufoCliBandwidthFn,
    pub measure_allocation: GufoCliAllocationFn,
    pub diagnose_machine: GufoCliMachineFn,
    pub peers: *const GufoCliPeersHost,
}

/// The host after its byte ranges and callbacks were checked.
struct CheckedHost<'a> {
    host: &'a GufoCliHost,
    release_version: &'a [u8],
    revision: &'a [u8],
    eval_source_data: &'a [u8],
    eval_installed_data: &'a [u8],
}

#[allow(unsafe_code)]
impl CheckedHost<'_> {
    /// Writes `text` to standard error through the extension host, as
    /// `std::cerr`, which flushes the commands' `std::cout` output first.
    fn error(&self, text: &[u8]) {
        flush();
        // SAFETY: run_command_line checked the host; its callbacks may be called.
        let host = unsafe { &*self.host.extension_host };
        if let Some(write) = host.write {
            // SAFETY: the host's callback with its context; `text` outlives
            // the call.
            unsafe { write(host.context, 2, GufoExtensionBytes::new(text)) };
        }
    }

    /// Exit code 1 after the error of a failed model call.
    fn model_status(&self, status: GufoExtensionStatus, message: &[u8]) -> Result<(), i32> {
        match status {
            GufoExtensionStatus::Ok => return Ok(()),
            GufoExtensionStatus::Rejected => {
                self.error(&[&b"Error: "[..], message, b"\n"].concat());
            }
            GufoExtensionStatus::NoMemory => self.error(b"Error: std::bad_alloc\n"),
            _ => self.error(b"Error: internal error in gufo model\n"),
        }
        Err(1)
    }

    /// The extensions built in or loaded, as text or JSON.
    fn extension_report(&self, json: bool) -> Vec<u8> {
        flush();
        let list = self.host.list_extensions.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { crate::extensions::report(list, json) }
    }

    /// The directory for the data of the user, as models and extensions use it;
    /// empty when unknown.
    fn user_data_directory(&self) -> std::path::PathBuf {
        // SAFETY: run_command_line checked the host, whose caller keeps the
        // table and its texts valid.
        let found = unsafe { (*self.host.extension_config).user_data_directory.get() };
        crate::args::os_string(found.unwrap_or_default()).into()
    }

    /// Names the server of `request` to the others on this machine, which it
    /// joins once its model loads.
    fn join_peers(&self, request: &serve::Request) -> Option<gufo_peers::Running> {
        // SAFETY: run_command_line's caller keeps the table valid.
        let host = unsafe { self.host.peers.as_ref() }?;
        let (log, memory, machine) = (host.log?, host.memory?, host.machine?);
        let observe_need = host.observe_need?;
        let (kind, model) = request.modality.identity();
        let running = gufo_peers::prepare(gufo_peers::Config {
            data: self.user_data_directory(),
            version: String::from_utf8_lossy(self.release_version).into_owned(),
            kind,
            model,
            beat: Duration::from_millis(host.beat_ms.into()),
            log: Arc::new(move |level, line| {
                // SAFETY: valid on any thread; the texts outlive the call.
                unsafe { log(level, GufoCliBytes::new(b"peers"), GufoCliBytes::new(line)) }
            }),
            memory: Arc::new(move || {
                let mut found = GufoCliPeersMemory::default();
                // SAFETY: valid on any thread; `found` is writable.
                unsafe { memory(&raw mut found) };
                gufo_peers::Memory {
                    held_bytes: found.held_bytes,
                    managed_bytes: found.managed_bytes,
                    promised_bytes: found.promised_bytes,
                    need: (found.need_bytes != 0).then_some(gufo_peers::Need {
                        bytes: found.need_bytes,
                        managed_bytes: found.need_managed_bytes,
                        error_bytes: (found.need_error_bytes != u64::MAX)
                            .then_some(found.need_error_bytes),
                        weight_bytes: found.need_weight_bytes,
                        state_bytes: found.need_state_bytes,
                    }),
                    releasable_bytes: found.releasable_bytes,
                }
            }),
            machine: Arc::new(move || {
                let mut found = GufoCliPeersMachine::default();
                // SAFETY: valid on any thread; `found` is writable.
                unsafe { machine(&raw mut found) }.then_some(gufo_peers::Machine {
                    total_bytes: found.total_bytes,
                    available_bytes: found.available_bytes,
                    gpu_used_bytes: found.gpu_used_bytes,
                    gpu_free_bytes: found.gpu_free_bytes,
                    hidden_cache: found.hidden_cache,
                })
            }),
        });
        extern "C" fn announced() {
            gufo_peers::need_announced();
        }
        // SAFETY: the host's callback; `announced` may be called at any time.
        unsafe { observe_need(announced) };
        Some(running)
    }

    /// Runs the server, or only checks the request for a `missing` model.
    fn serve(
        &self,
        registry: &Registry,
        request: &serve::Request,
        missing: Option<&Missing>,
    ) -> (i32, bool) {
        let open = self.host.open_server.expect("checked by run_command_line");
        let close = self.host.close_server.expect("checked by run_command_line");
        // Left when the model is unloaded.
        let _peers = if missing.is_none() { self.join_peers(request) } else { None };
        request.with_ffi(missing, |request| {
            flush();
            let (mut code, mut print_usage) = (0, false);
            let mut served = MaybeUninit::uninit();
            // SAFETY: the host's callback with its registry; the request, the
            // ranges and arrays it points into and the results outlive the
            // call.
            let server = unsafe {
                open(registry.0, request, served.as_mut_ptr(), &mut code, &mut print_usage)
            };
            if server.is_null() {
                return (code, print_usage);
            }
            // SAFETY: the callback filled `served`, which is valid until the
            // server is closed.
            let code = unsafe { gufo_api::serve(served.assume_init_ref()) }.unwrap_or_else(|why| {
                crate::dispatch::error(&[b"Error starting HTTP server: ", why.as_bytes(), b"\n"]);
                1
            });
            // SAFETY: opened above, and no longer used.
            unsafe { close(server) };
            (code, false)
        })
    }

    /// The exit code of a `gufo extension` or `gufo model` run, after the
    /// error of a failed one, as RunExtension and RunModel printed it.
    fn finish(&self, (status, code): (GufoExtensionStatus, i32), command: &[u8]) -> i32 {
        match status {
            GufoExtensionStatus::Ok => return code,
            GufoExtensionStatus::NoMemory => self.error(b"Error: std::bad_alloc\n"),
            _ => self.error(&[&b"Error: internal error in gufo "[..], command, b"\n"].concat()),
        }
        1
    }
}

fn owned_texts(args: &[Vec<u8>]) -> Vec<GufoCliBytes> {
    args.iter().map(|arg| GufoCliBytes::new(arg)).collect()
}

/// Collects the options `provider_options` reports.
///
/// # Safety
/// `context` is the `Vec<Declared>` the call lends; `option` points to a
/// valid value whose byte ranges are readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn add_provider_option(
    context: *mut c_void,
    option: *const GufoCliProviderOption,
) {
    // SAFETY: as the caller guarantees; nothing here unwinds but allocation
    // failure, which aborts.
    let (declared, option) = unsafe { (&mut *context.cast::<Vec<Declared>>(), &*option) };
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default().to_vec();
    declared.push(Declared {
        name: bytes(option.name),
        boolean: option.boolean,
        hint: bytes(option.value_hint),
        description: bytes(option.description),
    });
}

/// One `gufo decide` around the C++ call that holds its model.
struct DecideCall<'a> {
    run: &'a mut decide::Run<'a>,
    flush_output: unsafe extern "C" fn(),
    result: Result<i32, decide::DecisionError>,
}

/// Answers the requests with the open model.
///
/// # Safety
/// `context` is a `DecideCall`; `runner` is valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn run_decisions(context: *mut c_void, runner: *const GufoApiDecisionRunner) {
    // SAFETY: as the caller guarantees.
    let (call, runner) = unsafe { (&mut *context.cast::<DecideCall<'_>>(), &*runner) };
    gufo_ffi::guard((), || {
        let service = gufo_decision::Service::new(ServedNames::default(), Vec::new());
        call.result = Ok((call.run)(&mut |body| {
            flush();
            // SAFETY: as the caller guarantees.
            let decided = unsafe { gufo_api::decide_body(runner, &service, body) };
            // SAFETY: the host provides a valid callback.
            unsafe { (call.flush_output)() };
            decided
        }));
        flush();
    });
}

/// Receives why the model did not open.
///
/// # Safety
/// `context` is a `DecideCall`; `message` is valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn decide_failed(context: *mut c_void, message: GufoCliBytes, status: i32) {
    // SAFETY: as the caller guarantees.
    let (call, message) =
        unsafe { (&mut *context.cast::<DecideCall<'_>>(), message.get().unwrap_or_default()) };
    call.result = Err(decide::DecisionError { message: message.to_vec(), code: status });
}

#[allow(unsafe_code)]
unsafe extern "C" fn receive_hip_device(context: *mut c_void, device: *const GufoCliHipDevice) {
    // SAFETY: the host lends a live device vector for the callback.
    let devices = unsafe { &mut *context.cast::<Vec<crate::probe::HipDevice>>() };
    // SAFETY: the host lends a valid device for the callback.
    let device = unsafe { &*device };
    devices.push(crate::probe::HipDevice {
        // SAFETY: the callback's byte ranges are readable for the call.
        name: unsafe { device.name.get() }.unwrap_or_default().to_vec(),
        // SAFETY: as above.
        architecture: unsafe { device.architecture.get() }.unwrap_or_default().to_vec(),
        major: device.major,
        minor: device.minor,
        total_global_mem: device.total_global_mem,
        index: device.index,
    });
}

/// Receives the provider description from `probe_speak`.
///
/// # Safety
/// `context` points to the `Option<speak::Provider>` being filled and `provider`
/// is valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_speak_provider(
    context: *mut c_void,
    provider: *const GufoCliSpeakProvider,
) {
    // SAFETY: as the caller guarantees.
    let slot = unsafe { &mut *context.cast::<Option<speak::Provider>>() };
    // SAFETY: as the caller guarantees.
    let provider = unsafe { &*provider };
    // SAFETY: the ID is borrowed for this callback and copied here.
    let id = unsafe { provider.id.get() }.unwrap_or_default().to_vec();
    *slot = Some(speak::Provider {
        id,
        has_driver: provider.has_driver,
        has_create: provider.has_create,
    });
}

/// The options `list` (a `GufoCliProviderOptionsFn`) reports for `command`.
///
/// # Safety
/// `list` may be called with `registry`.
#[allow(unsafe_code)]
pub(crate) unsafe fn list_provider_options(
    list: unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut c_void, GufoCliProviderOptionFn),
    registry: *mut c_void,
    command: &[u8],
) -> Vec<Declared> {
    let mut declared: Vec<Declared> = Vec::new();
    // SAFETY: as the caller guarantees; `declared` and `command` outlive the
    // call.
    unsafe {
        list(
            registry,
            GufoCliBytes::new(command),
            (&raw mut declared).cast(),
            Some(add_provider_option),
        )
    };
    declared
}

/// `text` read by `parse` (a `GufoCliParseFloatFn`).
///
/// # Safety
/// `parse` may be called.
#[allow(unsafe_code)]
pub(crate) unsafe fn read_float(
    parse: unsafe extern "C" fn(GufoCliBytes, *mut f32) -> bool,
    text: &[u8],
) -> Option<f32> {
    let mut value = 0.0f32;
    // SAFETY: as the caller guarantees; `text` and `value` outlive the call.
    unsafe { parse(GufoCliBytes::new(text), &mut value) }.then_some(value)
}

/// Rust's buffered output goes out before C++ writes to the same streams.
pub(crate) fn flush() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

#[allow(unsafe_code)]
impl Host for CheckedHost<'_> {
    fn release_version(&self) -> &[u8] {
        self.release_version
    }
    fn revision(&self) -> &[u8] {
        self.revision
    }
    fn eval_source_data(&self) -> &[u8] {
        self.eval_source_data
    }
    fn eval_installed_data(&self) -> &[u8] {
        self.eval_installed_data
    }
    fn stderr_is_terminal(&self) -> bool {
        let terminal = self.host.stderr_is_terminal.expect("checked by run_command_line");
        // SAFETY: the host provides a valid callback.
        unsafe { terminal() }
    }
    fn print_banner(&self, options: &[&[u8]]) {
        crate::banner::print(self, options);
    }
    fn print_extension_diagnostics(&self) {
        let report = self.extension_report(false);
        crate::dispatch::print(&crate::crt::text_output(&report));
    }
    fn diagnose(&self, request: &crate::diagnose::Request) -> i32 {
        use crate::diagnose::{self, Mode};
        let mode = match diagnose::validate(request) {
            Ok(mode) => mode,
            Err(message) => {
                crate::dispatch::error(&[&message]);
                return 2;
            }
        };
        match mode {
            Mode::Extensions => {
                diagnose::write_output(&self.extension_report(request.json), &request.output);
                0
            }
            Mode::Report => {
                flush();
                let measure = self.host.diagnose_machine.expect("checked by run_command_line");
                // SAFETY: the host's callback.
                let report = unsafe {
                    crate::machine::report(
                        measure,
                        &request.section,
                        request.json,
                        self.user_data_directory(),
                    )
                };
                let Some((mut text, healthy)) = report else {
                    crate::dispatch::error(&[b"diagnose: missing collection result\n"]);
                    return 1;
                };
                if request.section == b"all" && !request.json {
                    text.extend_from_slice(&self.extension_report(false));
                }
                diagnose::write_output(&text, &request.output);
                i32::from(!healthy)
            }
            Mode::Fingerprint => {
                flush();
                let measure = self.host.diagnose_machine.expect("checked by run_command_line");
                // SAFETY: the host's callback.
                let Some(text) = (unsafe { crate::machine::fingerprint(measure, request.json) })
                else {
                    crate::dispatch::error(&[b"diagnose: missing collection result\n"]);
                    return 1;
                };
                diagnose::write_output(&text, &request.output);
                0
            }
            Mode::ValidateArtifact => {
                let path = crate::args::os_string(&request.validate_artifact);
                let found = Validation::of_file(path.as_ref());
                let text = if request.json { found.json() } else { found.human() };
                diagnose::write_output(&text, &request.output);
                i32::from(!found.is_valid())
            }
            Mode::Benchmark => {
                flush();
                let host = benchmark::Host {
                    machine: self.host.diagnose_machine.expect("checked by run_command_line"),
                    read_memory: self.host.read_memory,
                    bandwidth: self.host.measure_bandwidth,
                    allocation: self.host.measure_allocation,
                };
                // SAFETY: the host's callbacks.
                match unsafe { benchmark::run(&host, request) } {
                    Ok((text, success)) => {
                        diagnose::write_output(&text, &request.output);
                        i32::from(!success)
                    }
                    Err((message, code)) => {
                        crate::dispatch::error(&[&message]);
                        code
                    }
                }
            }
        }
    }
    fn extension(&self, args: &[&[u8]]) -> i32 {
        flush();
        if let Some(disable) = self.host.disable_extension_modules {
            // SAFETY: the host provides a valid callback.
            unsafe { disable() }
        }
        let host = self.host;
        // SAFETY: run_command_line checked the pointers, which stay valid for
        // the call.
        let result = unsafe { extension_run(args, host.extension_config, host.extension_host) };
        self.finish(result, b"extension")
    }
    fn model(&self, args: &[&[u8]]) -> i32 {
        flush();
        let host = self.host;
        // SAFETY: as in `extension`.
        let result = unsafe { model_run(args, host.extension_config, host.extension_host) };
        self.finish(result, b"model")
    }
    fn open_registry(&self) -> Registry {
        flush();
        let open = self.host.open_registry.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        Registry(unsafe { open() })
    }
    fn close_registry(&self, registry: Registry) {
        flush();
        let close = self.host.close_registry.expect("checked by run_command_line");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { close(registry.0) }
    }
    fn provider_options(&self, registry: &Registry, command: &[u8]) -> Vec<Declared> {
        let list = self.host.provider_options.expect("checked by run_command_line");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { list_provider_options(list, registry.0, command) }
    }
    fn parse_float(&self, text: &[u8]) -> Option<f32> {
        let parse = self.host.parse_float.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { read_float(parse, text) }
    }
    fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
        let parse = self.host.parse_float_chars.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { read_float(parse, text) }
    }
    fn prompt(
        &self,
        registry: &Registry,
        command: TextCommand,
        request: &prompt::Request,
    ) -> (i32, bool) {
        // SAFETY: run_command_line checked the table, which stays valid for
        // the call, as the registry does.
        let model = unsafe { HostModel::new(&*self.host.text, registry.0) };
        text_run::run(model, command, request)
    }
    fn bench(&self, registry: &Registry, request: &bench::Request) -> (i32, bool) {
        // SAFETY: as in `prompt`.
        let model = unsafe { HostModel::new(&*self.host.text, registry.0) };
        bench_run::run(model, request)
    }
    fn probe(&self) -> i32 {
        let run = self.host.probe_hip.expect("checked by run_command_line");
        flush();
        let mut result = GufoCliHipProbe {
            supported: false,
            major: 0,
            minor: 0,
            patch: 0,
            device_count: 0,
            error_name: GufoCliBytes::EMPTY,
            error_storage: [0; 256],
        };
        let mut devices = Vec::new();
        // SAFETY: the host's callback; `result` and `devices` outlive the call.
        unsafe { run((&raw mut devices).cast(), &mut result, Some(receive_hip_device)) };
        // SAFETY: `result` owns `error_storage`; `error_name` points into that
        // storage and remains valid until `result` is dropped.
        let error = unsafe { result.error_name.get() }.unwrap_or_default().to_vec();
        crate::probe::emit(&crate::probe::HipProbe {
            supported: result.supported,
            version: (result.major, result.minor, result.patch),
            device_count: result.device_count,
            error: (!error.is_empty()).then_some(error),
            devices,
        })
    }
    fn prepare_serve_process(&self) {
        flush();
        let prepare = self.host.prepare_serve_process.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { prepare() }
    }
    fn run_server(&self, registry: &Registry, request: &serve::Request) -> (i32, bool) {
        self.serve(registry, request, None)
    }
    fn check_server(
        &self,
        registry: &Registry,
        request: &serve::Request,
        missing: &Missing,
    ) -> (i32, bool) {
        self.serve(registry, request, Some(missing))
    }
    fn decide(
        &self,
        registry: &Registry,
        request: &decide::Request,
        run: &mut decide::Run<'_>,
    ) -> Result<i32, decide::DecisionError> {
        let options = owned_texts(&request.provider_options);
        let request = GufoCliDecideRequest {
            model: GufoCliBytes::new(&request.model),
            mmproj: GufoCliBytes::new(&request.mmproj),
            context: request.context,
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        };
        let decide = self.host.decide.expect("checked by run_command_line");
        let mut call = DecideCall {
            run,
            flush_output: self.host.flush_output.expect("checked by run_command_line"),
            result: Err(decide::DecisionError {
                message: b"internal error in gufo decide".to_vec(),
                code: 1,
            }),
        };
        flush();
        // SAFETY: the request, its ranges and `call` outlive the call, which
        // the two callbacks take.
        unsafe {
            decide(registry.0, &request, (&raw mut call).cast(), run_decisions, decide_failed);
        }
        call.result
    }
    fn transcribe(&self, registry: &Registry, request: transcribe::Request) -> i32 {
        // SAFETY: run_command_line checked the table, which stays valid for
        // the call, as the registry does.
        let mut engine = unsafe { HostEngine::new(&*self.host.transcribe, registry.0) };
        transcription::run(&mut engine, request)
    }
    fn speak_provider(&self, model: &[u8]) -> Option<speak::Provider> {
        let probe = self.host.probe_speak.expect("checked by run_command_line");
        let mut provider = None;
        flush();
        // SAFETY: the probe lends `model` and the provider slot for the call.
        unsafe {
            probe(
                GufoCliBytes::new(model),
                (&raw mut provider).cast(),
                Some(receive_speak_provider),
            )
        };
        provider
    }
    fn speak_driver(&self, provider: &speak::Provider, request: &speak::Request) -> i32 {
        let positionals = owned_texts(&request.positionals);
        let text = |bytes: &Vec<u8>| GufoCliBytes::new(bytes);
        let request = GufoCliSpeakRequest {
            model: text(&request.model),
            mmproj: text(&request.mmproj),
            text: text(&request.text),
            audio: text(&request.audio),
            mode: text(&request.mode),
            system: text(&request.system),
            tools: text(&request.tools),
            reasoning: request.reasoning,
            language: text(&request.language),
            voice: text(&request.voice),
            output: text(&request.output),
            format: text(&request.format),
            max_frames: request.max_frames,
            context: request.context,
            temperature: request.temperature,
            top_k: request.top_k,
            seed: request.seed,
            positionals: positionals.as_ptr(),
            positional_count: positionals.len(),
        };
        flush();
        let run = self.host.speak_driver.expect("checked by run_command_line");
        // SAFETY: the provider ID and request ranges outlive the call.
        unsafe { run(GufoCliBytes::new(&provider.id), &request) }
    }
    fn video_preset(&self, name: &[u8]) -> Result<Parameters, Vec<u8>> {
        flush();
        let call = self.host.video_preset.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::preset(call, name) }
    }
    fn video_describe(
        &self,
        parameters: &Parameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> Result<Vec<u8>, Vec<u8>> {
        flush();
        let call = self.host.video_describe.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::describe(call, parameters, seed, prompt_sha256) }
    }
    fn video_generate(
        &self,
        generation: &Generation,
        handle: &mut dyn FnMut(video_host::Reply) -> i32,
    ) -> i32 {
        flush();
        let call = self.host.video_generate.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::generate(call, generation, handle) }
    }
    fn resolve_models(&self, args: &[&[u8]], missing: bool) -> Result<Resolved, i32> {
        let mut resolved =
            Resolved { args: args.iter().map(|arg| arg.to_vec()).collect(), ..Resolved::default() };
        let mut report = |found: Found<'_>| match found {
            Found::Replace(index, value) => {
                if let Some(arg) = resolved.args.get_mut(index) {
                    *arg = value.to_vec();
                }
            }
            Found::Component(found) => {
                let (option, path) = (found.option.to_vec(), found.path.to_vec());
                resolved.implied.push(Implied { option, path, present: found.present });
            }
            Found::Missing(model) => resolved.missing.push(Missing {
                id: model.id.to_vec(),
                provider: model.provider.to_vec(),
                extension: model.extension.to_vec(),
            }),
        };
        let host = self.host;
        // SAFETY: as in `extension`.
        let (status, message) = unsafe {
            model_resolve_arguments(
                args,
                host.extension_config,
                host.extension_host,
                missing,
                &mut report,
            )
        };
        self.model_status(status, &message).map(|()| resolved)
    }
    fn install_model(&self, id: &[u8], draft: Option<&[u8]>) -> Result<(), i32> {
        flush();
        let host = self.host;
        let exit_on_signal = host.exit_on_signal.expect("checked by run_command_line");
        // SAFETY: the host's callbacks may be called until run_command_line
        // returns; as in `extension`.
        let (status, message) = unsafe {
            exit_on_signal(true);
            let result = model_ensure(
                id,
                draft.unwrap_or_default(),
                host.extension_config,
                host.extension_host,
            );
            exit_on_signal(false);
            result
        };
        self.model_status(status, &message)
    }
}

/// # Safety
/// The tables the host points to are null or readable.
#[allow(unsafe_code)]
unsafe fn complete(host: &GufoCliHost) -> bool {
    host.stderr_is_terminal.is_some()
        && host.list_extensions.is_some()
        && host.disable_extension_modules.is_some()
        && !host.extension_config.is_null()
        && !host.extension_host.is_null()
        && host.open_registry.is_some()
        && host.close_registry.is_some()
        && host.provider_options.is_some()
        && host.parse_float.is_some()
        && host.decide.is_some()
        && host.flush_output.is_some()
        // SAFETY: as the caller guarantees.
        && unsafe { host.transcribe.as_ref() }.is_some_and(GufoCliTranscribeHost::complete)
        && host.probe_speak.is_some()
        && host.speak_driver.is_some()
        && host.video_preset.is_some()
        && host.video_describe.is_some()
        && host.video_generate.is_some()
        && host.parse_float_chars.is_some()
        && host.prepare_serve_process.is_some()
        && host.open_server.is_some()
        && host.close_server.is_some()
        && host.exit_on_signal.is_some()
        // SAFETY: as the caller guarantees.
        && unsafe { host.text.as_ref() }.is_some_and(GufoCliTextHost::complete)
        && host.read_memory.is_some()
        && host.measure_bandwidth.is_some()
        && host.measure_allocation.is_some()
        && host.diagnose_machine.is_some()
        && host.probe_hip.is_some()
}

/// # Safety
/// As `run_command_line`.
#[allow(unsafe_code)]
unsafe fn run(args: &[&[u8]], host: *const GufoCliHost) -> Option<i32> {
    // SAFETY: as the caller guarantees.
    let host = unsafe { host.as_ref() }?;
    // SAFETY: as the caller guarantees.
    if !unsafe { complete(host) } {
        return None;
    }
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() };
    let checked = CheckedHost {
        host,
        release_version: bytes(host.release_version)?,
        revision: bytes(host.revision)?,
        eval_source_data: bytes(host.eval_source_data)?,
        eval_installed_data: bytes(host.eval_installed_data)?,
    };
    let code = dispatch(args, &checked);
    crate::dispatch::finish_output();
    flush();
    Some(code)
}

/// Runs the command line `args` (program name first) and returns the process
/// exit code; 1 after an error message on a null host, a missing callback or
/// a panic.
///
/// # Safety
/// `host` is null, or points to a valid value whose byte ranges are readable
/// and whose callbacks may be called until this returns.
#[allow(unsafe_code)]
pub(crate) unsafe fn run_command_line(args: &[&[u8]], host: *const GufoCliHost) -> i32 {
    // SAFETY: as the caller guarantees.
    match gufo_ffi::guard(None, || unsafe { run(args, host) }) {
        Some(code) => code,
        None => {
            let _ = io::stderr().write_all(b"Error: internal error in gufo\n");
            1
        }
    }
}

/// # Safety
/// As `gufo_cli_run_text_command`.
#[allow(unsafe_code)]
pub(crate) unsafe fn run_text_command(
    command: &[u8],
    args: &[&[u8]],
    host: *const GufoCliHost,
) -> Option<i32> {
    // SAFETY: as the caller guarantees.
    let host = unsafe { host.as_ref() }?;
    // SAFETY: as the caller guarantees.
    let text = unsafe { host.text.as_ref() }?;
    if !(text.complete()
        && host.open_registry.is_some()
        && host.close_registry.is_some()
        && host.provider_options.is_some()
        && host.parse_float.is_some())
    {
        return None;
    }
    let host = CheckedHost {
        host,
        release_version: b"",
        revision: b"",
        eval_source_data: b"",
        eval_installed_data: b"",
    };
    match command {
        b"prompt" => Some(prompt::run(&host, TextCommand::Prompt, args)),
        b"chat" => Some(prompt::run(&host, TextCommand::Chat, args)),
        b"bench" => Some(bench::run(&host, args)),
        _ => None,
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::benchmark::{
        GufoCliAllocationPathFn, GufoCliBandwidthPathFn, GufoCliBenchmarkOptions, GufoCliPages,
    };

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn read_memory(_: *const u8, _: usize) -> u64 {
        1
    }
    unsafe extern "C" fn measure_bandwidth(
        options: *const GufoCliBenchmarkOptions,
        context: *mut c_void,
        path: GufoCliBandwidthPathFn,
    ) {
        CALLS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the options are lent for the call.
        let options = unsafe { &*options };
        assert_eq!((options.warmup, options.repetitions, options.duration_ms), (2, 10, 2000));
        // SAFETY: zeros are null pointers, empty ranges and false.
        let result = unsafe { std::mem::zeroed() };
        // SAFETY: the callback and context are valid for this test call.
        unsafe { path.unwrap()(context, &raw const result) };
    }
    unsafe extern "C" fn measure_allocation(
        options: *const GufoCliBenchmarkOptions,
        pages: *mut GufoCliPages,
        context: *mut c_void,
        path: GufoCliAllocationPathFn,
    ) -> bool {
        CALLS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the options, their sizes and `pages` are lent for the call.
        let sizes = unsafe {
            *pages = GufoCliPages { size_bytes: 4096, ..GufoCliPages::default() };
            std::slice::from_raw_parts((*options).working_set_bytes, (*options).working_set_count)
        };
        if sizes == [1 << 20] {
            return false; // as a build without HIP
        }
        assert_eq!(sizes, [2 << 20, 3 << 20]);
        // SAFETY: zeros are null pointers, empty ranges and false.
        let result = unsafe { std::mem::zeroed() };
        // SAFETY: the callback and context are valid for this test call.
        unsafe { path.unwrap()(context, &raw const result) };
        true
    }
    unsafe extern "C" fn diagnose_machine(
        section: GufoCliBytes,
        context: *mut c_void,
        result: crate::machine::GufoCliMachineResultFn,
    ) {
        CALLS.fetch_add(10, Ordering::SeqCst);
        // SAFETY: the section is lent for the call.
        if matches!(unsafe { section.get() }, Some(b"all" | b"")) {
            // SAFETY: zeros are null pointers, empty ranges and false.
            let (host, mut machine): (
                gufo_machine_inventory::abi::GufoMachineHost,
                crate::machine::GufoCliMachine,
            ) = unsafe { std::mem::zeroed() };
            machine.host = &raw const host;
            // SAFETY: the callback and context of this call.
            unsafe { result.unwrap()(context, &machine) };
            return;
        }
        // SAFETY: as above.
        assert_eq!(unsafe { section.get() }, Some(&b"gpu"[..]));
    }
    unsafe extern "C" fn list_extensions(
        _: *mut c_void,
        _: crate::extensions::GufoCliExtensionListingFn,
    ) {
        CALLS.fetch_add(100, Ordering::SeqCst);
    }
    unsafe extern "C" fn probe(
        _: *mut c_void,
        result: *mut GufoCliHipProbe,
        _: GufoCliHipDeviceFn,
    ) {
        // SAFETY: run_command_line lends a valid result for the call.
        unsafe {
            *result = GufoCliHipProbe {
                supported: false,
                major: 0,
                minor: 0,
                patch: 0,
                device_count: 0,
                error_name: GufoCliBytes::EMPTY,
                error_storage: [0; 256],
            }
        };
    }
    unsafe extern "C" fn terminal() -> bool {
        false
    }
    unsafe extern "C" fn print() {}
    unsafe extern "C" fn open() -> *mut c_void {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn close(_: *mut c_void) {}
    unsafe extern "C" fn options(
        _: *mut c_void,
        command: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ) {
        // SAFETY: the command bytes are lent for the call.
        if unsafe { command.get() } != Some(&b"decide"[..]) {
            return;
        }
        let option = GufoCliProviderOption {
            name: GufoCliBytes::new(b"--level"),
            boolean: false,
            value_hint: GufoCliBytes::new(b"N"),
            description: GufoCliBytes::new(b"(p)"),
        };
        // SAFETY: the sink and context the call lends.
        unsafe { add.unwrap()(context, &option) };
    }
    unsafe extern "C" fn float(text: GufoCliBytes, value: *mut f32) -> bool {
        // SAFETY: lent for the call.
        let text = unsafe { text.get() }.unwrap();
        match std::str::from_utf8(text).ok().and_then(|text| text.parse().ok()) {
            Some(parsed) => {
                // SAFETY: the out parameter of the call.
                unsafe { *value = parsed };
                true
            }
            None => false,
        }
    }
    unsafe extern "C" fn decide(
        _: *mut c_void,
        request: *const GufoCliDecideRequest,
        context: *mut c_void,
        _: GufoCliDecisionRunFn,
        error: GufoCliDecisionErrorFn,
    ) {
        // SAFETY: lent for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        let options =
            unsafe { gufo_ffi::input(request.provider_options, request.provider_option_count) };
        // SAFETY: as above.
        let first = unsafe { options.unwrap()[0].get() }.unwrap();
        assert_eq!(first, b"--level=4");
        assert_eq!(request.context, 9);
        // SAFETY: the callback and context are lent for this call.
        unsafe { error(context, GufoCliBytes::EMPTY, 9) };
    }
    unsafe extern "C" fn probe_speak(
        _: GufoCliBytes,
        context: *mut c_void,
        report: GufoCliSpeakProviderFn,
    ) -> bool {
        let provider = GufoCliSpeakProvider {
            id: GufoCliBytes::new(b"recorder"),
            has_driver: true,
            has_create: true,
        };
        // SAFETY: the callback and context are lent for this call.
        unsafe { report.unwrap()(context, &provider) };
        true
    }
    unsafe extern "C" fn speak_driver(_: GufoCliBytes, request: *const GufoCliSpeakRequest) -> i32 {
        // SAFETY: lent for the call.
        let request = unsafe { &*request };
        assert_eq!(request.temperature, 0.25);
        request.top_k
    }
    unsafe extern "C" fn video_preset(
        name: GufoCliBytes,
        context: *mut c_void,
        result: video_host::GufoCliVideoPresetResultFn,
    ) {
        // SAFETY: the name is lent for the call.
        let name = unsafe { name.get() };
        let known = name == Some(b"dev");
        let error: &[u8] = if name == Some(b"silent") { b"" } else { b"no preset" };
        let parameters =
            Parameters { frames: 22, selected_frames: vec![0, 11], ..Parameters::default() };
        let lent = parameters.lend();
        let pointer = if known { &raw const lent } else { std::ptr::null() };
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, pointer, GufoCliBytes::new(error)) };
    }
    unsafe extern "C" fn video_describe(
        parameters: *const gufo_video_parameters::GufoVideoParameters,
        seed: u64,
        sha256: GufoCliBytes,
        context: *mut c_void,
        result: video_host::GufoCliVideoResultFn,
    ) {
        // SAFETY: the parameters and the hash are lent for the call.
        let (parameters, sha256) =
            unsafe { (Parameters::read(&*parameters).unwrap(), sha256.get()) };
        assert_eq!((parameters.frames, parameters.selected_frames), (22, vec![0, 11]));
        assert_eq!((seed, sha256.unwrap().len()), (7, 64));
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, 0, GufoCliBytes::new(b"{}")) };
    }
    unsafe extern "C" fn video_generate(
        request: *const video_host::GufoCliVideoRequest,
        context: *mut c_void,
        result: video_host::GufoCliVideoResultFn,
    ) {
        // SAFETY: the request is lent for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        let texts = unsafe { (request.output.get(), request.prompt.get(), request.model.get()) };
        assert_eq!(texts, (Some(&b"a.mp4"[..]), Some(&b"p q"[..]), Some(&b"."[..])));
        assert_eq!((request.has_manifest, request.seed, request.parameters.frames), (false, 7, 22));
        // SAFETY: the callback and context of this call.
        unsafe { result.unwrap()(context, 130, GufoCliBytes::new(b"cancelled")) };
    }
    unsafe extern "C" fn serve(
        _: *mut c_void,
        request: *const GufoCliServeRequest,
        _: *mut GufoServedModel,
        exit_code: *mut i32,
        _: *mut bool,
    ) -> *mut c_void {
        // SAFETY: run_command_line lends a valid request for the call.
        let request = unsafe { &*request };
        assert!(request.llm.is_null() && !request.model.is_null());
        // SAFETY: as above.
        let name = unsafe { (*request.model).served_model_name.get() }.unwrap();
        let code =
            i32::try_from(request.server.port.value).unwrap() + i32::try_from(name.len()).unwrap();
        // SAFETY: as above.
        unsafe { *exit_code = code };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn close_server(_: *mut c_void) {}
    unsafe extern "C" fn exit_on_signal(_: bool) {}

    fn config() -> &'static GufoExtensionConfig {
        let empty = GufoExtensionBytes::EMPTY;
        Box::leak(Box::new(GufoExtensionConfig {
            build_id: empty,
            api_version: empty,
            os_name: empty,
            module_suffix: empty,
            user_data_directory: empty,
            builtin_models: empty,
            user_cache_directory: empty,
        }))
    }

    fn extension_host() -> &'static GufoExtensionHost {
        Box::leak(Box::new(GufoExtensionHost {
            context: std::ptr::null_mut(),
            message: None,
            write: None,
            ask: None,
            set_env: None,
            canonical: None,
            copy_source: None,
            lock_store: None,
            unlock_stores: None,
            find_executable: None,
            run: None,
            module_build_id: None,
            builtin_extensions: None,
            check_conflicts_builtin: None,
            check_conflicts_installed: None,
            check_dependencies: None,
            verify_module: None,
            clone_file: None,
            model_sources: None,
            resolve_model_source: None,
            available_space: None,
        }))
    }

    fn host() -> GufoCliHost {
        GufoCliHost {
            release_version: GufoCliBytes::new(b"v"),
            revision: GufoCliBytes::new(b"r"),
            eval_source_data: GufoCliBytes::EMPTY,
            eval_installed_data: GufoCliBytes::EMPTY,
            stderr_is_terminal: Some(terminal),
            list_extensions: Some(list_extensions),
            text: &raw const crate::text_host::tests::TABLE,
            read_memory: Some(read_memory),
            measure_bandwidth: Some(measure_bandwidth),
            measure_allocation: Some(measure_allocation),
            diagnose_machine: Some(diagnose_machine),
            probe_hip: Some(probe),
            extension_config: config(),
            extension_host: extension_host(),
            disable_extension_modules: Some(print),
            open_registry: Some(open),
            close_registry: Some(close),
            provider_options: Some(options),
            parse_float: Some(float),
            decide: Some(decide),
            flush_output: Some(print),
            transcribe: &raw const crate::transcribe_host::tests::TABLE,
            probe_speak: Some(probe_speak),
            speak_driver: Some(speak_driver),
            video_preset: Some(video_preset),
            video_describe: Some(video_describe),
            video_generate: Some(video_generate),
            parse_float_chars: Some(float),
            prepare_serve_process: Some(print),
            open_server: Some(serve),
            close_server: Some(close_server),
            exit_on_signal: Some(exit_on_signal),
            peers: std::ptr::null(),
        }
    }

    fn call(args: &[&[u8]], host: &GufoCliHost) -> i32 {
        // SAFETY: a valid host for the call.
        unsafe { run_command_line(args, host) }
    }

    #[test]
    fn diagnose_calls_the_host_of_its_mode() {
        // One test holds every call, as the counter is shared.
        let run = |args: &[&[u8]]| {
            let before = CALLS.load(Ordering::SeqCst);
            let code = call(&[&[&b"gufo"[..]], args].concat(), &host());
            (code, CALLS.load(Ordering::SeqCst) - before)
        };
        assert_eq!(run(&[b"diagnose", b"--fingerprint"]), (0, 10));
        let hip: [&[u8]; 6] =
            [b"diagnose", b"--benchmark", b"bandwidth", b"--warmup=2", b"--backends", b"hip"];
        assert_eq!(run(&hip), (0, 11));
        let allocation = |sizes| run(&[b"diagnose", b"--benchmark=allocation", sizes]);
        // One path of ten and without a reason; a build without HIP; no size.
        assert_eq!(allocation(b"--working-set-mib=2,3"), (1, 11));
        assert_eq!(allocation(b"--working-set-mib=1"), (0, 11));
        assert_eq!(allocation(b"--working-set-mib=0"), (2, 10));
        assert_eq!(run(&[b"diagnose", b"--validate-artifact", b"does-not-exist"]), (1, 0));
        // This host gives no result.
        assert_eq!(run(&[b"diagnose", b"--section", b"gpu", b"--json"]), (1, 10));
        // An unsupported machine; the text report names the extensions too.
        assert_eq!(run(&[b"diagnose", b"--json"]), (1, 10));
        assert_eq!(run(&[b"diagnose"]), (1, 110));
        assert_eq!(run(&[b"diagnose", b"--section", b"extensions"]), (0, 100));
        assert_eq!(run(&[b"--version"]), (0, 100));
        assert_eq!(run(&[b"diagnose", b"--section", b"nope"]), (2, 0));
    }

    #[test]
    fn rust_commands_reach_their_typed_callbacks() {
        // A request file keeps decide from reading the test runner's stdin.
        let request = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml").as_bytes();
        assert_eq!(
            call(
                &[b"gufo", b"decide", b"-m", b".", b"-c", b"9", b"-f", request, b"--level=4"],
                &host()
            ),
            9
        );
        assert_eq!(call(&[b"gufo", b"transcribe", b"x.wav"], &host()), 2);
        assert_eq!(
            call(
                &[
                    b"gufo",
                    b"speak",
                    b"-m",
                    b".",
                    b"-o",
                    b"out.wav",
                    b"--temperature=0.25",
                    b"--top-k",
                    b"-3",
                    b"hello"
                ],
                &host()
            ),
            -3
        );
        // An unknown preset stops the command; the known one generates.
        assert_eq!(call(&[b"gufo", b"video", b"p"], &host()), 2);
        // A refusal without a reason only prints the help.
        assert_eq!(call(&[b"gufo", b"video", b"--preset=silent", b"p"], &host()), 0);
        let report = std::env::temp_dir().join(format!("gufo-abi-{}.json", std::process::id()));
        let path = report.to_string_lossy().into_owned();
        let video: [&[u8]; 6] = [b"gufo", b"video", b"--preset=dev", b"--seed=7", b"-m", b"."];
        let output: [&[u8]; 6] = [b"-o", b"a.mp4", b"--parameters", path.as_bytes(), b"p", b"q"];
        assert_eq!(call(&[video, output].concat(), &host()), 130);
        assert_eq!(std::fs::read(&report).unwrap(), b"{}");
        std::fs::remove_file(&report).unwrap();
        assert_eq!(
            call(&[b"gufo", b"serve", b"-p", b"7", b"rerank", b"--served-model-name=a"], &host()),
            8
        );
        assert_eq!(call(&[b"gufo", b"serve", b"embedding", b"-j", b"1"], &host()), 2);
        assert_eq!(call(&[b"gufo", b"prompt", b"-m", b".", b"abc", b"de"], &host()), 6);
        assert_eq!(call(&[b"gufo", b"chat", b"abc"], &host()), 2);
        assert_eq!(call(&[b"gufo", b"bench", b"-m", b".", b"-n", b"3,4"], &host()), 7);
        assert_eq!(call(&[b"gufo", b"probe"], &host()), 0);
    }

    #[test]
    fn extension_failures_print_through_the_extension_host() {
        // `list` needs the model sources, which this host leaves out.
        assert_eq!(call(&[b"gufo", b"model", b"list"], &host()), 1);
        assert_eq!(call(&[b"gufo", b"extension"], &host()), 1);
    }

    #[test]
    fn rejects_invalid_input() {
        let mut missing = host();
        missing.disable_extension_modules = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut missing = host();
        missing.text = std::ptr::null();
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut missing = host();
        missing.video_generate = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut unset = host();
        unset.extension_host = std::ptr::null();
        assert_eq!(call(&[b"gufo", b"serve"], &unset), 1);
        let mut broken = host();
        broken.revision = GufoCliBytes { data: std::ptr::null(), len: 3 };
        assert_eq!(call(&[b"gufo", b"-h"], &broken), 1);
        // SAFETY: a null host is refused.
        assert_eq!(unsafe { run_command_line(&[], std::ptr::null()) }, 1);
    }
}
