//! The C ABI: the host table and the run of a command line with it; see
//! gufo/cli.h.

use gufo_program_model::{
    GufoCliBytes, GufoCliDecideRequest, GufoCliHipDevice, GufoCliHipProbe, GufoCliPeersMachine,
    GufoCliPeersMemory, GufoCliProviderOption, GufoCliProviderOptionFn, GufoCliSpeakProvider,
    GufoCliSpeakRequest, GufoCliTranscribeHost,
};
use gufo_program_model::{GufoCliHost, GufoCliTextHost};
use std::ffi::c_void;
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gufo_api::GufoApiDecisionRunner;
use gufo_extension_manager::{
    Found, GufoExtensionBytes, GufoExtensionStatus, extension_run, model_ensure,
    model_resolve_arguments, model_run,
};

use crate::diagnose::benchmark;
use crate::dispatch::{Host, Missing, Registry, Resolved, dispatch};
use crate::host::out::Given;
use crate::options::command::Implied;
use crate::options::provider::{self, Declaration, Declared};
use crate::options::values::bytes;
use crate::text::host::HostModel;
use crate::text::prompt::TextCommand;
use crate::text::{self, prompt};
use crate::transcribe::host::{HostEngine, Interrupt};
use crate::video::host::{self as video_host, Generation};
use crate::{bench, decide, serve, speak, transcribe};
use gufo_diagnostic_artifacts::validator::Validation;
use gufo_serve_host::ServedNames;
use gufo_video_parameters::Parameters;

/// The machine as the host describes it, or else as the system does.
#[allow(unsafe_code)]
fn machine_of(
    host: Option<unsafe extern "C" fn(found: *mut GufoCliPeersMachine) -> bool>,
) -> Option<gufo_peers::Machine> {
    let Some(machine) = host else { return gufo_peers::read_machine() };
    let mut found = GufoCliPeersMachine::default();
    // SAFETY: valid on any thread; `found` is writable.
    unsafe { machine(&raw mut found) }.then_some(gufo_peers::Machine {
        total_bytes: found.total_bytes,
        available_bytes: found.available_bytes,
        gpu_used_bytes: found.gpu_used_bytes,
        gpu_pending_bytes: 0,
        gpu_free_bytes: found.gpu_free_bytes,
        hidden_cache: found.hidden_cache,
    })
}

/// The directory of the cgroup files: the root, unless a test names one.
fn cgroup_root_of(bytes: &[u8]) -> PathBuf {
    if bytes.is_empty() { PathBuf::from("/") } else { crate::args::os_string(bytes).into() }
}

/// What the model announced, if it did.
fn need_of(found: &GufoCliPeersMemory) -> Option<gufo_peers::Need> {
    found.has_need().then_some(gufo_peers::Need {
        bytes: found.need_bytes,
        managed_bytes: found.need_managed_bytes,
        npu_bytes: found.need_npu_bytes,
        host_bytes: found.need_host_bytes,
        error_bytes: (found.need_error_bytes != u64::MAX).then_some(found.need_error_bytes),
        weight_bytes: found.need_weight_bytes,
        state_bytes: found.need_state_bytes,
        later_bytes: found.need_later_bytes,
    })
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
    fn flush_output(&self) -> unsafe extern "C" fn() {
        self.host.model.flush_output.expect("checked by run_command_line")
    }

    fn interrupt(&self) -> Interrupt {
        let (catch, came) = (self.host.model.catch_interrupt, self.host.model.interrupted);
        Interrupt {
            catch: catch.expect("checked by run_command_line"),
            came: came.expect("checked by run_command_line"),
        }
    }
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
        let list = self.host.model.list_extensions.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { crate::diagnose::extensions::report(list, json) }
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
        let host = unsafe { self.host.model.peers.as_ref() }?;
        let (log, memory, machine) = (host.log?, host.memory?, host.machine);
        let observe_need = host.observe_need?;
        // SAFETY: run_command_line's caller keeps the table and its texts valid.
        let cgroup_root = cgroup_root_of(unsafe { host.cgroup_root.get() }.unwrap_or_default());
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
                    npu_bytes: found.npu_bytes,
                    managed_bytes: found.managed_bytes,
                    promised_bytes: found.promised_bytes(),
                    need: need_of(&found),
                    releasable_bytes: found.releasable_bytes(),
                }
            }),
            machine: Arc::new(move || machine_of(machine)),
            cgroup: Arc::new(move || gufo_peers::read_cgroup(&cgroup_root)),
        });
        extern "C" fn announced(found: *const GufoCliPeersMemory) {
            // SAFETY: the host's callback lends it for the call.
            gufo_peers::need_announced(unsafe { found.as_ref() }.and_then(need_of));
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
        let open = self.host.model.open_server.expect("checked by run_command_line");
        let close = self.host.model.close_server.expect("checked by run_command_line");
        // Left when the model is unloaded.
        let _peers = if missing.is_none() { self.join_peers(request) } else { None };
        let version = [self.release_version, b" (", self.revision, b")"].concat();
        request.with_ffi(missing, &version, |request| {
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
/// `context` is the `Vec<Declaration>` the call lends; `option` points to a
/// valid value whose byte ranges are readable for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn add_provider_option(
    context: *mut c_void,
    option: *const GufoCliProviderOption,
) {
    // SAFETY: as the caller guarantees; nothing here unwinds but allocation
    // failure, which aborts.
    let (declared, option) = unsafe { (&mut *context.cast::<Vec<Declaration>>(), &*option) };
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() }.unwrap_or_default().to_vec();
    declared.push(Declaration {
        provider: bytes(option.provider),
        capability: option.capability,
        available: option.available,
        name: bytes(option.name),
        kind: option.kind,
        help: bytes(option.help),
    });
}

/// One `gufo decide` around the C++ call that holds its model.
struct DecideCall<'a> {
    run: &'a mut decide::Run<'a>,
    flush_output: unsafe extern "C" fn(),
    code: Option<i32>,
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
        call.code = Some((call.run)(&mut |body| {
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

#[allow(unsafe_code)]
unsafe extern "C" fn receive_hip_device(context: *mut c_void, device: *const GufoCliHipDevice) {
    // SAFETY: the host lends a live device vector for the callback.
    let devices = unsafe { &mut *context.cast::<Vec<crate::diagnose::probe::HipDevice>>() };
    // SAFETY: the host lends a valid device for the callback.
    let device = unsafe { &*device };
    devices.push(crate::diagnose::probe::HipDevice {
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

/// The options `command` lists, of the declarations `list` (a
/// `GufoCliProviderOptionsFn`) reports for it.
///
/// # Safety
/// `list` may be called with `registry`.
#[allow(unsafe_code)]
pub(crate) unsafe fn list_provider_options(
    list: unsafe extern "C" fn(*mut c_void, GufoCliBytes, *mut c_void, GufoCliProviderOptionFn),
    registry: *mut c_void,
    command: &[u8],
) -> Vec<Declared> {
    let mut declared: Vec<Declaration> = Vec::new();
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
    provider::describe(command, &declared)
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
        let terminal = self.host.model.stderr_is_terminal.expect("checked by run_command_line");
        // SAFETY: the host provides a valid callback.
        unsafe { terminal() }
    }
    fn print_banner(&self, options: &[&[u8]]) {
        crate::banner::print(self, options);
    }
    fn print_extension_diagnostics(&self) {
        let report = self.extension_report(false);
        crate::dispatch::print(&crate::host::crt::text_output(&report));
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
                diagnose::write_output(
                    &self.extension_report(request.json),
                    request.output.as_deref(),
                );
                0
            }
            Mode::Report => {
                flush();
                let measure =
                    self.host.model.diagnose_machine.expect("checked by run_command_line");
                // SAFETY: the host's callback.
                let report = unsafe {
                    crate::diagnose::machine::report(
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
                diagnose::write_output(&text, request.output.as_deref());
                i32::from(!healthy)
            }
            Mode::Fingerprint => {
                flush();
                let measure =
                    self.host.model.diagnose_machine.expect("checked by run_command_line");
                // SAFETY: the host's callback.
                let Some(text) =
                    (unsafe { crate::diagnose::machine::fingerprint(measure, request.json) })
                else {
                    crate::dispatch::error(&[b"diagnose: missing collection result\n"]);
                    return 1;
                };
                diagnose::write_output(&text, request.output.as_deref());
                0
            }
            Mode::ValidateArtifact => {
                let path = crate::args::os_string(
                    request.validate_artifact.as_deref().unwrap_or_default(),
                );
                let found = Validation::of_file(path.as_ref());
                let text = if request.json { found.json() } else { found.human() };
                diagnose::write_output(&text, request.output.as_deref());
                i32::from(!found.is_valid())
            }
            Mode::Benchmark => {
                flush();
                let host = benchmark::Host {
                    machine: self.host.model.diagnose_machine.expect("checked by run_command_line"),
                    read_memory: self.host.model.read_memory,
                    bandwidth: self.host.model.measure_bandwidth,
                    allocation: self.host.model.measure_allocation,
                };
                // SAFETY: the host's callbacks.
                match unsafe { benchmark::run(&host, request) } {
                    Ok((text, success)) => {
                        diagnose::write_output(&text, request.output.as_deref());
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
        if let Some(disable) = self.host.model.disable_extension_modules {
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
        let open = self.host.model.open_registry.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        Registry(unsafe { open() })
    }
    fn close_registry(&self, registry: Registry) {
        flush();
        let close = self.host.model.close_registry.expect("checked by run_command_line");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { close(registry.0) }
    }
    fn provider_options(&self, registry: &Registry, command: &[u8]) -> Vec<Declared> {
        let list = self.host.model.provider_options.expect("checked by run_command_line");
        // SAFETY: the host's callback with the registry it opened.
        unsafe { list_provider_options(list, registry.0, command) }
    }
    fn prompt(
        &self,
        registry: &Registry,
        command: TextCommand,
        request: &prompt::Request,
    ) -> (i32, bool) {
        // SAFETY: run_command_line checked the table, which stays valid for
        // the call, as the registry does.
        let model = unsafe { HostModel::new(&*self.host.text, registry.0, self.flush_output()) };
        text::run::run(model, command, request)
    }
    fn bench(&self, registry: &Registry, request: &bench::Request) -> (i32, bool) {
        // SAFETY: as in `prompt`.
        let model = unsafe { HostModel::new(&*self.host.text, registry.0, self.flush_output()) };
        bench::run::run(model, request)
    }
    fn probe(&self) -> i32 {
        let run = self.host.model.probe_hip.expect("checked by run_command_line");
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
        crate::diagnose::probe::emit(&crate::diagnose::probe::HipProbe {
            supported: result.supported,
            version: (result.major, result.minor, result.patch),
            device_count: result.device_count,
            error: (!error.is_empty()).then_some(error),
            devices,
        })
    }
    fn prepare_serve_process(&self) {
        flush();
        let prepare = self.host.model.prepare_serve_process.expect("checked by run_command_line");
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
            model: bytes(&request.model),
            mmproj: bytes(&request.mmproj),
            // Validation refused an explicit 0, so 0 stands for no --context.
            context: request.context.unwrap_or(0),
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
        };
        let decide = self.host.model.decide.expect("checked by run_command_line");
        let mut call = DecideCall { run, flush_output: self.flush_output(), code: None };
        let mut given = Given::default();
        flush();
        // SAFETY: the request, its ranges, `call` and `given` outlive the
        // call, whose callbacks take the last two.
        unsafe {
            decide(registry.0, &request, (&raw mut call).cast(), run_decisions, given.out());
        }
        let (code, message) = match (given.failure, call.code) {
            (Some(failure), _) => failure,
            (None, Some(code)) => return Ok(code),
            (None, None) => (1, b"internal error in gufo decide".to_vec()),
        };
        Err(decide::DecisionError { message, code })
    }
    fn transcribe(&self, registry: &Registry, request: transcribe::Request) -> i32 {
        // SAFETY: run_command_line checked the table, which stays valid for
        // the call, as the registry does.
        let mut engine =
            unsafe { HostEngine::new(&*self.host.model.transcribe, registry.0, self.interrupt()) };
        transcribe::run::run(&mut engine, request)
    }
    fn speak_provider(&self, model: &[u8]) -> Option<speak::Provider> {
        let probe = self.host.model.probe_speak.expect("checked by run_command_line");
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
            model: bytes(&request.model),
            mmproj: bytes(&request.mmproj),
            text: text(&request.text),
            audio: bytes(&request.audio),
            mode: text(&request.mode),
            system: text(&request.system),
            tools: bytes(&request.tools),
            reasoning: request.reasoning,
            language: text(&request.language),
            voice: text(&request.voice),
            output: bytes(&request.output),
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
        let run = self.host.model.speak_driver.expect("checked by run_command_line");
        let Interrupt { catch, .. } = self.interrupt();
        // SAFETY: the provider ID and request ranges outlive the call.
        unsafe {
            catch(true);
            let code = run(GufoCliBytes::new(&provider.id), &request);
            catch(false);
            code
        }
    }
    fn video_preset(&self, name: &[u8]) -> Result<Parameters, Vec<u8>> {
        flush();
        let call = self.host.model.video_preset.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::preset(call, name) }
    }
    fn video_reference_frames(&self, references: &[Vec<u8>]) -> Result<Option<i32>, Vec<u8>> {
        flush();
        let call = self.host.model.video_reference_frames.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::reference_frames(call, references) }
    }
    fn video_describe(
        &self,
        parameters: &Parameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> Result<Vec<u8>, Vec<u8>> {
        flush();
        let call = self.host.model.video_describe.expect("checked by run_command_line");
        // SAFETY: the host's callback.
        unsafe { video_host::describe(call, parameters, seed, prompt_sha256) }
    }
    fn video_generate(
        &self,
        generation: &Generation,
        handle: &mut dyn FnMut(video_host::Reply) -> i32,
    ) -> i32 {
        flush();
        let call = self.host.model.video_generate.expect("checked by run_command_line");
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
        let exit_on_signal = host.model.exit_on_signal.expect("checked by run_command_line");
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
    host.model.stderr_is_terminal.is_some()
        && host.model.list_extensions.is_some()
        && host.model.disable_extension_modules.is_some()
        && !host.extension_config.is_null()
        && !host.extension_host.is_null()
        && host.model.open_registry.is_some()
        && host.model.close_registry.is_some()
        && host.model.provider_options.is_some()
        && host.model.decide.is_some()
        && host.model.catch_interrupt.is_some()
        && host.model.interrupted.is_some()
        && host.model.flush_output.is_some()
        // SAFETY: as the caller guarantees.
        && unsafe { host.model.transcribe.as_ref() }.is_some_and(GufoCliTranscribeHost::complete)
        && host.model.probe_speak.is_some()
        && host.model.speak_driver.is_some()
        && host.model.video_preset.is_some()
        && host.model.video_reference_frames.is_some()
        && host.model.video_describe.is_some()
        && host.model.video_generate.is_some()
        && host.model.prepare_serve_process.is_some()
        && host.model.open_server.is_some()
        && host.model.close_server.is_some()
        && host.model.exit_on_signal.is_some()
        // SAFETY: as the caller guarantees.
        && unsafe { host.text.as_ref() }.is_some_and(GufoCliTextHost::complete)
        && host.model.read_memory.is_some()
        && host.model.measure_bandwidth.is_some()
        && host.model.measure_allocation.is_some()
        && host.model.diagnose_machine.is_some()
        && host.model.probe_hip.is_some()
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
        && host.model.open_registry.is_some()
        && host.model.close_registry.is_some()
        && host.model.provider_options.is_some()
        && host.model.flush_output.is_some())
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
    use gufo_api::GufoServedModel;
    use gufo_extension_manager::{GufoExtensionConfig, GufoExtensionHost};
    use gufo_program_model::GufoCliOut;
    use gufo_program_model::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
        result: gufo_program_model::GufoCliMachineResultFn,
    ) {
        CALLS.fetch_add(10, Ordering::SeqCst);
        // SAFETY: the section is lent for the call.
        if matches!(unsafe { section.get() }, Some(b"all" | b"")) {
            // SAFETY: zeros are null pointers, empty ranges and false.
            let (host, mut machine): (
                gufo_machine_inventory::abi::GufoMachineHost,
                gufo_program_model::GufoCliMachine,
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
        _: gufo_program_model::GufoCliExtensionListingFn,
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
            provider: GufoCliBytes::new(b"p"),
            capability: crate::capability::DECISION_CAPABILITY,
            available: true,
            name: GufoCliBytes::new(b"--level"),
            kind: provider::INTEGER,
            help: GufoCliBytes::EMPTY,
        };
        // SAFETY: the sink and context the call lends.
        unsafe { add.unwrap()(context, &option) };
    }
    unsafe extern "C" fn decide(
        _: *mut c_void,
        request: *const GufoCliDecideRequest,
        _: *mut c_void,
        _: GufoCliDecisionRunFn,
        out: GufoCliOut,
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
        unsafe { out.failed.unwrap()(out.out, 9, GufoCliBytes::EMPTY) };
    }
    /// Whether the last `catch_interrupt` turned it on.
    static CATCHING: AtomicBool = AtomicBool::new(false);
    unsafe extern "C" fn catch_interrupt(on: bool) {
        assert_ne!(CATCHING.swap(on, Ordering::SeqCst), on);
    }
    unsafe extern "C" fn interrupted() -> bool {
        false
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
        // Ctrl-C is caught while the driver runs.
        assert!(CATCHING.load(Ordering::SeqCst));
        request.top_k
    }
    unsafe extern "C" fn video_preset(
        name: GufoCliBytes,
        context: *mut c_void,
        result: gufo_program_model::GufoCliVideoParametersFn,
        out: GufoCliOut,
    ) {
        // SAFETY: the name is lent for the call.
        let name = unsafe { name.get() };
        let known = name == Some(b"dev");
        let error: &[u8] = if name == Some(b"silent") { b"" } else { b"no preset" };
        let parameters =
            Parameters { frames: 22, selected_frames: vec![0, 11], ..Parameters::default() };
        let lent = parameters.lend();
        if known {
            // SAFETY: the callback and context of this call.
            unsafe { result.unwrap()(context, &raw const lent) };
        } else {
            // SAFETY: as above.
            unsafe { out.failed.unwrap()(out.out, 2, GufoCliBytes::new(error)) };
        }
    }
    unsafe extern "C" fn video_reference_frames(
        _: *const GufoCliBytes,
        _: usize,
        _: *mut i32,
        _: GufoCliOut,
    ) {
        unreachable!("no test here names a reference");
    }
    unsafe extern "C" fn video_describe(
        parameters: *const gufo_video_parameters::GufoVideoParameters,
        seed: u64,
        sha256: GufoCliBytes,
        out: GufoCliOut,
    ) {
        // SAFETY: the parameters and the hash are lent for the call.
        let (parameters, sha256) =
            unsafe { (Parameters::read(&*parameters).unwrap(), sha256.get()) };
        assert_eq!((parameters.frames, parameters.selected_frames), (22, vec![0, 11]));
        assert_eq!((seed, sha256.unwrap().len()), (7, 64));
        // SAFETY: the callback and context of this call.
        unsafe { out.text.unwrap()(out.out, GufoCliBytes::new(b"{}")) };
    }
    unsafe extern "C" fn video_generate(
        request: *const gufo_program_model::GufoCliVideoRequest,
        out: GufoCliOut,
    ) {
        // SAFETY: the request is lent for the call.
        let request = unsafe { &*request };
        // SAFETY: as above.
        let texts = unsafe { (request.output.get(), request.prompt.get(), request.model.get()) };
        assert_eq!(texts, (Some(&b"a.mp4"[..]), Some(&b"p q"[..]), Some(&b"."[..])));
        assert!(request.progress.is_none());
        assert_eq!((request.has_manifest, request.seed, request.parameters.frames), (false, 7, 22));
        // SAFETY: the callback and context of this call.
        unsafe { out.failed.unwrap()(out.out, 130, GufoCliBytes::new(b"cancelled")) };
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
        assert_eq!(unsafe { request.version.get() }.unwrap(), b"v (r)");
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
            text: &raw const crate::text::host::tests::TABLE,
            extension_config: config(),
            extension_host: extension_host(),
            model: GufoProgramModel {
                stderr_is_terminal: Some(terminal),
                list_extensions: Some(list_extensions),
                read_memory: Some(read_memory),
                measure_bandwidth: Some(measure_bandwidth),
                measure_allocation: Some(measure_allocation),
                diagnose_machine: Some(diagnose_machine),
                probe_hip: Some(probe),
                disable_extension_modules: Some(print),
                open_registry: Some(open),
                close_registry: Some(close),
                provider_options: Some(options),
                decide: Some(decide),
                catch_interrupt: Some(catch_interrupt),
                interrupted: Some(interrupted),
                flush_output: Some(print),
                transcribe: &raw const crate::transcribe::host::tests::TABLE,
                probe_speak: Some(probe_speak),
                speak_driver: Some(speak_driver),
                video_preset: Some(video_preset),
                video_reference_frames: Some(video_reference_frames),
                video_describe: Some(video_describe),
                video_generate: Some(video_generate),
                prepare_serve_process: Some(print),
                open_server: Some(serve),
                close_server: Some(close_server),
                exit_on_signal: Some(exit_on_signal),
                peers: std::ptr::null(),
            },
        }
    }

    fn call(args: &[&[u8]], host: &GufoCliHost) -> i32 {
        // SAFETY: a valid host for the call.
        unsafe { run_command_line(args, host) }
    }

    #[test]
    fn the_ledger_tells_what_is_promised_and_what_the_caches_give_back() {
        let ledger = GufoCliPeersMemory {
            outstanding_bytes: 100,
            pooled_bytes: 20,
            lendable_bytes: 7,
            lender_grant_bytes: 10,
            cached_bytes: 1000,
            ..Default::default()
        };
        assert_eq!((ledger.promised_bytes(), ledger.releasable_bytes()), (103, 1027));
        // A cache past its grant borrowed what the ledger counts already.
        let borrowed = GufoCliPeersMemory { lender_grant_bytes: 5, ..ledger };
        assert_eq!(borrowed.promised_bytes(), 100);
    }

    #[test]
    fn without_a_machine_of_its_own_a_server_reads_the_real_one() {
        unsafe extern "C" fn own(found: *mut GufoCliPeersMachine) -> bool {
            // SAFETY: the caller lends `found`.
            unsafe { (*found).total_bytes = 7 };
            true
        }
        assert_eq!(machine_of(Some(own)).unwrap().total_bytes, 7);
        let total = |machine: Option<gufo_peers::Machine>| machine.map(|found| found.total_bytes);
        assert_eq!(total(machine_of(None)), total(gufo_peers::read_machine()));
    }

    #[test]
    fn the_need_has_its_host_memory() {
        let found = GufoCliPeersMemory {
            need_bytes: 90,
            need_managed_bytes: 30,
            need_npu_bytes: 5,
            need_host_bytes: 40,
            need_error_bytes: 6,
            ..Default::default()
        };
        let need = need_of(&found).unwrap();
        assert_eq!((need.bytes, need.managed_bytes, need.npu_bytes), (90, 30, 5));
        assert_eq!((need.host_bytes, need.error_bytes), (40, Some(6)));
        assert!(need_of(&GufoCliPeersMemory::default()).is_none());
    }

    #[test]
    fn the_cgroups_are_read_at_the_root_unless_a_test_names_one() {
        assert_eq!(cgroup_root_of(b""), PathBuf::from("/"));
        assert_eq!(cgroup_root_of(b"/tmp/tree"), PathBuf::from("/tmp/tree"));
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
        assert!(!CATCHING.load(Ordering::SeqCst));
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
        missing.model.disable_extension_modules = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut missing = host();
        missing.text = std::ptr::null();
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        let mut missing = host();
        missing.model.video_generate = None;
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
