use crate::decide::GufoCliDecideFn;
use crate::extensions::GufoCliListExtensionsFn;
use crate::machine::GufoCliAllocationFn;
use crate::machine::GufoCliBandwidthFn;
use crate::machine::GufoCliHipProbeFn;
use crate::machine::GufoCliMachineFn;
use crate::machine::GufoCliReadMemoryFn;
use crate::peers::GufoCliPeersHost;
use crate::registry::GufoCliCloseRegistryFn;
use crate::registry::GufoCliExitOnSignalFn;
use crate::registry::GufoCliOpenRegistryFn;
use crate::registry::GufoCliPrintFn;
use crate::registry::GufoCliProviderOptionsFn;
use crate::registry::GufoCliStderrIsTerminalFn;
use crate::serve::GufoCliCloseServerFn;
use crate::serve::GufoCliOpenServerFn;
use crate::speak::GufoCliSpeakDriverFn;
use crate::speak::GufoCliSpeakProbeFn;
use crate::transcribe::GufoCliTranscribeHost;
use crate::video::GufoCliVideoDescribeFn;
use crate::video::GufoCliVideoGenerateFn;
use crate::video::GufoCliVideoPresetFn;
use crate::video::GufoCliVideoReferenceFramesFn;

/// The table of `gufo/program_model.h`.
#[repr(C)]
pub struct GufoProgramModel {
    pub list_extensions: GufoCliListExtensionsFn,
    pub disable_extension_modules: GufoCliPrintFn,
    pub open_registry: GufoCliOpenRegistryFn,
    pub close_registry: GufoCliCloseRegistryFn,
    pub provider_options: GufoCliProviderOptionsFn,
    pub transcribe: *const GufoCliTranscribeHost,
    pub video_preset: GufoCliVideoPresetFn,
    pub video_reference_frames: GufoCliVideoReferenceFramesFn,
    pub video_describe: GufoCliVideoDescribeFn,
    pub video_generate: GufoCliVideoGenerateFn,
    pub prepare_serve_process: GufoCliPrintFn,
    pub open_server: GufoCliOpenServerFn,
    pub close_server: GufoCliCloseServerFn,
    pub exit_on_signal: GufoCliExitOnSignalFn,
    pub stderr_is_terminal: GufoCliStderrIsTerminalFn,
    pub probe_hip: GufoCliHipProbeFn,
    pub decide: GufoCliDecideFn,
    pub catch_interrupt: Option<unsafe extern "C" fn(on: bool)>,
    pub interrupted: Option<unsafe extern "C" fn() -> bool>,
    pub flush_output: Option<unsafe extern "C" fn()>,
    pub probe_speak: GufoCliSpeakProbeFn,
    pub speak_driver: GufoCliSpeakDriverFn,
    pub read_memory: GufoCliReadMemoryFn,
    pub measure_bandwidth: GufoCliBandwidthFn,
    pub measure_allocation: GufoCliAllocationFn,
    pub diagnose_machine: GufoCliMachineFn,
    pub peers: *const GufoCliPeersHost,
}
