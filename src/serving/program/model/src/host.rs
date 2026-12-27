//! The table a program gives the commands.

use gufo_extension_manager::{GufoExtensionConfig, GufoExtensionHost};

use crate::{GufoCliBytes, GufoCliTextHost, GufoProgramModel};

/// What the commands need from the program; see gufo/cli.h.
#[repr(C)]
pub struct GufoCliHost {
    pub release_version: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub eval_source_data: GufoCliBytes,
    pub eval_installed_data: GufoCliBytes,
    pub text: *const GufoCliTextHost,
    pub extension_config: *const GufoExtensionConfig,
    pub extension_host: *const GufoExtensionHost,
    pub model: GufoProgramModel,
}
