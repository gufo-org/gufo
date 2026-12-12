//! What the command knows about the gufo running it (`GufoExtensionConfig`).

use std::path::PathBuf;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Config {
    /// `HostBuildId()`.
    pub build_id: String,
    /// `ext::RuntimeApiVersion()`.
    pub api_version: String,
    /// `platform::HostOsName()`.
    pub os_name: String,
    /// `platform::ModuleFileSuffix()`.
    pub module_suffix: String,
    /// `platform::UserDataDirectory()`; `None` when unknown.
    pub user_data_directory: Option<PathBuf>,
    /// `BuiltinModelCatalog()`: the built-in extensions' models and locks.
    pub builtin_models: Vec<u8>,
    /// `platform::UserCacheDirectory()`; `None` when unknown.
    pub user_cache_directory: Option<PathBuf>,
}

impl Config {
    /// The platform name registry releases list: `HostOsName()` in lower case.
    pub fn platform(&self) -> String {
        self.os_name.to_ascii_lowercase()
    }
}
