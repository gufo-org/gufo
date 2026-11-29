//! `gufo extension`: installs, updates, removes and lists extension modules,
//! with the checks, check order and messages of the C++ command it replaces
//! (src/cli/extension/{extension,store,registry}.cpp at gufo-org/gufo#1513).
//! The extension registry, module loading, SHA-256, the HTTPS transport and
//! console output stay C++ and run through the host; see
//! include/gufo/extension_manager.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod build;
mod command;
mod config;
mod digest;
mod error;
mod fetch;
mod fields;
mod fs;
mod host;
mod index;
mod sdk;
mod source;
mod store;
mod version;

pub use abi::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionInstalled,
    GufoExtensionListing, GufoExtensionRelease, GufoExtensionStatus, gufo_extension_registry_list,
    gufo_extension_run, gufo_extension_store_read,
};
