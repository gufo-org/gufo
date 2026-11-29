//! `gufo extension` and `gufo model`: installs, updates, removes and lists
//! extension modules and model weights, with the checks, check order and
//! messages of the C++ commands they replace
//! (src/cli/extension/{extension,store,registry}.cpp at gufo-org/gufo#1513,
//! src/cli/model/{catalog,source,store,model}.cpp at gufo-org/gufo#1516).
//! The registry metadata, module loading, SHA-256, the HTTPS and Hugging
//! Face transfers, the model sources and console output stay C++ and run
//! through the host; see include/gufo/extension_manager.h.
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
mod model;
mod sdk;
mod source;
mod store;
mod version;

pub use abi::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionInstalled,
    GufoExtensionListing, GufoExtensionRelease, GufoExtensionStatus, GufoModelItem,
    gufo_extension_registry_list, gufo_extension_run, gufo_extension_store_read,
    gufo_model_resolve_arguments, gufo_model_run,
};
