//! `gufo extension` and `gufo model`: installs, updates, removes and lists
//! extension modules and model weights, with the checks, check order and
//! messages of the C++ commands they replace
//! (src/cli/extension/{extension,store,registry}.cpp at gufo-org/gufo#1513,
//! src/cli/model/{catalog,source,store,model}.cpp at gufo-org/gufo#1516).
//! The registry metadata, SHA-256 and the HTTPS and Hugging Face transfers
//! run here (`transfer`); console output, the platform facilities, module
//! loading and the model sources stay C++ and run through the host; see
//! include/gufo/extension_manager.h. `gufo-cli` runs the commands.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod build;
mod cli;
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
mod transfer;
mod version;

pub use abi::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionInstalled,
    GufoExtensionStatus, GufoModelItem, extension_run, gufo_extension_store_read, gufo_model_fetch,
    gufo_model_hub_endpoint, gufo_model_hub_escape, gufo_model_hub_get, model_ensure,
    model_resolve_arguments, model_run,
};
pub use command::command as extension_command;
pub use model::command as model_command;
pub use model::{ComponentPath, DRAFT_OPTIONS, Found, MissingModel};
