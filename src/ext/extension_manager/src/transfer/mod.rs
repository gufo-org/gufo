//! The network and Git work of the commands, which C++ ran through host
//! callbacks before (src/cli/model/download.cpp, src/cli/extension/host.cpp
//! and registry.cpp at gufo-org/gufo#1580): the extension registry download,
//! the registry metadata, the Hugging Face API and file reads, the ranged
//! model download and SHA-256.

pub mod download;
pub mod hub;
pub mod metadata;
pub mod registry;
mod sha256;
#[cfg(test)]
mod tests;

pub use sha256::Hashers;
