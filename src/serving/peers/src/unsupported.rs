//! No bus on this system: a server runs alone, as without this crate.

use crate::{Config, Need, Peer, State};
use std::path::Path;

pub struct Running;

pub fn prepare(_: Config) -> Running {
    Running
}

pub fn start(_: &[u8]) {}

pub fn need_announced(_: Option<Need>) {}

pub fn set_state(_: State) {}

/// `None`: this system has no bus.
pub fn list(_: &Path) -> Option<Result<Vec<Peer>, String>> {
    None
}
