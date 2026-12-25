//! No bus on this system: a server runs alone, as without this crate.

use crate::{Config, Peer, State};

pub struct Running;

pub fn prepare(_: Config) -> Running {
    Running
}

pub fn start(_: &[u8]) {}

pub fn need_announced() {}

pub fn set_state(_: State) {}

/// `None`: this system has no bus.
pub fn list() -> Option<Result<Vec<Peer>, String>> {
    None
}
