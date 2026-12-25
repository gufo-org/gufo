//! No bus on this system: a server runs alone, as without this crate.

use crate::{Config, State};

pub struct Running;

pub fn prepare(_: Config) -> Running {
    Running
}

pub fn start(_: &[u8]) {}

pub fn set_state(_: State) {}
