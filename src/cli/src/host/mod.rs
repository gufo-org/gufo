//! The C interface to the host program: its callbacks, and the C runtime's
//! streams and error texts.

pub(crate) mod abi;
pub(crate) mod crt;
#[allow(dead_code)]
pub(crate) mod out;
pub(crate) mod parse_abi;
