//! Memory whose size a request decides. A refused allocation raises
//! `std::bad_alloc`, which the client gets as a 500, as in C++; Rust's own
//! growth would end the server.

use crate::host::Raised;
use std::fmt::{Display, Write as _};

/// libstdc++'s `std::bad_alloc::what()`.
pub fn no_memory() -> Raised {
    Raised(b"std::bad_alloc".to_vec())
}

pub fn copy(bytes: &[u8]) -> Result<Vec<u8>, Raised> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| no_memory())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

pub fn add<T>(list: &mut Vec<T>, item: T) -> Result<(), Raised> {
    list.try_reserve(1).map_err(|_| no_memory())?;
    list.push(item);
    Ok(())
}

struct Text(Vec<u8>);

impl std::fmt::Write for Text {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.0.try_reserve(text.len()).map_err(|_| std::fmt::Error)?;
        self.0.extend_from_slice(text.as_bytes());
        Ok(())
    }
}

/// `value`'s text, which may repeat a part of the request.
pub fn text(value: impl Display) -> Result<Vec<u8>, Raised> {
    let mut out = Text(Vec::new());
    write!(out, "{value}").map_err(|_| no_memory())?;
    Ok(out.0)
}
