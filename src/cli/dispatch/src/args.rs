//! Turns command-line bytes into the `OsString` arguments Rust commands take.
//! The C++ `main` passes `argv` unchanged on POSIX and converted from the ANSI
//! code page to UTF-8 on Windows, which this reads as UTF-8 (invalid
//! sequences, which that conversion does not produce, are replaced).

use std::ffi::OsString;

#[cfg(unix)]
pub(crate) fn os_string(bytes: &[u8]) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(bytes.to_vec())
}

#[cfg(not(unix))]
pub(crate) fn os_string(bytes: &[u8]) -> OsString {
    OsString::from(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_utf8_arguments() {
        assert_eq!(os_string("--base-url=http://h:1/v1".as_bytes()), "--base-url=http://h:1/v1");
        assert_eq!(os_string("caffè".as_bytes()), "caffè");
    }
}
