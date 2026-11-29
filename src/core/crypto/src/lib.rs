//! Cryptographic hashes for C++. `src/core/crypto/sha256.hpp` wraps the C
//! interface in `include/gufo/crypto.h`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod sha256;

use gufo_ffi::guard;
use std::ffi::c_int;

/// The opaque C handle of an incremental SHA-256.
pub struct GufoSha256(sha256::Sha256);

const OK: c_int = 0;
const FAILED: c_int = 1;

fn boxed(state: sha256::Sha256) -> *mut GufoSha256 {
    Box::into_raw(Box::new(GufoSha256(state)))
}

/// Returns a new state, or null on failure.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_sha256_new() -> *mut GufoSha256 {
    guard(std::ptr::null_mut(), || boxed(sha256::Sha256::new()))
}

/// Returns a copy of a state, or null on failure. A copy of a finished state
/// is finished, as an OpenSSL `EVP_MD_CTX_copy_ex` copy is.
///
/// # Safety
/// `state` is null or comes from `gufo_sha256_new` or `gufo_sha256_clone`
/// and is not freed, and no other call uses it concurrently.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sha256_clone(state: *const GufoSha256) -> *mut GufoSha256 {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller upholds the contract above; `as_ref` rejects null.
        let Some(state) = (unsafe { state.as_ref() }) else {
            return std::ptr::null_mut();
        };
        boxed(state.0.clone())
    })
}

/// Hashes `len` bytes. Returns 0, or 1 when the state is null or finished.
///
/// # Safety
/// `state` is null or a live state that no other call uses concurrently.
/// `bytes` points to `len` readable bytes, or `len` is 0.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sha256_update(
    state: *mut GufoSha256,
    bytes: *const u8,
    len: usize,
) -> c_int {
    guard(FAILED, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let Some(state) = (unsafe { state.as_mut() }) else {
            return FAILED;
        };
        // SAFETY: the caller guarantees `len` readable bytes.
        let Some(bytes) = (unsafe { gufo_ffi::input(bytes, len) }) else {
            return FAILED;
        };
        match state.0.update(bytes) {
            Ok(()) => OK,
            Err(sha256::Finished) => FAILED,
        }
    })
}

/// Writes the 32-byte digest to `out` and finishes the state, which can then
/// only be cloned or freed. Returns 0, or 1 when the state is null or finished.
///
/// # Safety
/// `state` is null or a live state that no other call uses concurrently.
/// `out` points to 32 writable bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sha256_finish(state: *mut GufoSha256, out: *mut u8) -> c_int {
    guard(FAILED, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let Some(state) = (unsafe { state.as_mut() }) else {
            return FAILED;
        };
        // SAFETY: the caller guarantees 32 exclusively writable bytes.
        let Some(out) = (unsafe { gufo_ffi::output(out, 32) }) else {
            return FAILED;
        };
        match state.0.finish() {
            Ok(digest) => {
                out.copy_from_slice(&digest);
                OK
            }
            Err(sha256::Finished) => FAILED,
        }
    })
}

/// # Safety
/// `state` is null or a live state, freed once.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sha256_free(state: *mut GufoSha256) {
    guard((), || {
        if !state.is_null() {
            // SAFETY: `boxed` made `state` with `Box::into_raw`, and the caller
            // frees it once.
            drop(unsafe { Box::from_raw(state) });
        }
    });
}

#[cfg(test)]
#[allow(unsafe_code)]
mod abi_tests {
    use super::*;

    fn hex(digest: &[u8; 32]) -> String {
        digest.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn null_state_and_null_empty_input() {
        let mut out = [0u8; 32];
        // SAFETY: null is explicitly supported; the state lives until freed.
        unsafe {
            assert!(gufo_sha256_clone(std::ptr::null()).is_null());
            assert_eq!(
                gufo_sha256_update(std::ptr::null_mut(), b"a".as_ptr(), 1),
                FAILED
            );
            assert_eq!(
                gufo_sha256_finish(std::ptr::null_mut(), out.as_mut_ptr()),
                FAILED
            );
            gufo_sha256_free(std::ptr::null_mut());

            let state = gufo_sha256_new();
            assert!(!state.is_null());
            assert_eq!(gufo_sha256_update(state, std::ptr::null(), 0), OK);
            assert_eq!(gufo_sha256_update(state, std::ptr::null(), 1), FAILED);
            assert_eq!(gufo_sha256_finish(state, std::ptr::null_mut()), FAILED);
            assert_eq!(gufo_sha256_update(state, b"abc".as_ptr(), 3), OK);
            assert_eq!(gufo_sha256_finish(state, out.as_mut_ptr()), OK);
            gufo_sha256_free(state);
        }
        assert_eq!(hex(&out), ABC);
    }

    #[test]
    fn finished_state_rejects_update_and_finish() {
        let mut out = [0u8; 32];
        // SAFETY: the state lives until it is freed at the end.
        unsafe {
            let state = gufo_sha256_new();
            assert_eq!(gufo_sha256_update(state, b"abc".as_ptr(), 3), OK);
            assert_eq!(gufo_sha256_finish(state, out.as_mut_ptr()), OK);
            assert_eq!(hex(&out), ABC);
            let mut again = [7u8; 32];
            assert_eq!(gufo_sha256_update(state, b"a".as_ptr(), 1), FAILED);
            assert_eq!(gufo_sha256_finish(state, again.as_mut_ptr()), FAILED);
            assert_eq!(again, [7u8; 32]);
            let copy = gufo_sha256_clone(state);
            assert!(!copy.is_null());
            assert_eq!(gufo_sha256_finish(copy, again.as_mut_ptr()), FAILED);
            assert_eq!(again, [7u8; 32]);
            gufo_sha256_free(copy);
            gufo_sha256_free(state);
        }
    }

    #[test]
    fn clone_continues_independently() {
        let (mut prefix, mut full) = ([0u8; 32], [0u8; 32]);
        // SAFETY: both states live until they are freed at the end.
        unsafe {
            let state = gufo_sha256_new();
            assert_eq!(gufo_sha256_update(state, b"ab".as_ptr(), 2), OK);
            let copy = gufo_sha256_clone(state);
            assert!(!copy.is_null());
            assert_eq!(gufo_sha256_update(state, b"c".as_ptr(), 1), OK);
            assert_eq!(gufo_sha256_finish(copy, prefix.as_mut_ptr()), OK);
            assert_eq!(gufo_sha256_finish(state, full.as_mut_ptr()), OK);
            gufo_sha256_free(copy);
            gufo_sha256_free(state);
        }
        assert_eq!(
            hex(&prefix),
            "fb8e20fc2e4c3f248c60c39bd652f3c1347298bb977b8b4d5903b85055620603"
        );
        assert_eq!(hex(&full), ABC);
    }
}
