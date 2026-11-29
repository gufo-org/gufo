#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod frames;
mod handshake;
mod sha1;

use gufo_ffi::guard;
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;

pub use frames::{Event, Reader};
pub use handshake::{ACCEPT_LEN, accept_key};

/// The frame reader of one connection.
pub struct GufoWsReader(Reader);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoWsEventKind {
    End = 0,
    Message = 1,
    Ping = 2,
    Close = 3,
    Error = 4,
    Internal = 5,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoWsEvent {
    pub kind: GufoWsEventKind,
    /// The close code of an `Error`.
    pub code: u16,
    /// The text of a `Message`, or the payload of a `Ping` or `Close`;
    /// valid until the next call with the same reader.
    pub data: *const u8,
    pub len: usize,
}

/// Fills `len` bytes at `data` and returns nonzero, or returns 0 once the
/// connection is over.
pub type GufoWsReadFn =
    unsafe extern "C" fn(context: *mut c_void, data: *mut u8, len: usize) -> c_int;

/// A reader for messages of at most `max_message` bytes, or null if it could
/// not be allocated.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_ws_reader_new(max_message: usize) -> *mut GufoWsReader {
    guard(std::ptr::null_mut(), || {
        try_box(GufoWsReader(Reader::new(max_message)))
    })
}

/// Moves `value` to the heap like `Box::new`, but returns null when memory
/// runs out instead of aborting the process.
fn try_box<T>(value: T) -> *mut T {
    let mut slot = Vec::new();
    if slot.try_reserve_exact(1).is_err() {
        return std::ptr::null_mut();
    }
    slot.push(value);
    // One element fills the reserved capacity, so no reallocation happens,
    // and `[T; 1]` has the layout of `T`: `Box::<T>::from_raw` frees it.
    Box::<[T; 1]>::try_from(slot.into_boxed_slice())
        .map_or(std::ptr::null_mut(), |boxed| Box::into_raw(boxed).cast())
}

/// # Safety
/// `reader` is null or comes from `gufo_ws_reader_new` and is not used
/// afterwards.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ws_reader_free(reader: *mut GufoWsReader) {
    guard((), || {
        if !reader.is_null() {
            // SAFETY: the caller passes a reader from `gufo_ws_reader_new` once,
            // allocated by the global allocator with the layout of the reader.
            drop(unsafe { Box::from_raw(reader) });
        }
    });
}

/// Reads the next event through `read` into `*event`. Pongs are skipped and
/// fragments joined. After `Close`, `Error`, `End` or `Internal`, the
/// connection is over.
///
/// # Safety
/// `reader` comes from `gufo_ws_reader_new`; `event` points to a writable
/// value. `read` may be called with `context` from this thread until this
/// function returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ws_reader_next(
    reader: *mut GufoWsReader,
    read: Option<GufoWsReadFn>,
    context: *mut c_void,
    event: *mut GufoWsEvent,
) {
    // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
    let Some(event) = (unsafe { event.as_mut() }) else {
        return;
    };
    *event = GufoWsEvent {
        kind: GufoWsEventKind::Internal,
        code: 0,
        data: std::ptr::null(),
        len: 0,
    };
    // SAFETY: the caller passes a live reader; `as_mut` rejects null.
    let (Some(reader), Some(read)) = (unsafe { reader.as_mut() }, read) else {
        return;
    };
    let next = guard(*event, || {
        // SAFETY: the caller allows calling `read` with `context` here, and
        // the buffer is writable for its length.
        let mut read =
            |buffer: &mut [u8]| unsafe { read(context, buffer.as_mut_ptr(), buffer.len()) } != 0;
        let (kind, code, bytes): (_, _, &[u8]) = match reader.0.next(&mut read) {
            Event::End => (GufoWsEventKind::End, 0, &[]),
            Event::Message(bytes) => (GufoWsEventKind::Message, 0, bytes),
            Event::Ping(bytes) => (GufoWsEventKind::Ping, 0, bytes),
            Event::Close(bytes) => (GufoWsEventKind::Close, 0, bytes),
            Event::Error(code) => (GufoWsEventKind::Error, code, &[]),
        };
        GufoWsEvent {
            kind,
            code,
            data: bytes.as_ptr(),
            len: bytes.len(),
        }
    });
    *event = next;
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoWsAcceptStatus {
    Ok = 0,
    Internal = 1,
}

/// Writes the `Sec-WebSocket-Accept` value for the `key_len`-byte
/// `Sec-WebSocket-Key` at `key` into `out`, which holds `out_len ==
/// ACCEPT_LEN` bytes. The key is not validated.
///
/// # Safety
/// `key` points to `key_len` readable bytes, or `key_len` is 0. `out` points
/// to `out_len` writable bytes that do not overlap them, or `out_len` is 0.
/// The output can be uninitialized. On success, every output byte is written.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ws_accept_key(
    key: *const u8,
    key_len: usize,
    out: *mut u8,
    out_len: usize,
) -> GufoWsAcceptStatus {
    guard(GufoWsAcceptStatus::Internal, || {
        if out_len != ACCEPT_LEN {
            return GufoWsAcceptStatus::Internal;
        }
        // SAFETY: the caller guarantees `key_len` readable bytes.
        let Some(key) = (unsafe { gufo_ffi::input(key, key_len) }) else {
            return GufoWsAcceptStatus::Internal;
        };
        // SAFETY: the caller guarantees writable bytes apart from `key`.
        // MaybeUninit<u8> has the same layout and accepts uninitialized bytes.
        let Some(out) = (unsafe { gufo_ffi::output(out.cast::<MaybeUninit<u8>>(), out_len) })
        else {
            return GufoWsAcceptStatus::Internal;
        };
        for (slot, byte) in out.iter_mut().zip(accept_key(key)) {
            slot.write(byte);
        }
        GufoWsAcceptStatus::Ok
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::{ACCEPT_LEN, GufoWsAcceptStatus, gufo_ws_accept_key};

    fn call(key: Option<&[u8]>, key_len: usize, out_len: usize) -> (GufoWsAcceptStatus, Vec<u8>) {
        let mut out = vec![0u8; out_len];
        let key = key.map_or(std::ptr::null(), <[u8]>::as_ptr);
        // SAFETY: `key` is null or holds `key_len` bytes, and `out` holds
        // `out_len` writable bytes.
        let status = unsafe { gufo_ws_accept_key(key, key_len, out.as_mut_ptr(), out_len) };
        (status, out)
    }

    #[test]
    fn writes_the_accept_value() {
        let key = b"dGhlIHNhbXBsZSBub25jZQ==";
        let (status, out) = call(Some(key), key.len(), ACCEPT_LEN);
        assert_eq!(status, GufoWsAcceptStatus::Ok);
        assert_eq!(out, b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }

    #[test]
    fn accepts_a_null_empty_key() {
        let (status, out) = call(None, 0, ACCEPT_LEN);
        assert_eq!(status, GufoWsAcceptStatus::Ok);
        assert_eq!(out, b"Kfh9QIsMVZcl6xEPYxPHzW8SZ8w=");
    }

    #[test]
    fn rejects_caller_bugs() {
        let key = b"dGhlIHNhbXBsZSBub25jZQ==";
        assert_eq!(call(None, 24, ACCEPT_LEN).0, GufoWsAcceptStatus::Internal);
        for out_len in [0, 27, 29] {
            assert_eq!(
                call(Some(key), key.len(), out_len).0,
                GufoWsAcceptStatus::Internal
            );
        }
        // SAFETY: `key` holds `key.len()` bytes; `out` is null.
        let status = unsafe {
            gufo_ws_accept_key(key.as_ptr(), key.len(), std::ptr::null_mut(), ACCEPT_LEN)
        };
        assert_eq!(status, GufoWsAcceptStatus::Internal);
    }
}
