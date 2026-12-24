//! Calls into the model runner from a socket session, whose text, audio and
//! failures come back through a sink.

use gufo_ffi::{guard_or, try_lossy};
use gufo_serve_host::GufoServeBytes;
use std::ffi::c_void;
use std::thread::Builder;

/// A thread that runs the model. It gets the stack of a C++ thread, which is
/// four times the default of a Rust one.
pub(crate) fn model_thread() -> Builder {
    Builder::new().stack_size(8 << 20)
}

/// How a callback ended, as a raw integer: the caller's value may lie outside
/// the C enum.
pub type GufoAudioCall = u32;

pub(crate) const CALL_OK: u32 = 0;
pub(crate) const CALL_FAILED: u32 = 1;
pub(crate) const CALL_THREW: u32 = 2;
pub(crate) const CALL_RAISED: u32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioSink {
    pub call: *mut c_void,
    pub on_piece: unsafe extern "C" fn(call: *mut c_void, piece: GufoServeBytes) -> bool,
    pub on_result: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Failed(String),
    /// The runner threw an exception with this message.
    Threw(String),
    /// It raised something without a message.
    Raised,
}

type OnPiece<'a> = &'a mut dyn FnMut(&[u8]) -> bool;

/// What a running callback's sink writes to.
struct Pending<'a> {
    on_piece: OnPiece<'a>,
    /// `None` when it found no memory.
    result: Option<String>,
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_piece(call: *mut c_void, piece: GufoServeBytes) -> bool {
    guard_or(false, || {
        // SAFETY: `call` is the `Pending` of the running callback, which has
        // no other user meanwhile, and the caller lends `piece` for the call.
        let (pending, piece) = unsafe { (call.cast::<Pending>().as_mut()?, piece.get()?) };
        Some((pending.on_piece)(piece))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_result(call: *mut c_void, text: GufoServeBytes) {
    guard_or((), || {
        // SAFETY: as in `on_piece`.
        let (pending, text) = unsafe { (call.cast::<Pending>().as_mut()?, text.get()?) };
        pending.result = try_lossy(text).ok();
        Some(())
    });
}

/// Runs one callback, with `pieces` for what it streams, and returns its
/// result.
pub(crate) fn run(
    pieces: OnPiece,
    call: impl FnOnce(*const GufoAudioSink) -> GufoAudioCall,
) -> Result<String, Failure> {
    let mut pending = Pending { on_piece: pieces, result: Some(String::new()) };
    let sink = GufoAudioSink { call: (&raw mut pending).cast(), on_piece, on_result };
    let ended = call(&raw const sink);
    let Some(result) = pending.result else {
        return Err(Failure::Threw("std::bad_alloc".into()));
    };
    match ended {
        CALL_OK => Ok(result),
        CALL_FAILED => Err(Failure::Failed(result)),
        CALL_THREW => Err(Failure::Threw(result)),
        _ => Err(Failure::Raised),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sends `pieces` until the sink stops them, then `result`.
    #[allow(unsafe_code)]
    fn runner(
        sink: *const GufoAudioSink,
        pieces: &[&str],
        result: &[u8],
        code: GufoAudioCall,
    ) -> GufoAudioCall {
        // SAFETY: `run` lends a valid sink for the call.
        let sink = unsafe { *sink };
        for piece in pieces {
            // SAFETY: as above.
            if !unsafe { (sink.on_piece)(sink.call, GufoServeBytes::new(piece.as_bytes())) } {
                break;
            }
        }
        // SAFETY: as above.
        unsafe { (sink.on_result)(sink.call, GufoServeBytes::new(result)) };
        code
    }

    #[test]
    fn pieces_arrive_until_the_session_stops_them() {
        let mut heard = Vec::new();
        let mut keep_two = |piece: &[u8]| {
            heard.push(piece.to_vec());
            heard.len() < 2
        };
        let result = run(&mut keep_two, |sink| runner(sink, &["a", "", "c"], b"done", CALL_OK));
        assert_eq!(result, Ok("done".into()));
        assert_eq!(heard, [b"a".to_vec(), Vec::new()]);
    }

    #[test]
    fn a_failure_keeps_its_kind_and_reason() {
        let end = |code| run(&mut |_| true, |sink| runner(sink, &[], b"why \xFF", code));
        assert_eq!(end(CALL_FAILED), Err(Failure::Failed("why \u{FFFD}".into())));
        assert_eq!(end(CALL_THREW), Err(Failure::Threw("why \u{FFFD}".into())));
        assert_eq!(end(3), Err(Failure::Raised));
        assert_eq!(end(77), Err(Failure::Raised));
    }

    #[test]
    fn a_panic_in_the_session_stops_the_runner() {
        let mut calls = 0;
        let mut panics = |_: &[u8]| {
            calls += 1;
            panic!("session bug")
        };
        let result = run(&mut panics, |sink| runner(sink, &["a", "b"], b"", CALL_OK));
        assert_eq!((result, calls), (Ok(String::new()), 1));
    }
}
