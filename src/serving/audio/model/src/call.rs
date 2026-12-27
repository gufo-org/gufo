//! Calls into the model, whose text and failures come back through one `out`.

use gufo_ffi::{guard_or, try_lossy};
use gufo_serve_host::GufoServeBytes;
use std::ffi::c_void;

pub type GufoAudioModelFailureKind = u32;

pub const REFUSED: u32 = 1;
pub const THREW: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioModelFailure {
    /// As a raw integer: the caller's value may lie outside the C enum.
    pub kind: GufoAudioModelFailureKind,
    pub message: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioModelOut {
    pub out: *mut c_void,
    pub failed: unsafe extern "C" fn(out: *mut c_void, failure: *const GufoAudioModelFailure),
    pub text: unsafe extern "C" fn(out: *mut c_void, text: GufoServeBytes),
    pub piece: unsafe extern "C" fn(out: *mut c_void, piece: GufoServeBytes) -> bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Failed(String),
    /// The runner threw an exception with this message.
    Threw(String),
    /// It raised something without a message.
    Raised,
}

impl Failure {
    /// As a C++ exception says it.
    pub fn no_memory() -> Self {
        Self::Threw("std::bad_alloc".into())
    }
}

type OnPiece<'a> = &'a mut dyn FnMut(&[u8]) -> bool;

/// What a running call gave so far.
struct Pending<'a> {
    on_piece: OnPiece<'a>,
    /// `None` when it found no memory.
    text: Option<String>,
    failure: Option<Failure>,
}

#[allow(unsafe_code)]
unsafe extern "C" fn piece(out: *mut c_void, piece: GufoServeBytes) -> bool {
    guard_or(false, || {
        // SAFETY: `out` is the `Pending` of the running call, which has no
        // other user meanwhile, and the caller lends `piece` for the call.
        let (pending, piece) = unsafe { (out.cast::<Pending>().as_mut()?, piece.get()?) };
        Some((pending.on_piece)(piece))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn text(out: *mut c_void, text: GufoServeBytes) {
    guard_or((), || {
        // SAFETY: as in `piece`.
        let (pending, text) = unsafe { (out.cast::<Pending>().as_mut()?, text.get()?) };
        pending.text = try_lossy(text).ok();
        Some(())
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn failed(out: *mut c_void, failure: *const GufoAudioModelFailure) {
    guard_or((), || {
        // SAFETY: as in `piece`, for the failure and its message.
        let (pending, kind, message) = unsafe {
            let failure = failure.as_ref()?;
            (out.cast::<Pending>().as_mut()?, failure.kind, failure.message.get()?)
        };
        let reason = |of: fn(String) -> Failure| match try_lossy(message) {
            Ok(message) => of(message),
            Err(_) => Failure::no_memory(),
        };
        pending.failure = Some(match kind {
            REFUSED => reason(Failure::Failed),
            THREW => reason(Failure::Threw),
            _ => Failure::Raised,
        });
        Some(())
    });
}

/// Runs one call of the model, with `on_piece` for what it streams, and
/// returns its text.
pub fn run(
    on_piece: OnPiece,
    call: impl FnOnce(*const GufoAudioModelOut) -> bool,
) -> Result<String, Failure> {
    let mut pending = Pending { on_piece, text: Some(String::new()), failure: None };
    let out = GufoAudioModelOut { out: (&raw mut pending).cast(), failed, text, piece };
    if call(&raw const out) {
        pending.text.ok_or_else(Failure::no_memory)
    } else {
        Err(pending.failure.unwrap_or(Failure::Raised))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sends `pieces` until the caller stops them, then fails as `kind` says
    /// or gives `result`.
    #[allow(unsafe_code)]
    fn model(
        out: *const GufoAudioModelOut,
        pieces: &[&str],
        result: &[u8],
        kind: Option<u32>,
    ) -> bool {
        // SAFETY: `run` lends a valid `out` for the call.
        let out = unsafe { *out };
        for piece in pieces {
            // SAFETY: as above.
            if !unsafe { (out.piece)(out.out, GufoServeBytes::new(piece.as_bytes())) } {
                break;
            }
        }
        let message = GufoServeBytes::new(result);
        // SAFETY: as above.
        unsafe {
            match kind {
                None => (out.text)(out.out, message),
                Some(kind) => (out.failed)(out.out, &GufoAudioModelFailure { kind, message }),
            }
        }
        kind.is_none()
    }

    #[test]
    fn pieces_arrive_until_the_session_stops_them() {
        let mut heard = Vec::new();
        let mut keep_two = |piece: &[u8]| {
            heard.push(piece.to_vec());
            heard.len() < 2
        };
        let result = run(&mut keep_two, |out| model(out, &["a", "", "c"], b"done", None));
        assert_eq!(result, Ok("done".into()));
        assert_eq!(heard, [b"a".to_vec(), Vec::new()]);
    }

    #[test]
    fn a_failure_keeps_its_kind_and_reason() {
        let end = |kind| run(&mut |_| true, |out| model(out, &[], b"why \xFF", Some(kind)));
        assert_eq!(end(REFUSED), Err(Failure::Failed("why \u{FFFD}".into())));
        assert_eq!(end(THREW), Err(Failure::Threw("why \u{FFFD}".into())));
        assert_eq!(end(3), Err(Failure::Raised));
        assert_eq!(end(77), Err(Failure::Raised));
        assert_eq!(run(&mut |_| true, |_| false), Err(Failure::Raised), "without a reason");
    }

    #[test]
    fn a_panic_in_the_session_stops_the_model() {
        let mut calls = 0;
        let mut panics = |_: &[u8]| {
            calls += 1;
            panic!("session bug")
        };
        let result = run(&mut panics, |out| model(out, &["a", "b"], b"", None));
        assert_eq!((result, calls), (Ok(String::new()), 1));
    }
}
