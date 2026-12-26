//! What a host call that can fail gives: a text, or a status and a message.

use gufo_program_model::{GufoCliBytes, GufoCliOut};
use std::ffi::c_void;

/// What a call gave so far.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Given {
    pub text: Option<Vec<u8>>,
    pub failure: Option<(i32, Vec<u8>)>,
}

impl Given {
    /// The C form, which the call uses while `self` is not touched.
    pub fn out(&mut self) -> GufoCliOut {
        GufoCliOut {
            out: std::ptr::from_mut(self).cast(),
            failed: Some(receive_failure),
            text: Some(receive_text),
        }
    }
}

/// # Safety
/// `out` is the `Given` the call was lent, and the range is readable.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_failure(out: *mut c_void, status: i32, message: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (given, message) = unsafe { (&mut *out.cast::<Given>(), message.get()) };
    given.failure = Some((status, message.unwrap_or_default().to_vec()));
}

/// # Safety
/// `out` is the `Given` the call was lent, and the range is readable.
#[allow(unsafe_code)]
unsafe extern "C" fn receive_text(out: *mut c_void, text: GufoCliBytes) {
    // SAFETY: as the caller guarantees.
    let (given, text) = unsafe { (&mut *out.cast::<Given>(), text.get()) };
    given.text = Some(text.unwrap_or_default().to_vec());
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_text_or_the_failure() {
        let mut given = Given::default();
        let out = given.out();
        // SAFETY: `out` lends `given`; the ranges are static.
        unsafe { out.text.unwrap()(out.out, GufoCliBytes::new(b"heard")) };
        assert_eq!(given, Given { text: Some(b"heard".to_vec()), failure: None });

        let mut given = Given::default();
        let out = given.out();
        // SAFETY: as above.
        unsafe { out.failed.unwrap()(out.out, 2, GufoCliBytes::new(b"refused")) };
        assert_eq!(given, Given { text: None, failure: Some((2, b"refused".to_vec())) });
    }
}
