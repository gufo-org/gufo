#![allow(unsafe_code)]

use std::ffi::c_void;

use crate::Budget;
use crate::ffi::{
    GufoMediaUrlBytes as Bytes, GufoMediaUrlStatus as Status, gufo_media_url_is_public_address,
    gufo_media_url_read,
};

unsafe extern "C" fn keep(context: *mut c_void, bytes: Bytes) {
    // SAFETY: `call` passes a list, and the bytes are valid for the call.
    unsafe { (*context.cast::<Vec<Vec<u8>>>()).push(bytes.get().unwrap().to_vec()) }
}

/// The status, what the sink got and the bytes left.
fn call(kind: u32, url: Bytes) -> (Status, Vec<Vec<u8>>, usize) {
    let (mut got, mut budget) = (Vec::<Vec<u8>>::new(), super::budget(8));
    // SAFETY: every pointer is valid for the call; a null range is allowed.
    let status =
        unsafe { gufo_media_url_read(kind, url, &mut budget, Some(keep), (&raw mut got).cast()) };
    (status, got, budget.remaining_bytes)
}

const INTERNAL: &[u8] = b"image download failed: internal_error";

#[test]
fn each_status_comes_with_its_bytes() {
    for (kind, url) in [
        (0, "data:image/png;base64,AQID"),
        (1, "data:audio/wav;base64,AQID"),
        (2, "data:video/mp4;base64,AQID"),
        (1, "AQID"),
    ] {
        assert_eq!(call(kind, Bytes::new(url.as_bytes())), (Status::Ok, vec![vec![1, 2, 3]], 5));
    }
    let message = b"image URL must use HTTPS or a base64 data URL".to_vec();
    assert_eq!(call(0, Bytes::EMPTY), (Status::Invalid, vec![message], 8));
}

#[test]
fn caller_bugs_are_internal() {
    let internal = (Status::Internal, vec![INTERNAL.to_vec()], 8);
    assert_eq!(call(3, Bytes::new(b"AQID")), internal);
    assert_eq!(call(1, Bytes { data: std::ptr::null(), len: 1 }), internal);
    let (mut got, null) = (Vec::<Vec<u8>>::new(), std::ptr::null_mut::<Budget>());
    let context = (&raw mut got).cast();
    // SAFETY: a null budget and no sink are refused.
    unsafe {
        let status = gufo_media_url_read(0, Bytes::EMPTY, null, Some(keep), context);
        assert_eq!((status, &got[..]), (Status::Internal, &[INTERNAL.to_vec()][..]));
        let mut budget = super::budget(8);
        let status = gufo_media_url_read(0, Bytes::EMPTY, &mut budget, None, context);
        assert_eq!((status, got.len()), (Status::Internal, 1));
    }
}

#[test]
fn addresses_cross_as_bytes() {
    // SAFETY: the ranges are valid or refused.
    unsafe {
        assert!(gufo_media_url_is_public_address(Bytes::new(&[8, 8, 8, 8])));
        assert!(!gufo_media_url_is_public_address(Bytes::new(&[10, 8, 8, 8])));
        assert!(!gufo_media_url_is_public_address(Bytes { data: std::ptr::null(), len: 4 }));
    }
}
