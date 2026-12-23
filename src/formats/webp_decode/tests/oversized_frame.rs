//! The frame of an extended file cannot exceed the canvas the caller checked
//! against its pixel limit.

use gufo_ffi::testing::{BIG, OneBigBlock, armed};
use gufo_webp_decode::{
    GufoWebpDimensions, GufoWebpStatus, gufo_webp_close, gufo_webp_decode_rgb8, gufo_webp_open,
};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

/// A 1x1 VP8X canvas around a VP8 frame header that claims 16383x16383.
const FILE: &[u8] = b"RIFF\x28\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0\0\0\0\0\0\0\
    VP8 \x0a\0\0\0\x10\0\0\x9d\x01\x2a\xff\x3f\xff\x3f";

#[test]
fn rejects_a_frame_larger_than_the_canvas_before_allocating_it() {
    let status = armed(|| {
        // Takes the one big block the allocator allows, so allocating the
        // claimed frame aborts the test.
        let held = vec![0u8; BIG];
        let mut decoder = std::ptr::null_mut();
        let mut size = GufoWebpDimensions { width: 0, height: 0 };
        let mut rgb = [0u8; 3];
        // SAFETY: the pointers cover live buffers for the lengths passed, and
        // the decoder is closed once.
        let status = unsafe {
            assert!(matches!(
                gufo_webp_open(FILE.as_ptr(), FILE.len(), &mut decoder, &mut size),
                GufoWebpStatus::Ok
            ));
            assert_eq!((size.width, size.height), (1, 1));
            let status = gufo_webp_decode_rgb8(decoder, rgb.as_mut_ptr(), rgb.len());
            gufo_webp_close(decoder);
            status
        };
        std::hint::black_box(&held);
        status
    });
    assert!(matches!(status, GufoWebpStatus::Invalid));
}
