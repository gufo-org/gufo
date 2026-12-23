#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decode;

use gufo_ffi::guard_or;

use decode::Error;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum GufoWebpStatus {
    Ok = 0,
    Invalid = 1,
    Internal = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoWebpDimensions {
    pub width: u32,
    pub height: u32,
}

fn status(result: Result<(), Error>) -> GufoWebpStatus {
    match result {
        Ok(()) => GufoWebpStatus::Ok,
        Err(Error::Invalid) => GufoWebpStatus::Invalid,
        Err(Error::Internal) => GufoWebpStatus::Internal,
    }
}

/// Opaque to C. Holds a WebP opened by `gufo_webp_open` until it is decoded.
pub struct GufoWebpDecoder {
    webp: Option<decode::Webp<'static>>,
}

/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0, and they stay
/// readable and unchanged until the decoder stored in `decoder` is closed.
/// `decoder` and `out` point to writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_webp_open(
    bytes: *const u8,
    len: usize,
    decoder: *mut *mut GufoWebpDecoder,
    out: *mut GufoWebpDimensions,
) -> GufoWebpStatus {
    guard_or(GufoWebpStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects nulls.
        let (Some(decoder), Some(out)) = (unsafe { decoder.as_mut() }, unsafe { out.as_mut() })
        else {
            return None;
        };
        *decoder = std::ptr::null_mut();
        // SAFETY: the caller keeps the bytes readable and unchanged until the
        // decoder that borrows them is closed, so `'static` never outlives them.
        let bytes = unsafe { gufo_ffi::input(bytes, len) }?;
        let result = decode::open(bytes).and_then(|webp| {
            let (width, height) = webp.size();
            let handle = gufo_ffi::try_box(GufoWebpDecoder { webp: Some(webp) });
            if handle.is_null() {
                return Err(Error::Internal);
            }
            *out = GufoWebpDimensions { width, height };
            *decoder = handle;
            Ok(())
        });
        Some(status(result))
    })
}

/// # Safety
/// `decoder` comes from `gufo_webp_open` and is not closed. `rgb` points to
/// `rgb_len` writable bytes, or `rgb_len` is 0, and does not overlap the WebP
/// bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_webp_decode_rgb8(
    decoder: *mut GufoWebpDecoder,
    rgb: *mut u8,
    rgb_len: usize,
) -> GufoWebpStatus {
    guard_or(GufoWebpStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let decoder = unsafe { decoder.as_mut() }?;
        // A decoder decodes once.
        let webp = decoder.webp.take()?;
        // SAFETY: the caller supplies an exclusive writable output buffer.
        let rgb = unsafe { gufo_ffi::output(rgb, rgb_len) }?;
        Some(status(webp.decode_rgb8(rgb)))
    })
}

gufo_ffi::export_free! {
    /// Frees a handle; null is a no-op.
    /// `handle` comes from `gufo_webp_open`.
    gufo_webp_close(GufoWebpDecoder)
}
