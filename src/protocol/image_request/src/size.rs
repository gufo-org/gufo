//! Canvas sizes: the OpenAI `size` text, and the 32-pixel grid both APIs fit
//! an image's canvas to. `nearbyint` rounds ties to even.

use crate::{Outcome, bad_request};

/// `std::from_chars` of an `int` that must use all of `text`: an optional
/// `-`, then digits, in range.
fn side(text: &[u8]) -> Option<i32> {
    let digits = text.strip_prefix(b"-").unwrap_or(text);
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    // Digits after an optional `-`, which `str::parse` reads as `from_chars`.
    std::str::from_utf8(text).ok()?.parse().ok()
}

/// `WIDTHxHEIGHT`, split at the first `x`; sides below 1 are left to
/// `gufo-image-service`'s `check`.
pub fn parse(size: &[u8]) -> Outcome<(i32, i32)> {
    let Some(separator) = size.iter().position(|&byte| byte == b'x') else {
        return bad_request("size must be WIDTHxHEIGHT or auto");
    };
    match (side(&size[..separator]), side(&size[separator + 1..])) {
        (Some(width), Some(height)) => Ok((width, height)),
        _ => bad_request("invalid image size"),
    }
}

/// `static_cast<int>(std::nearbyint(value))`.
fn nearest(value: f64) -> i32 {
    value.round_ties_even() as i32
}

/// The OpenAI start image's side on the grid, at least 32.
pub fn grid(side: i32) -> i32 {
    nearest(f64::from(side) / 32.0).saturating_mul(32).max(32)
}

/// About a megapixel at the ratio of the last reference image.
pub fn reference(width: i32, height: i32) -> (i32, i32) {
    let ratio = f64::from(width) / f64::from(height);
    let w = (1024.0 * 1024.0 * ratio).sqrt();
    (nearest(w / 32.0).saturating_mul(32), nearest(w / ratio / 32.0).saturating_mul(32))
}

/// sdapi `InitCanvas`: the init image's canvas on the grid, scaled down to
/// fit the 4096-pixel side and 4.5-megapixel limits.
pub fn init_canvas(width: i32, height: i32) -> (i32, i32) {
    const MAX_PIXELS: f64 = 4718592.0;
    const MAX_SIDE: f64 = 4096.0;
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = 1f64.min((MAX_PIXELS / w / h).sqrt()).min(MAX_SIDE / w).min(MAX_SIDE / h);
    let fit = |side: f64, round: fn(f64) -> f64| 32 * (round(side * scale / 32.0) as i32).max(1);
    let (w2, h2) = (fit(w, f64::round_ties_even), fit(h, f64::round_ties_even));
    if f64::from(w2) > MAX_SIDE
        || f64::from(h2) > MAX_SIDE
        || f64::from(w2) * f64::from(h2) > MAX_PIXELS
    {
        return (fit(w, f64::floor), fit(h, f64::floor));
    }
    (w2, h2)
}

/// sdapi: the missing side for one given `side`, keeping the init image's
/// `from`:`to` aspect ratio.
pub fn other(side: i32, from: i32, to: i32) -> i32 {
    nearest(f64::from(side) * f64::from(to) / f64::from(from) / 32.0).saturating_mul(32).max(32)
}
