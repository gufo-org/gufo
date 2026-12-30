//! Encodes RGBA8 pixels as an sRGB PNG: no interlacing, adaptive filtering,
//! and fast deflate on several threads, so that encoding does not hold up the
//! response.

use std::sync::{Mutex, PoisonError};
use std::thread;

use flate2::{Compress, Compression, FlushCompress, Status};
use png::{BitDepth, ColorType, Encoder, SrgbRenderingIntent, chunk};
use simd_adler32::Adler32;

use crate::decode::{Error, MAX_DIMENSION};

/// miniz level 2. Its level 1 trades more size for speed than zlib's level 1,
/// which libpng used here; level 2 produced smaller files than that, faster.
const DEFLATE_LEVEL: u32 = 2;

/// Pixel bytes that a thread filters and deflates at a time. They do not
/// depend on the number of threads, and so neither does the PNG.
const BAND_BYTES: usize = 256 << 10;

/// Starts a zlib stream of fast deflate with a window of 32 KiB.
const ZLIB_HEADER: [u8; 2] = [0x78, 0x5e];

const PIXEL_BYTES: usize = 4;

/// Whole rows of the image: their part of the deflate stream, and the length
/// and the Adler-32 of their filtered bytes.
#[derive(Default)]
struct Band {
    deflated: Vec<u8>,
    len: usize,
    adler: u32,
}

/// Returns the PNG for `rgba`, packed rows of `width` pixels. Wider or taller
/// images are rejected, as libpng and this crate's decoder reject them. The
/// compressed buffers are allocated infallibly; callers bound the input by
/// their pixel limits.
pub fn encode_rgba8(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(PIXEL_BYTES));
    if width == 0
        || height == 0
        || width > MAX_DIMENSION
        || height > MAX_DIMENSION
        || len != Some(rgba.len())
    {
        return Err(Error::Internal);
    }
    let data = compress(rgba, width as usize * PIXEL_BYTES)?;
    let mut out = Vec::with_capacity(data.len() + 128);
    let mut encoder = Encoder::new(&mut out, width, height);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_source_srgb(SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header().map_err(|_| Error::Internal)?;
    for data in data.chunks(i32::MAX as usize) {
        writer.write_chunk(chunk::IDAT, data).map_err(|_| Error::Internal)?;
    }
    writer.finish().map_err(|_| Error::Internal)?;
    Ok(out)
}

/// The zlib stream of the filtered rows, each `stride` bytes before filtering.
fn compress(rgba: &[u8], stride: usize) -> Result<Vec<u8>, Error> {
    let band_len = BAND_BYTES.div_ceil(stride) * stride;
    let count = rgba.len().div_ceil(band_len);
    let mut bands: Vec<_> = (0..count).map(|_| Ok(Band::default())).collect();
    let waiting = Mutex::new(bands.iter_mut().enumerate());
    let work = || {
        loop {
            let next = waiting.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((i, band)) = next else { break };
            let (above, pixels) = rgba.split_at(i * band_len);
            let rows = &pixels[..pixels.len().min(band_len)];
            let above = above.rchunks_exact(stride).next();
            *band = compress_band(&filter(rows, stride, above), i + 1 == count);
        }
    };
    let threads = thread::available_parallelism().map_or(1, usize::from).min(count);
    thread::scope(|scope| {
        for _ in 1..threads {
            // This thread does the work of those that do not start.
            let _ = thread::Builder::new().spawn_scoped(scope, work);
        }
        work();
    });
    let bands = bands.into_iter().collect::<Result<Vec<_>, _>>()?;
    let size: usize = bands.iter().map(|band| band.deflated.len()).sum();
    let mut out = Vec::with_capacity(ZLIB_HEADER.len() + size + size_of::<u32>());
    out.extend_from_slice(&ZLIB_HEADER);
    let mut adler = 1;
    for band in &bands {
        out.extend_from_slice(&band.deflated);
        adler = join_adler32(adler, band.adler, band.len);
    }
    out.extend_from_slice(&adler.to_be_bytes());
    Ok(out)
}

fn compress_band(filtered: &[u8], last: bool) -> Result<Band, Error> {
    // A sync flush ends the band on a whole byte, where the next one goes on.
    let (flush, done) = if last {
        (FlushCompress::Finish, Status::StreamEnd)
    } else {
        (FlushCompress::Sync, Status::Ok)
    };
    // Deflate stores what it cannot compress, with a few bytes per block.
    let mut deflated = Vec::with_capacity(filtered.len() + filtered.len() / 64 + 128);
    let mut deflate = Compress::new(Compression::new(DEFLATE_LEVEL), false);
    let status = deflate.compress_vec(filtered, &mut deflated, flush);
    if status.ok() != Some(done) || deflate.total_in() != filtered.len() as u64 {
        return Err(Error::Internal);
    }
    let mut adler = Adler32::new();
    adler.write(filtered);
    Ok(Band { deflated, len: filtered.len(), adler: adler.finish() })
}

/// The Adler-32 of the data of `first`, then `len` bytes of `second`.
fn join_adler32(first: u32, second: u32, len: usize) -> u32 {
    const BASE: u64 = 65521;
    let halves = |sum: u32| (u64::from(sum & 0xffff), u64::from(sum >> 16));
    let ((a, b), (next_a, next_b)) = (halves(first), halves(second));
    // `second` starts at a = 1 and b = 0.
    let a = a + BASE - 1;
    let b = (b + next_b + len as u64 % BASE * a) % BASE;
    ((b << 16) | ((a + next_a) % BASE)) as u32
}

/// Filters the rows below `above`, or those at the top of the image. Each row
/// takes the filter whose bytes, as signed numbers, are closest to zero; of
/// equal ones, the same as the png crate takes.
fn filter(pixels: &[u8], stride: usize, above: Option<&[u8]>) -> Vec<u8> {
    let top = vec![0; stride];
    let mut above = above.unwrap_or(&top);
    let filters = [filter_row::<2>, filter_row::<1>, filter_row::<3>, filter_row::<4>];
    let (mut best, mut trial) = (vec![0; stride + 1], vec![0; stride + 1]);
    let mut out = Vec::with_capacity(pixels.len() + pixels.len() / stride);
    for row in pixels.chunks_exact(stride) {
        let mut least = u64::MAX;
        for filter in filters {
            let distance = filter(row, above, &mut trial);
            if distance <= least {
                least = distance;
                std::mem::swap(&mut best, &mut trial);
            }
            if least == 0 {
                break;
            }
        }
        out.extend_from_slice(&best);
        above = row;
    }
    out
}

/// Writes the filter `KIND` and the filtered row to `out`. Returns the sum of
/// the absolute values.
fn filter_row<const KIND: u8>(row: &[u8], above: &[u8], out: &mut [u8]) -> u64 {
    let predict = |left: u8, up: u8, corner: u8| match KIND {
        1 => left,
        2 => up,
        3 => u8::midpoint(left, up),
        _ => paeth(left, up, corner),
    };
    out[0] = KIND;
    let (first, rest) = out[1..].split_at_mut(PIXEL_BYTES);
    for ((out, &x), &up) in first.iter_mut().zip(row).zip(above) {
        *out = x.wrapping_sub(predict(0, up, 0));
    }
    let here = row[PIXEL_BYTES..].iter().zip(&above[PIXEL_BYTES..]);
    let before = row.iter().zip(above);
    for ((out, (&x, &up)), (&left, &corner)) in rest.iter_mut().zip(here).zip(before) {
        *out = x.wrapping_sub(predict(left, up, corner));
    }
    // Sums of 32 bits are faster, and a chunk does not overflow them.
    let sum = |chunk: &[u8]| -> u32 {
        chunk.iter().map(|&x| u32::from(x.cast_signed().unsigned_abs())).sum()
    };
    out[1..].chunks(1 << 16).map(|chunk| u64::from(sum(chunk))).sum()
}

fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let [a, b, c] = [left, up, corner].map(i16::from);
    let (to_left, to_up, to_corner) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
    if to_left <= to_up && to_left <= to_corner {
        left
    } else if to_up <= to_corner {
        up
    } else {
        corner
    }
}

#[cfg(test)]
mod tests {
    use png::{DeflateCompression, Filter};

    use super::*;
    use crate::decode::{Format, open};

    /// The data as the png crate compresses it, on one thread.
    fn reference(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = Encoder::new(&mut out, width, height);
        encoder.set_color(ColorType::Rgba);
        encoder.set_source_srgb(SrgbRenderingIntent::Perceptual);
        encoder.set_deflate_compression(DeflateCompression::Level(DEFLATE_LEVEL as u8));
        encoder.set_filter(Filter::Adaptive);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(rgba).unwrap();
        writer.finish().unwrap();
        out
    }

    fn round_trip(width: u32, height: u32, rgba: &[u8]) {
        let png = encode_rgba8(rgba, width, height).unwrap();
        if rgba.len() <= BAND_BYTES {
            assert_eq!(png, reference(rgba, width, height));
        }
        let decoder = open(&png, Format::Rgba8).unwrap();
        assert_eq!(decoder.size(), (width, height));
        let mut decoded = vec![0; rgba.len()];
        decoder.decode(&mut decoded).unwrap();
        assert_eq!(decoded, rgba);
    }

    #[test]
    fn round_trips_pixels() {
        let mut state = 0x2545_f491_u32;
        for (width, height) in [
            (1, 1),
            (3, 2),
            (17, 5),
            (64, 64),
            (257, 3),
            (256, 256),
            (256, 257),
            (99_999, 2),
            (333, 1000),
        ] {
            let noise: Vec<u8> = (0..width * height * 4)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect();
            round_trip(width, height, &noise);
            let gradient: Vec<u8> = (0..width * height * 4)
                .map(|i| (i % 4 * 60 + i / 4 % width * 3 + i / 4 / width) as u8)
                .collect();
            round_trip(width, height, &gradient);
        }
        round_trip(2, 2, &[0; 16]);
        round_trip(2, 2, &[255; 16]);
    }

    #[test]
    fn joins_checksums() {
        let checksum = |data: &[u8]| {
            let mut adler = Adler32::new();
            adler.write(data);
            adler.finish()
        };
        let data: Vec<u8> =
            (0..200_000_u32).map(|i| (i.wrapping_mul(i) >> 7) as u8 | 0xc0).collect();
        for at in [0, 1, 65_521, 131_042, 199_999, 200_000] {
            let (first, second) = data.split_at(at);
            let joined = join_adler32(checksum(first), checksum(second), second.len());
            assert_eq!(joined, checksum(&data));
        }
    }

    #[test]
    fn writes_srgb_without_gamma() {
        let png = encode_rgba8(&[1, 2, 3, 4], 1, 1).unwrap();
        let has = |kind: &[u8]| png.windows(4).any(|w| w == kind);
        assert!(has(b"sRGB"));
        assert!(!has(b"gAMA"));
        assert!(!has(b"cHRM"));
    }

    #[test]
    fn rejects_mismatched_lengths() {
        assert_eq!(encode_rgba8(&[0; 15], 2, 2), Err(Error::Internal));
        assert_eq!(encode_rgba8(&[], 0, 1), Err(Error::Internal));
        assert_eq!(encode_rgba8(&[], 1, 0), Err(Error::Internal));
        assert_eq!(encode_rgba8(&[0; 4 * 1_000_001], 1_000_001, 1), Err(Error::Internal));
    }
}
