//! Expected pixels and rejections of PNG files these tests write themselves,
//! with stored deflate blocks. RGB8 follows Pillow's `convert("RGB")`, RGBA8
//! libpng 1.6.59's simplified API, which recorded the gamma values.

use crate::decode::{Error, Format, open};
use crate::encode_rgba8;

const GRAY: u8 = 0;
const RGB: u8 = 2;
const PALETTE: u8 = 3;
const GRAY_ALPHA: u8 = 4;
const RGBA: u8 = 6;

#[derive(Clone)]
struct Chunk {
    kind: [u8; 4],
    data: Vec<u8>,
    /// In place of the right one.
    crc: Option<u32>,
}

fn chunk(kind: &[u8; 4], data: impl Into<Vec<u8>>) -> Chunk {
    Chunk { kind: *kind, data: data.into(), crc: None }
}

fn damaged(chunk: Chunk) -> Chunk {
    Chunk { crc: Some(0), ..chunk }
}

fn crc32(parts: [&[u8]; 2]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in parts.into_iter().flatten() {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

fn png(chunks: &[Chunk]) -> Vec<u8> {
    let mut out = SIGNATURE.to_vec();
    for Chunk { kind, data, crc } in chunks {
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(kind);
        out.extend(data);
        out.extend(crc.unwrap_or_else(|| crc32([kind, data])).to_be_bytes());
    }
    out
}

fn chunks_of(png: &[u8]) -> Vec<Chunk> {
    let (mut rest, mut chunks) = (png.strip_prefix(SIGNATURE).unwrap(), Vec::new());
    while let Some((length, after)) = rest.split_first_chunk() {
        let (kind, after) = after.split_first_chunk().unwrap();
        let (data, after) = after.split_at(u32::from_be_bytes(*length) as usize);
        chunks.push(chunk(kind, data));
        rest = &after[4..];
    }
    chunks
}

fn ihdr(width: u32, height: u32, depth: u8, color: u8, interlaced: bool) -> Chunk {
    let fields = [depth, color, 0, 0, interlaced.into()];
    chunk(b"IHDR", [&width.to_be_bytes()[..], &height.to_be_bytes(), &fields].concat())
}

/// A zlib stream of stored blocks.
fn idat(data: &[u8]) -> Chunk {
    let mut out = vec![0x78, 0x01];
    let blocks = data.chunks(65535);
    let last = blocks.len() - 1;
    for (at, block) in blocks.enumerate() {
        let length = block.len() as u16;
        out.push(u8::from(at == last));
        out.extend([length.to_le_bytes(), (!length).to_le_bytes()].concat());
        out.extend(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend(((b << 16) | a).to_be_bytes());
    chunk(b"IDAT", out)
}

fn iend() -> Chunk {
    chunk(b"IEND", [])
}

/// Width, height and pixels.
type Decoded = Result<(u32, u32, Vec<u8>), Error>;

fn decode(png: &[u8], format: Format) -> Decoded {
    let png = open(png, format)?;
    let (width, height) = png.size();
    let channels = if format == Format::Rgb8 { 3 } else { 4 };
    let mut pixels = vec![0; width as usize * height as usize * channels];
    png.decode(&mut pixels)?;
    Ok((width, height, pixels))
}

/// Numbers without a pattern.
struct Random(u32);

impl Random {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 24) as u8
    }
}

/// An image in one of PNG's own formats, with packed rows.
struct Picture {
    color: u8,
    depth: u8,
    width: usize,
    height: usize,
    rows: Vec<u8>,
}

impl Picture {
    fn new(color: u8, depth: u8, width: usize, rows: impl Into<Vec<u8>>) -> Self {
        let mut this = Self { color, depth, width, height: 0, rows: rows.into() };
        this.height = this.rows.len() / this.stride();
        this
    }

    fn channels(&self) -> usize {
        match self.color {
            GRAY_ALPHA => 2,
            RGB => 3,
            RGBA => 4,
            _ => 1,
        }
    }

    fn bits(&self) -> usize {
        self.channels() * usize::from(self.depth)
    }

    fn stride(&self) -> usize {
        (self.width * self.bits()).div_ceil(8)
    }

    fn sample(&self, x: usize, y: usize, channel: usize) -> u32 {
        let (row, at) = (&self.rows[y * self.stride()..], x * self.channels() + channel);
        let depth = usize::from(self.depth);
        match depth {
            16 => u32::from(u16::from_be_bytes([row[at * 2], row[at * 2 + 1]])),
            8 => row[at].into(),
            _ => {
                u32::from(row[at * depth / 8] >> (8 - depth - at * depth % 8)) & ((1 << depth) - 1)
            }
        }
    }

    /// The rows with their filter types, in the order of Adam7's passes when
    /// interlaced. Every other row has the Sub filter.
    fn scanlines(&self, interlaced: bool) -> Vec<u8> {
        const ADAM7: [[usize; 4]; 7] = [
            [0, 8, 0, 8],
            [4, 8, 0, 8],
            [0, 4, 4, 8],
            [2, 4, 0, 4],
            [0, 2, 2, 4],
            [1, 2, 0, 2],
            [0, 1, 1, 2],
        ];
        let passes = if interlaced { &ADAM7[..] } else { &[[0, 1, 0, 1]] };
        let (bits, step) = (self.bits(), (self.bits() / 8).max(1));
        let (mut out, mut sub) = (Vec::new(), false);
        for &[x0, dx, y0, dy] in passes.iter().filter(|pass| pass[0] < self.width) {
            for y in (y0..self.height).step_by(dy) {
                let from = &self.rows[y * self.stride()..];
                let mut row = Vec::new();
                for (at, x) in (x0..self.width).step_by(dx).enumerate() {
                    if bits >= 8 {
                        row.extend(&from[x * bits / 8..(x + 1) * bits / 8]);
                        continue;
                    }
                    if at * bits % 8 == 0 {
                        row.push(0);
                    }
                    let value = self.sample(x, y, 0) as u8;
                    *row.last_mut().unwrap() |= value << (8 - bits - at * bits % 8);
                }
                sub = !sub;
                if sub {
                    for at in (step..row.len()).rev() {
                        row[at] = row[at].wrapping_sub(row[at - step]);
                    }
                }
                out.push(sub.into());
                out.extend(row);
            }
        }
        out
    }

    /// The file, with `before` between its header and its palette. A `tRNS`
    /// chunk makes the first palette entries, or the color of the first
    /// pixel, transparent.
    fn png(&self, interlaced: bool, transparent: bool, before: &[Chunk]) -> Vec<u8> {
        let (width, height) = (self.width as u32, self.height as u32);
        let mut chunks = vec![ihdr(width, height, self.depth, self.color, interlaced)];
        chunks.extend_from_slice(before);
        if self.color == PALETTE {
            let entries = 1 << self.depth;
            chunks.push(chunk(b"PLTE", (0..entries).flat_map(palette).collect::<Vec<_>>()));
            if transparent {
                let alpha: Vec<_> = (0..entries.min(5)).map(palette_alpha).collect();
                chunks.push(chunk(b"tRNS", alpha));
            }
        } else if transparent {
            let key = (0..self.channels()).map(|channel| self.sample(0, 0, channel) as u16);
            chunks.push(chunk(b"tRNS", key.flat_map(u16::to_be_bytes).collect::<Vec<_>>()));
        }
        chunks.extend([idat(&self.scanlines(interlaced)), iend()]);
        png(&chunks)
    }
}

fn palette(index: u32) -> [u8; 3] {
    [(index * 37) as u8, (index * 91) as u8, (255 - index) as u8]
}

fn palette_alpha(index: u32) -> u8 {
    if index < 5 { index as u8 * 53 } else { 255 }
}

/// A 16-bit sample as RGBA8 has it, rounded.
fn round(value: u32) -> u8 {
    ((value * 255 + 32767) / 65535) as u8
}

/// The pixel at `x`, `y` as RGB8 and as RGBA8.
fn expected(picture: &Picture, transparent: bool, x: usize, y: usize) -> ([u8; 3], [u8; 4]) {
    let sample = |channel| picture.sample(x, y, channel);
    if picture.color == PALETTE {
        let [r, g, b] = palette(sample(0));
        let alpha = if transparent { palette_alpha(sample(0)) } else { 255 };
        return ([r, g, b], [r, g, b, alpha]);
    }
    let color = matches!(picture.color, RGB | RGBA);
    let channel = |at| if color { at } else { 0 };
    let scaled = |value: u32| (value * 255 / ((1 << picture.depth) - 1)) as u8;
    let rgb = [0, 1, 2].map(|at| match (picture.depth, sample(channel(at))) {
        // Pillow saturates 16-bit gray and keeps the high byte of the others.
        (16, value) if picture.color == GRAY => value.min(255) as u8,
        (16, value) => (value >> 8) as u8,
        (_, value) => scaled(value),
    });
    let eight = |value| if picture.depth == 16 { round(value) } else { scaled(value) };
    let [r, g, b] = [0, 1, 2].map(|at| eight(sample(channel(at))));
    let keyed =
        transparent && (0..3).all(|at| sample(channel(at)) == picture.sample(0, 0, channel(at)));
    let alpha = match picture.color {
        GRAY_ALPHA | RGBA => eight(sample(picture.channels() - 1)),
        _ => {
            if keyed {
                0
            } else {
                255
            }
        }
    };
    (rgb, [r, g, b, alpha])
}

#[test]
fn every_format_decodes_to_its_pixels() {
    const FORMATS: [(u8, &[u8]); 5] = [
        (GRAY, &[1, 2, 4, 8, 16]),
        (PALETTE, &[1, 2, 4, 8]),
        (GRAY_ALPHA, &[8, 16]),
        (RGB, &[8, 16]),
        (RGBA, &[8, 16]),
    ];
    let mut random = Random(1);
    for (width, height) in [(1, 1), (3, 3), (9, 7)] {
        for (color, depth) in
            FORMATS.iter().flat_map(|(color, depths)| depths.iter().map(|depth| (*color, *depth)))
        {
            let mut picture = Picture { color, depth, width, height, rows: Vec::new() };
            picture.rows = (0..picture.stride() * height).map(|_| random.byte()).collect();
            let has_alpha = matches!(color, GRAY_ALPHA | RGBA);
            for (interlaced, transparent) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                if has_alpha && transparent {
                    continue;
                }
                let name = format!(
                    "{width}x{height} color {color} depth {depth} {interlaced} {transparent}"
                );
                // 16-bit samples are linear unless the file says sRGB.
                let srgb = [chunk(b"sRGB", [0])];
                let before = if depth == 16 { &srgb[..] } else { &[] };
                let file = picture.png(interlaced, transparent, before);
                let (mut rgb, mut rgba) = (Vec::new(), Vec::new());
                for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
                    let pixel = expected(&picture, transparent, x, y);
                    rgb.extend(pixel.0);
                    rgba.extend(pixel.1);
                }
                let size = |pixels| Ok((width as u32, height as u32, pixels));
                assert_eq!(decode(&file, Format::Rgb8), size(rgb), "{name}");
                assert_eq!(decode(&file, Format::Rgba8), size(rgba), "{name}");
            }
        }
    }
}

fn gama(gamma: u32) -> Chunk {
    chunk(b"gAMA", gamma.to_be_bytes())
}

fn be16<const N: usize>(values: [u16; N]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_be_bytes()).collect()
}

const GRAY8: [u8; 8] = [0, 1, 64, 127, 128, 200, 254, 255];
const GRAY16: [u16; 8] = [0, 1, 255, 4096, 32768, 50000, 65534, 65535];
/// `GRAY8` with a gamma of 1.0, as sRGB.
const LINEAR8: [u8; 8] = [0, 21, 136, 186, 186, 228, 255, 255];

#[test]
fn gray_samples_follow_the_color_chunks() {
    let gray8 =
        |chunks: &[Chunk], expected: [u8; 8]| (8, GRAY8.to_vec(), chunks.to_vec(), expected);
    let gray16 = |chunks: &[Chunk], expected| (16, be16(GRAY16), chunks.to_vec(), expected);
    let (linear, srgb) = (gama(100_000), chunk(b"sRGB", [0]));
    let long = chunk(b"gAMA", [0, 1, 0x86, 0xa0, 0]);
    let cicp = chunk(b"cICP", [1, 13, 0, 1]);
    for (name, (depth, row, chunks, expected)) in [
        ("gAMA 1.0", gray8(std::slice::from_ref(&linear), LINEAR8)),
        ("sRGB overrides gAMA", gray8(&[linear.clone(), srgb.clone()], GRAY8)),
        (
            "sRGB after cICP and gAMA is ignored",
            gray8(&[cicp, linear.clone(), srgb.clone()], LINEAR8),
        ),
        ("a second gAMA is ignored", gray8(&[linear.clone(), gama(45455)], LINEAR8)),
        ("sRGB intent 4 is ignored", gray8(&[chunk(b"sRGB", [4]), linear.clone()], LINEAR8)),
        ("gAMA above i32::MAX is ignored", gray8(&[gama(1 << 31), linear.clone()], LINEAR8)),
        ("gAMA of a wrong length is ignored", gray8(&[long, linear.clone()], LINEAR8)),
        ("gAMA with a wrong CRC is ignored", gray8(&[damaged(linear)], GRAY8)),
        ("linear by default", gray16(&[], [0, 0, 19, 72, 186, 225, 255, 255])),
        ("sBIT 6", gray16(&[chunk(b"sBIT", [6])], [0, 0, 0, 71, 186, 225, 255, 255])),
        ("sBIT 9", gray16(&[chunk(b"sBIT", [9])], [0, 0, 11, 72, 186, 225, 255, 255])),
        ("sBIT 10", gray16(&[chunk(b"sBIT", [10])], [0, 0, 17, 72, 186, 225, 255, 255])),
        ("sRGB", gray16(&[srgb], [0, 0, 1, 16, 128, 195, 255, 255])),
    ] {
        let file = Picture::new(GRAY, depth, 8, row).png(false, false, &chunks);
        let pixels = expected.iter().flat_map(|&gray| [gray, gray, gray, 255]).collect();
        assert_eq!(decode(&file, Format::Rgba8), Ok((8, 1, pixels)), "{depth} bits, {name}");
    }
}

#[test]
fn colors_follow_the_color_chunks() {
    let rgba = |picture: Picture, chunks: &[Chunk]| {
        decode(&picture.png(false, false, chunks), Format::Rgba8).unwrap().2
    };
    let picture = Picture::new(RGBA, 16, 1, be16([32768, 4096, 65535, 32896]));
    assert_eq!(rgba(picture, &[]), [186, 72, 255, 128], "alpha only rounds");
    // A key above the sample depth matches its low bits.
    let key = chunk(b"tRNS", [1, 5]);
    let grays = [0, 0, 0, 255, 85, 85, 85, 0, 170, 170, 170, 255, 255, 255, 255, 255];
    assert_eq!(rgba(Picture::new(GRAY, 2, 4, [0x1b]), &[key]), grays);
    // gAMA counts before a suggested palette, which does not after tRNS.
    let (suggested, key) = (chunk(b"PLTE", [0, 0, 0]), chunk(b"tRNS", [0, 1, 0, 2, 0, 3]));
    let picture = Picture::new(RGB, 8, 2, [10, 100, 200, 1, 2, 3]);
    let pixels = [59, 167, 228, 255, 21, 28, 34, 0];
    assert_eq!(rgba(picture, &[key, suggested.clone(), gama(100_000)]), pixels);
    let picture = Picture::new(RGB, 8, 2, [10, 100, 200, 30, 60, 90]);
    let pixels = [10, 100, 200, 255, 30, 60, 90, 255];
    assert_eq!(rgba(picture, &[suggested, gama(100_000)]), pixels);
    // Palette entries are corrected, their alpha is not, and RGB8 is neither.
    let indexed = png(&[
        ihdr(3, 1, 8, PALETTE, false),
        gama(100_000),
        chunk(b"PLTE", [64, 128, 192, 1, 2, 3, 250, 251, 252]),
        chunk(b"tRNS", [100, 0]),
        idat(&[0, 0, 1, 2]),
        iend(),
    ]);
    let pixels = vec![136, 186, 224, 100, 21, 28, 34, 0, 253, 253, 254, 255];
    assert_eq!(decode(&indexed, Format::Rgba8), Ok((3, 1, pixels)));
    let pixels = vec![64, 128, 192, 1, 2, 3, 250, 251, 252];
    assert_eq!(decode(&indexed, Format::Rgb8), Ok((3, 1, pixels)));
}

#[test]
fn damaged_files_are_rejected_and_harmless_faults_are_not() {
    let rows: Vec<u8> = (0..8 * 8 * 3).map(|at| (at * 7) as u8).collect();
    let rgba: Vec<u8> =
        rows.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]).collect();
    let picture = Picture::new(RGB, 8, 8, rows.clone());
    let [header, data, end] = &chunks_of(&picture.png(false, false, &[]))[..] else {
        panic!("three chunks")
    };
    let file = |between: &[Chunk], after: &[Chunk]| {
        let (header, data, end) = (header.clone(), data.clone(), end.clone());
        png(&[&[header], between, &[data], after, &[end]].concat())
    };
    let mut no_adler = data.clone();
    no_adler.data.truncate(data.data.len() - 4);
    let animation = chunk(b"acTL", [0, 0, 0, 1, 0, 0, 0, 0]);
    let frames = [chunk(b"fcTL", [0]), damaged(chunk(b"fdAT", [0]))];
    for (name, file) in [
        ("whole", file(&[], &[])),
        ("no Adler-32", png(&[header.clone(), no_adler, end.clone()])),
        ("a chunk type with a digit", file(&[chunk(b"ab1d", [])], &[])),
        ("damaged animation", file(&[animation], &frames)),
    ] {
        assert_eq!(decode(&file, Format::Rgb8), Ok((8, 8, rows.clone())), "{name}");
        assert_eq!(decode(&file, Format::Rgba8), Ok((8, 8, rgba.clone())), "{name}");
    }
    let sized =
        |width, height| png(&[ihdr(width, height, 8, RGB, false), data.clone(), end.clone()]);
    let text = chunk(b"tEXt", *b"k\0v");
    for (name, file) in [
        ("CRC of IEND", png(&[header.clone(), data.clone(), damaged(end.clone())])),
        ("IEND with data", png(&[header.clone(), data.clone(), chunk(b"IEND", [0])])),
        ("IDAT after text", file(&[], &[text, chunk(b"IDAT", [0])])),
        ("CRC of IDAT", png(&[header.clone(), damaged(data.clone()), end.clone()])),
        ("only a signature", SIGNATURE.to_vec()),
        ("no width", sized(0, 8)),
        ("no height", sized(8, 0)),
        ("too wide", sized(0x7fff_ffff, 8)),
    ] {
        for format in [Format::Rgb8, Format::Rgba8] {
            assert_eq!(decode(&file, format), Err(Error::Invalid), "{name} {format:?}");
        }
    }
}

#[test]
fn encoded_files_have_an_rgba8_header_and_an_srgb_chunk() {
    let rgba: Vec<u8> = (0..17 * 5 * 4).map(|at| (at * 3) as u8).collect();
    let file = encode_rgba8(&rgba, 17, 5).unwrap();
    let chunks = chunks_of(&file);
    assert_eq!((&chunks[0].kind, &chunks[0].data), (b"IHDR", &ihdr(17, 5, 8, RGBA, false).data));
    assert_eq!((&chunks[1].kind, &*chunks[1].data), (b"sRGB", &[0][..]));
    assert_eq!(&chunks.last().unwrap().kind, b"IEND");
    let rgb = rgba.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect();
    assert_eq!(decode(&file, Format::Rgb8), Ok((17, 5, rgb)));
    assert_eq!(decode(&file, Format::Rgba8), Ok((17, 5, rgba)));
}
