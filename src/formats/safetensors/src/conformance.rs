//! Generated headers, every truncation and deterministic mutations, each
//! checked against the format's rules independently of the reader: a header
//! the reader accepts must meet every rule and come back entry for entry, and
//! the fault a rejection names must be present in the file, as the core JSON
//! parser reads it. The counts of accepted files and of each reason are
//! fixed, so any change in what the reader accepts shows here.

use crate::{Dtype, Entry, Failure, Header, LENGTH_BYTES, MAX_HEADER_BYTES, Reason, Rejection};
use crate::{METADATA, header_length, parse};
use gufo_json::{Limits, Value, parse_value};
use std::collections::BTreeMap;

fn file_with_length(length: u64, header: &[u8], payload: u64) -> Vec<u8> {
    let mut file = length.to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend((0..payload).map(|index| (index * 7 + 1) as u8));
    file
}

fn file(header: &[u8], payload: u64) -> Vec<u8> {
    file_with_length(header.len() as u64, header, payload)
}

fn entry(dtype: &str, shape: &str, offsets: &str) -> String {
    let members: Vec<_> = [("dtype", dtype), ("shape", shape), ("data_offsets", offsets)]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(key, value)| format!("\"{key}\":{value}"))
        .collect();
    format!("{{{}}}", members.join(","))
}

fn offsets(begin: u64, end: u64) -> String {
    format!("[{begin},{end}]")
}

/// What the C++ `safetensors::Parse` does: the length prefix, then the
/// header within the file.
fn read(file: &[u8]) -> Result<Header, Rejection> {
    let size = file.len() as u64;
    let length = header_length(file, size).map_err(|(reason, message)| Rejection {
        reason,
        name: String::new(),
        message: message.to_owned(),
    })?;
    let header = &file[LENGTH_BYTES as usize..(LENGTH_BYTES + length) as usize];
    match parse(header, size) {
        Ok(header) => Ok(header),
        Err(Failure::Rejected(rejection)) => Err(rejection),
        Err(failure) => panic!("{failure:?}"),
    }
}

fn length_of(file: &[u8]) -> u64 {
    u64::from_le_bytes(*file.first_chunk::<8>().unwrap())
}

/// The header as the core JSON parser reads it, when the length prefix is
/// sound.
fn json_of(file: &[u8]) -> Option<Result<Value, gufo_json::ValueError>> {
    let length = length_of(file);
    let room = file.len() as u64 - LENGTH_BYTES;
    (length != 0 && length <= MAX_HEADER_BYTES && length <= room)
        .then(|| parse_value(&file[8..(8 + length) as usize], Limits::NONE))
}

/// A number spelled with digits only that fits 64 bits.
fn plain(value: &Value) -> Option<u64> {
    let token = value.as_number()?.token()?;
    if token.is_empty() || !token.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    token.parse().ok()
}

fn known_type(dtype: Option<&Value>) -> Option<Dtype> {
    Dtype::parse(dtype?.as_str()?)
}

/// The bits of an entry's shape, saturated above 64 bits, unless a dimension
/// is not a plain integer from 0 to 2^31 - 1 or the element count multiplied
/// in order overflows 64 bits, as safetensors 0.8 checks it.
fn shape_bits(dtype: Dtype, shape: &[Value]) -> Option<u64> {
    let mut bits = dtype.bits();
    let mut empty = false;
    let mut count = Some(1u64);
    for item in shape {
        let dimension = plain(item).filter(|&dimension| dimension <= 0x7fff_ffff)?;
        empty |= dimension == 0;
        count = count.and_then(|count| count.checked_mul(dimension));
        if dimension != 0 {
            bits = bits.saturating_mul(dimension);
        }
    }
    count?;
    Some(if empty { 0 } else { bits })
}

/// An entry's type, shape and plain offsets, when its layout holds.
struct Fields<'a> {
    dtype: Dtype,
    shape: &'a [Value],
    offsets: &'a [Value],
}

fn fields(entry: &Value) -> Option<Fields<'_>> {
    let dtype = known_type(entry.get("dtype"))?;
    let shape = entry.get("shape")?.as_array()?;
    let offsets = entry.get("data_offsets")?.as_array()?;
    (shape.len() <= 5 && offsets.len() == 2).then_some(Fields { dtype, shape, offsets })
}

/// Whether an entry meets every rule on its own: the fields, the dimensions
/// and the extent within a payload of `payload` bytes.
fn sound_entry(entry: &Value, payload: u64) -> bool {
    let Some(fields) = fields(entry) else {
        return false;
    };
    let Some(bits) = shape_bits(fields.dtype, fields.shape) else {
        return false;
    };
    let (Some(begin), Some(end)) = (plain(&fields.offsets[0]), plain(&fields.offsets[1])) else {
        return false;
    };
    payload <= u64::MAX / 8
        && bits <= payload * 8
        && begin <= end
        && end <= payload
        && bits.is_multiple_of(8)
        && end - begin == bits / 8
}

/// Whether the file shows the fault the reader reports. The faults the reader
/// checks first (length, JSON, members) must be absent when it reports a
/// later one.
fn explains(file: &[u8], rejection: &Rejection) -> bool {
    use Reason::*;
    if file.len() < 8 {
        return rejection.reason == File;
    }
    let Some(json) = json_of(file) else {
        return rejection.reason == Length;
    };
    let Ok(root) = json else {
        return rejection.reason == Json;
    };
    let Some(root) = root.as_object() else {
        return rejection.reason == NotObject;
    };
    let payload = file.len() as u64 - LENGTH_BYTES - length_of(file);
    let named = root.get(&rejection.name);
    match rejection.reason {
        Metadata => match named {
            Some(metadata) if rejection.name == METADATA => {
                !matches!(metadata, Value::Null) && metadata.as_object().is_none()
            }
            _ => root.get(METADATA).and_then(Value::as_object).is_some_and(|metadata| {
                metadata
                    .members()
                    .iter()
                    .find(|(_, value)| value.as_str().is_none())
                    .is_some_and(|(key, _)| *key == rejection.name)
            }),
        },
        Empty => root.members().iter().all(|(key, _)| key == METADATA),
        Entry => named.is_some_and(|entry| entry.as_object().is_none()),
        Dtype => named.is_some_and(|entry| {
            entry.as_object().is_some() && known_type(entry.get("dtype")).is_none()
        }),
        Layout => named.is_some_and(|entry| {
            known_type(entry.get("dtype")).is_some() && fields(entry).is_none()
        }),
        Dimension => named.and_then(fields).is_some_and(|fields| {
            shape_bits(fields.dtype, fields.shape)
                .is_none_or(|bits| payload > u64::MAX / 8 || bits > payload * 8)
        }),
        Extent => named.and_then(fields).is_some_and(|fields| {
            shape_bits(fields.dtype, fields.shape).is_some()
                && !sound_entry(named.unwrap(), payload)
        }),
        Overlap | Gap | Trailing => untiled(root.members(), payload) == Some(rejection.reason),
        File | Length | Json | NotObject => false,
    }
}

/// How the extents of sound entries fail to tile the payload, or `None`
/// when they tile it or an entry is not sound.
fn untiled(members: &[(String, Value)], payload: u64) -> Option<Reason> {
    let mut extents = Vec::new();
    let mut empty = Vec::new();
    for (key, value) in members {
        if key == METADATA {
            continue;
        }
        if !sound_entry(value, payload) {
            return None;
        }
        // Tensors without elements, whose offsets are equal, hold no bytes.
        let offsets = value.get("data_offsets")?.as_array()?;
        let (begin, end) = (plain(&offsets[0])?, plain(&offsets[1])?);
        if begin == end { empty.push(begin) } else { extents.push((begin, end)) }
    }
    extents.sort_unstable();
    let mut cursor = 0;
    for &(begin, end) in &extents {
        if begin != cursor {
            return Some(if begin < cursor { Reason::Overlap } else { Reason::Gap });
        }
        cursor = end;
    }
    if cursor != payload {
        return Some(Reason::Trailing);
    }
    // A tensor without elements inside another's data.
    empty
        .iter()
        .any(|&at| extents.iter().any(|&(begin, end)| begin < at && at < end))
        .then_some(Reason::Overlap)
}

/// Checks an accepted header against the rules, independently of the reader.
fn check_accepted(label: &str, file: &[u8], header: &Header) {
    let payload = file.len() as u64 - LENGTH_BYTES - length_of(file);
    let mut extents = Vec::new();
    let tensors: Vec<(&str, &Entry)> = header.tensors().collect();
    for (name, tensor) in &tensors {
        // For all, the element count multiplied in order fits 64 bits;
        // accepted tensors with elements fit the payload, so their bits do.
        let shape = tensor.shape();
        let empty = shape.contains(&0);
        let mut bits = if empty { 0 } else { tensor.dtype.bits() };
        let mut count = 1u64;
        for &dimension in shape {
            assert!(dimension <= 0x7fff_ffff, "{label}: dimension of {name}");
            count = count.checked_mul(dimension).unwrap_or_else(|| panic!("{label}: count"));
            bits = bits.checked_mul(dimension).unwrap_or_else(|| panic!("{label}: bits"));
        }
        assert!(
            shape.len() <= 5
                && tensor.begin <= tensor.end
                && tensor.end <= payload
                && bits / 8 == tensor.end - tensor.begin
                && bits.is_multiple_of(8),
            "{label}: extent of {name}"
        );
        if !empty {
            extents.push((tensor.begin, tensor.end));
        }
    }
    extents.sort_unstable();
    let mut cursor = 0;
    for &(begin, end) in &extents {
        assert_eq!(begin, cursor, "{label}: tiling");
        cursor = end;
    }
    assert!(!tensors.is_empty() && cursor == payload, "{label}: payload");
    // Those without elements lie between the others or at either end.
    for (name, tensor) in &tensors {
        if tensor.begin == tensor.end {
            for &(begin, end) in &extents {
                assert!(
                    tensor.begin <= begin || tensor.begin >= end,
                    "{label}: {name} inside data"
                );
            }
        }
    }
    let root = json_of(file).unwrap().unwrap();
    let mut members = 0;
    for (key, value) in root.as_object().unwrap().members() {
        if key == METADATA {
            assert!(
                matches!(value, Value::Null) || value.as_object().is_some(),
                "{label}: metadata object"
            );
            let mut expected = Vec::new();
            for (name, text) in value.as_object().map_or(&[][..], |object| object.members()) {
                let text = text.as_str().unwrap_or_else(|| panic!("{label}: metadata {name}"));
                expected.push((name.as_str(), text));
            }
            // The reader keeps every metadata string, in header order.
            assert_eq!(header.metadata().collect::<Vec<_>>(), expected, "{label}: metadata");
            continue;
        }
        let numbers = |field: &str| -> Vec<u64> {
            let items = value.get(field).unwrap().as_array().unwrap();
            let token = |item| plain(item).unwrap_or_else(|| panic!("{label}: integer token"));
            items.iter().map(token).collect()
        };
        // The reader's tensors are the header's entries, in header order.
        let (name, tensor) = tensors.get(members).unwrap_or_else(|| panic!("{label}: entries"));
        assert_eq!(*name, key, "{label}: name");
        assert_eq!(Some(tensor.dtype), known_type(value.get("dtype")), "{label}: dtype of {key}");
        assert_eq!(tensor.shape(), numbers("shape"), "{label}: shape of {key}");
        assert_eq!(numbers("data_offsets"), [tensor.begin, tensor.end], "{label}: offsets {key}");
        members += 1;
    }
    assert_eq!(members, tensors.len(), "{label}: entries");
}

#[derive(Default)]
struct Tally {
    files: usize,
    accepted: usize,
    rejected: BTreeMap<u32, usize>,
}

impl Tally {
    fn compare(&mut self, label: &str, file: &[u8]) {
        self.files += 1;
        match read(file) {
            Ok(header) => {
                self.accepted += 1;
                check_accepted(label, file, &header);
            }
            Err(rejection) => {
                assert!(!rejection.message.is_empty(), "{label}: no message");
                assert!(
                    explains(file, &rejection),
                    "{label}: rejected for {:?} at '{}': {}",
                    rejection.reason,
                    rejection.name,
                    rejection.message
                );
                *self.rejected.entry(rejection.reason as u32).or_default() += 1;
            }
        }
    }

    fn header(&mut self, header: &str, payload: u64) {
        self.compare(header, &file(header.as_bytes(), payload));
    }
}

/// Deterministic on every platform.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

const TYPES: [&str; 22] = [
    "\"BF16\"",
    "\"F16\"",
    "\"F32\"",
    "\"I32\"",
    "\"I64\"",
    "\"U8\"",
    "\"BOOL\"",
    "\"F4\"",
    "\"F6_E2M3\"",
    "\"F8_E4M3\"",
    "\"C64\"",
    "\"F64\"",
    "\"U64\"",
    "\"F8_E5M2FNUZ\"",
    "\"bf16\"",
    "\"f32\"",
    "\"Q8_0\"",
    "\"\"",
    "2",
    "null",
    "[\"F32\"]",
    "",
];

const SHAPES: [&str; 21] = [
    "[]",
    "[1]",
    "[3]",
    "[2,3]",
    "[1,1,1,1,1]",
    "[1,1,1,1,1,1]",
    "[0]",
    "[2,0]",
    "[2147483647]",
    "[2147483648]",
    "[1.0]",
    "[2e0]",
    "[-1]",
    "[-0]",
    "[\"2\"]",
    "[null]",
    "{}",
    "3",
    "[4,2]",
    "[18446744073709551616]",
    "",
];

/// The bits a type token names, or 0 for any other token.
fn type_bits(token: &str) -> u64 {
    token
        .strip_prefix('"')
        .and_then(|token| token.strip_suffix('"'))
        .and_then(Dtype::parse)
        .map_or(0, Dtype::bits)
}

/// The elements a shape token holds, when it is a plain list of small ints.
fn elements(shape: &str) -> Option<u64> {
    if shape == "[]" {
        return Some(1);
    }
    let items = shape.strip_prefix('[')?.strip_suffix(']')?;
    items.split(',').try_fold(1u64, |elements, digits| {
        let small = !digits.is_empty() && digits.len() <= 6;
        (small && digits.bytes().all(|c| c.is_ascii_digit()))
            .then(|| elements * digits.parse::<u64>().unwrap())
    })
}

fn single_entries(tally: &mut Tally) {
    const NAMES: [&str; 3] = ["language_model.w", "vision_tower.w", "other.w"];
    let mut index = 0;
    for dtype in TYPES {
        for shape in SHAPES {
            let bits = type_bits(dtype);
            let mut bytes = 4;
            if let Some(elements) = elements(shape)
                && bits != 0
                && (elements * bits).is_multiple_of(8)
                && elements * bits / 8 <= 4096
                && elements != 0
            {
                bytes = elements * bits / 8;
            }
            let layouts = [
                (offsets(0, bytes), bytes),
                (offsets(0, bytes), bytes + 1),
                (offsets(1, bytes + 1), bytes + 1),
                (offsets(0, bytes + 1), bytes + 1),
                (offsets(0, bytes), bytes - 1),
                (format!("[0.0,{bytes}]"), bytes),
                (format!("[0,{bytes}e0]"), bytes),
                ("[0]".to_owned(), bytes),
                (offsets(bytes, 0), bytes),
                (String::new(), bytes),
                (format!("[0,\"{bytes}\"]"), bytes),
                (offsets(0, 0), 0),
                (offsets(1, 1), 1),
                (offsets(2, 2), 1),
            ];
            for (layout, payload) in layouts {
                let name = NAMES[index % NAMES.len()];
                index += 1;
                tally.header(&format!("{{\"{name}\":{}}}", entry(dtype, shape, &layout)), payload);
            }
        }
    }
    // Entries that are not objects.
    for value in ["[]", "1", "\"x\"", "null", "true"] {
        tally.header(&format!("{{\"language_model.w\":{value}}}"), 0);
        let pair = format!(
            "{{\"language_model.v\":{},\"other.w\":{value}}}",
            entry("\"U8\"", "[2]", "[0,2]")
        );
        tally.header(&pair, 2);
    }
}

fn metadata(tally: &mut Tally) {
    let tensor = format!("\"language_model.w\":{}", entry("\"F32\"", "[1]", "[0,4]"));
    for metadata in [
        "{}",
        "{\"format\":\"pt\"}",
        "{\"lora_adapter_metadata\":\"{\\\"lora_alpha\\\":8}\"}",
        "{\"format\":\"pt\",\"n\":1}",
        "{\"o\":{}}",
        "[]",
        "\"x\"",
        "null",
        "{\"lora_adapter_metadata\":7}",
    ] {
        let member = format!("\"{METADATA}\":{metadata}");
        tally.header(&format!("{{{member},{tensor}}}"), 4);
        tally.header(&format!("{{{tensor},{member}}}"), 4);
    }
}

fn headers(tally: &mut Tally) {
    let valid = format!("{{\"language_model.w\":{}}}", entry("\"U8\"", "[2]", "[0,2]"));
    for header in [
        "",
        " ",
        "{",
        "[]",
        "{}",
        "null",
        "{\"__metadata__\":{}}",
        "1",
        "\"x\"",
        "{\"a\":1,\"a\":2}",
    ] {
        tally.header(header, 0);
    }
    tally.compare("padded", &file(format!("{valid}        ").as_bytes(), 2));
    tally.compare("leading space", &file(format!("  {valid}").as_bytes(), 2));
    let twice = format!(
        "{{\"language_model.w\":{},\"language_model.w\":{}}}",
        entry("\"U8\"", "[2]", "[0,2]"),
        entry("\"U8\"", "[2]", "[2,4]")
    );
    tally.compare("duplicate", &file(twice.as_bytes(), 4));
    // Length fields against the file.
    let size = valid.len() as u64;
    for length in [0, 1, size - 1, size + 1, size + 2, size + 3, 1 << 63, u64::MAX] {
        tally.compare(&format!("length {length}"), &file_with_length(length, valid.as_bytes(), 2));
    }
    // A header above 32 MiB.
    let large = format!(
        "{{\"language_model.w\":{}}}{}",
        entry("\"U8\"", "[1]", "[0,1]"),
        " ".repeat(32 << 20)
    );
    tally.compare("large header", &file(large.as_bytes(), 1));
    for size in 0..8 {
        tally.compare("short file", &vec![1; size]);
    }
}

fn layouts(tally: &mut Tally) {
    // Three U8 tensors of 2, 3 and 4 bytes in every order of every layout.
    const SIZES: [i64; 3] = [2, 3, 4];
    const SHIFTS: [[i64; 3]; 7] = [
        [0, 0, 0],   // tiled
        [0, 1, 0],   // a gap before the second
        [0, -1, 0],  // the second overlaps the first
        [1, 0, 0],   // a gap at the start
        [0, 0, 1],   // a gap before the third
        [0, -2, -5], // overlaps
        [0, 0, 0],   // tiled, then a trailing byte
    ];
    const ORDERS: [[usize; 3]; 6] =
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for order in ORDERS {
        for (layout, shifts) in SHIFTS.iter().enumerate() {
            let mut members = Vec::new();
            let mut cursor = 0i64;
            for (slot, &tensor) in order.iter().enumerate() {
                cursor += shifts[slot];
                let begin = cursor.max(0);
                let end = begin + SIZES[tensor];
                cursor = end;
                members.push(format!(
                    "\"language_model.t{tensor}\":{}",
                    entry(
                        "\"U8\"",
                        &format!("[{}]", SIZES[tensor]),
                        &offsets(begin as u64, end as u64)
                    )
                ));
            }
            let payload = cursor as u64 + u64::from(layout == 6);
            tally.header(&format!("{{{}}}", members.join(",")), payload);
        }
    }
}

/// Tensors without elements before, inside, between, after and past three
/// tensors with data, at every place in the header, and alone. Inside one's
/// data the reader rejects them, as safetensors 0.8 does.
fn empty_tensors(tally: &mut Tally) {
    // The last overflows 64 bits before its 0, which safetensors 0.8 rejects.
    const SHAPES: [&str; 5] = [
        "[0]",
        "[3,0]",
        "[2147483647,2147483647,0]",
        "[0,2147483647,2147483647,2147483647,2147483647]",
        "[2147483647,2147483647,2147483647,0]",
    ];
    const NAMES: [&str; 2] = ["language_model.e", "other.e"];
    let data = [
        format!("\"language_model.a\":{}", entry("\"BF16\"", "[1]", "[0,2]")),
        format!("\"language_model.b\":{}", entry("\"F32\"", "[1]", "[2,6]")),
        format!("\"vision_tower.c\":{}", entry("\"BF16\"", "[2]", "[6,10]")),
    ];
    let mut index = 0;
    for at in [0, 1, 2, 4, 6, 10, 11] {
        for shape in SHAPES {
            for name in NAMES {
                let dtype = if index % 2 == 1 { "\"F32\"" } else { "\"BF16\"" };
                index += 1;
                let empty = format!("\"{name}\":{}", entry(dtype, shape, &offsets(at, at)));
                for place in 0..=data.len() {
                    let mut members: Vec<&str> = data.iter().map(String::as_str).collect();
                    members.insert(place, &empty);
                    tally.header(&format!("{{{}}}", members.join(",")), 10);
                }
            }
        }
    }
    let empty =
        |name: &str, at: u64| format!("\"{name}\":{}", entry("\"F32\"", "[0,8]", &offsets(at, at)));
    // Two at one offset.
    tally.header(
        &format!(
            "{{{},{},{},{},{}}}",
            data[0],
            empty("language_model.e", 2),
            empty("other.f", 2),
            data[1],
            data[2]
        ),
        10,
    );
    // Alone, with and without a payload.
    for payload in [0, 1] {
        for at in [0, 1] {
            tally.header(&format!("{{{}}}", empty("other.e", at)), payload);
            tally.header(
                &format!("{{{},{}}}", empty("language_model.e", at), empty("other.f", 0)),
                payload,
            );
        }
    }
    // Beside a gap and an overlap among the others.
    let gap = format!(
        "{{{},{},\"language_model.b\":{}}}",
        empty("other.e", 3),
        data[0],
        entry("\"F32\"", "[1]", "[3,7]")
    );
    tally.header(&gap, 7);
    let overlap = format!(
        "{{{},{},\"language_model.b\":{}}}",
        empty("other.e", 1),
        data[0],
        entry("\"F32\"", "[1]", "[1,5]")
    );
    tally.header(&overlap, 5);
}

/// Members nothing reads, holding nested values, at every place in an entry
/// and in the header.
fn extras(tally: &mut Tally) {
    const EXTRAS: [&str; 9] = [
        "{}",
        "{\"a\":[1,{\"b\":2}]}",
        "[{}]",
        "[[[]]]",
        "\"s\"",
        "null",
        "{\"dtype\":1}",
        "[{\"shape\":[]},[]]",
        "{\"x\":{\"y\":{}}}",
    ];
    const MEMBERS: [&str; 3] = ["\"dtype\":\"F32\"", "\"shape\":[1]", "\"data_offsets\":[0,4]"];
    for extra in EXTRAS {
        for at in 0..=MEMBERS.len() {
            let mut members = MEMBERS.to_vec();
            let x = format!("\"x\":{extra}");
            members.insert(at, &x);
            let header = format!(
                "{{\"language_model.a\":{{{}}},\"language_model.b\":{}}}",
                members.join(","),
                entry("\"F32\"", "[1]", "[4,8]")
            );
            tally.header(&header, 8);
        }
        // A shape or offset item that is a container.
        tally.header(
            &format!(
                "{{\"language_model.a\":{{\"dtype\":\"F32\",\"shape\":[1,{extra}],\"data_offsets\":[0,4]}}}}"
            ),
            4,
        );
        tally.header(
            &format!(
                "{{\"language_model.a\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,{extra}]}}}}"
            ),
            4,
        );
    }
}

fn base(which: usize) -> (String, u64) {
    match which {
        0 => (
            format!(
                "{{\"__metadata__\":{{\"format\":\"pt\"}},\"language_model.a\":{},\"vision_tower.b\":{},\"other.c\":{}}}",
                entry("\"BF16\"", "[2,3]", "[0,12]"),
                entry("\"F32\"", "[2]", "[12,20]"),
                entry("\"I32\"", "[]", "[20,24]")
            ),
            24,
        ),
        1 => (
            format!(
                "{{\"language_model.x\":{},\"language_model.y\":{}}}",
                entry("\"F16\"", "[1,1,1,1,2]", "[4,8]"),
                entry("\"U8\"", "[4]", "[0,4]")
            ),
            8,
        ),
        3 => (
            format!(
                "{{\"language_model.a\":{},\"other.e\":{},\"language_model.b\":{},\"language_model.e\":{}}}",
                entry("\"BF16\"", "[1]", "[0,2]"),
                entry("\"F32\"", "[0,3]", "[2,2]"),
                entry("\"F32\"", "[1]", "[2,6]"),
                entry("\"BF16\"", "[2,0]", "[6,6]")
            ),
            6,
        ),
        _ => (
            format!(
                "{{\"lora.lora_A.weight\":{},\"__metadata__\":{{\"lora_adapter_metadata\":\"{{}}\"}}}}",
                entry("\"F32\"", "[1]", "[0,4]")
            ),
            4,
        ),
    }
}

fn truncations(tally: &mut Tally) {
    for which in 0..4 {
        let (header, payload) = base(which);
        let whole = file(header.as_bytes(), payload);
        tally.compare(&format!("base {which}"), &whole);
        // The file cut at every byte, its length field unchanged.
        for size in 0..whole.len() {
            tally.compare(&format!("cut {which} at {size}"), &whole[..size]);
        }
        // The header cut at every byte, with a matching length.
        for size in 0..header.len() {
            tally.header(&header[..size], payload);
        }
    }
}

fn mutations(tally: &mut Tally) {
    const ALPHABET: &[u8] = b"0123456789-.eE,:[]{}\" _FIUBabtrx";
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    for which in 0..4 {
        let (base, payload) = base(which);
        for _ in 0..3000 {
            let mut header = base.clone().into_bytes();
            let mut size = payload;
            for _ in 0..1 + random.below(3) {
                let at = random.below(header.len() + 1);
                let c = ALPHABET[random.below(ALPHABET.len())];
                match random.below(5) {
                    0 if at < header.len() => header[at] = c,
                    1 if at < header.len() => {
                        header.remove(at);
                    }
                    0 | 1 => {}
                    2 => header.insert(at, c),
                    3 => {
                        let length = random.below(8);
                        let copy = header[at / 2..(at / 2 + length).min(header.len())].to_vec();
                        header.splice(at..at, copy);
                    }
                    _ => size = (size + random.below(3) as u64) - 1,
                }
            }
            tally.compare(&String::from_utf8_lossy(&header), &file(&header, size));
        }
    }
}

#[test]
fn generated_files_follow_the_rules() {
    let mut tally = Tally::default();
    single_entries(&mut tally);
    metadata(&mut tally);
    headers(&mut tally);
    layouts(&mut tally);
    empty_tensors(&mut tally);
    extras(&mut tally);
    truncations(&mut tally);
    mutations(&mut tally);
    // The counts the frozen copies of the six replaced parsers saw too.
    assert_eq!((tally.files, tally.accepted), (20517, 1888));
    let rejected = [
        (Reason::File, 40),
        (Reason::Length, 773),
        (Reason::Json, 6937),
        (Reason::NotObject, 4),
        (Reason::Metadata, 10),
        (Reason::Entry, 10),
        (Reason::Dtype, 3610),
        (Reason::Layout, 2953),
        (Reason::Dimension, 2123),
        (Reason::Extent, 1373),
        (Reason::Overlap, 73),
        (Reason::Gap, 94),
        (Reason::Trailing, 627),
        (Reason::Empty, 2),
    ];
    assert_eq!(
        tally.rejected,
        rejected.map(|(reason, count)| (reason as u32, count)).into_iter().collect()
    );
}

/// The check above holds a rejection to the fault the file shows.
#[test]
fn explains_only_the_fault_present() {
    let rejection =
        |reason, name: &str| Rejection { reason, name: name.to_owned(), message: String::new() };
    let gap = file(format!("{{\"a\":{}}}", entry("\"U8\"", "[1]", "[1,2]")).as_bytes(), 2);
    assert!(explains(&gap, &rejection(Reason::Gap, "a")));
    for reason in [Reason::Overlap, Reason::Trailing, Reason::Extent, Reason::Json] {
        assert!(!explains(&gap, &rejection(reason, "a")), "{reason:?}");
    }
    let dtype = file(format!("{{\"a\":{}}}", entry("\"Q4\"", "[1]", "[0,1]")).as_bytes(), 1);
    assert!(explains(&dtype, &rejection(Reason::Dtype, "a")));
    assert!(!explains(&dtype, &rejection(Reason::Dtype, "b")));
    assert!(!explains(&dtype, &rejection(Reason::Layout, "a")));
    assert!(explains(&file(b"{", 0), &rejection(Reason::Json, "")));
    assert!(!explains(&file(b"{", 0), &rejection(Reason::Length, "")));
    assert!(explains(&[0; 4], &rejection(Reason::File, "")));
}
