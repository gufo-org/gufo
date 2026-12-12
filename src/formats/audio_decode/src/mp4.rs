//! The edit list of an MP4 (ISO/IEC 14496-12) track, which symphonia's
//! demuxer does not apply. Encoders mark the AAC priming and Opus pre-skip
//! with the first edit's media time, and the end padding with its duration.

/// The part of a track to play, in its media timescale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edit {
    /// The media timescale, in units per second; never 0.
    pub timescale: u32,
    /// Units to drop from the start of the media.
    pub start: u64,
    /// Units to play from `start`; `None` plays to the end, as an edit of
    /// duration 0 in a fragmented file does.
    pub length: Option<u64>,
}

impl Edit {
    /// `units` of this timescale at `rate`.
    pub fn scale(&self, units: u64, rate: u32) -> u64 {
        rescale(units, self.timescale, rate)
    }
}

/// `units` at `from` units per second in units of `to`, rounded to nearest
/// as FFmpeg rescales edit durations; `from` is not 0.
fn rescale(units: u64, from: u32, to: u32) -> u64 {
    if from == to {
        return units;
    }
    let scaled = (u128::from(units) * u128::from(to) + u128::from(from / 2)) / u128::from(from);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// The single edit of track `track_id` in `bytes`. Leading empty edits (a
/// presentation delay) are skipped. `None` when the track has no edit list,
/// an edit plays at a rate other than 1, more than one edit plays media, or
/// the boxes are malformed: the whole track then plays.
pub fn edit(bytes: &[u8], track_id: u32) -> Option<Edit> {
    let moov = boxes(bytes).find(|(kind, _)| kind == b"moov")?.1;
    let movie_timescale = full_box(child(moov, b"mvhd")?).map(|(version, body)| {
        let at = if version == 1 { 16 } else { 8 };
        read_u32(body, at)
    })??;
    boxes(moov).filter(|(kind, _)| kind == b"trak").find_map(|(_, trak)| {
        let (version, tkhd) = full_box(child(trak, b"tkhd")?)?;
        let id = read_u32(tkhd, if version == 1 { 16 } else { 8 })?;
        if id != track_id {
            return None;
        }
        Some(track_edit(trak, movie_timescale))
    })?
}

fn track_edit(trak: &[u8], movie_timescale: u32) -> Option<Edit> {
    let (version, mdhd) = full_box(child(child(trak, b"mdia")?, b"mdhd")?)?;
    let timescale = read_u32(mdhd, if version == 1 { 16 } else { 8 })?;
    let (version, elst) = full_box(child(child(trak, b"edts")?, b"elst")?)?;
    if timescale == 0 || movie_timescale == 0 {
        return None;
    }
    let count = read_u32(elst, 0)? as usize;
    let size = if version == 1 { 20 } else { 12 };
    let entries = elst.get(4..)?;
    if entries.len() / size < count {
        return None;
    }
    let mut played = entries.chunks_exact(size).take(count).filter_map(|entry| {
        let (duration, time, rate) = if version == 1 {
            (read_u64(entry, 0)?, read_u64(entry, 8)? as i64, read_u32(entry, 16)?)
        } else {
            (
                u64::from(read_u32(entry, 0)?),
                i64::from(read_u32(entry, 4)? as i32),
                read_u32(entry, 8)?,
            )
        };
        // An empty edit, media time -1, delays the presentation.
        (time != -1).then_some((duration, time, rate))
    });
    let (duration, time, rate) = played.next()?;
    // Rate 1.0 in 16.16 fixed point.
    if played.next().is_some() || time < 0 || rate != 0x0001_0000 {
        return None;
    }
    let length = (duration != 0).then(|| rescale(duration, movie_timescale, timescale));
    Some(Edit { timescale, start: time as u64, length })
}

/// The payload of the first child box of `kind` in `parent`.
fn child<'a>(parent: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(parent).find(|(k, _)| k == kind).map(|(_, payload)| payload)
}

/// The version and the payload after the version and flags of a full box.
fn full_box(payload: &[u8]) -> Option<(u8, &[u8])> {
    Some((*payload.first()?, payload.get(4..)?))
}

/// Whether the movie fragments in `bytes` stay within it: their track runs
/// declare no more samples in all than the file has bytes, and every run's
/// data starts inside the file. Symphonia's demuxer loops once per declared
/// sample while it reads a run, about 2.6 s for a run of 2^32 samples, and
/// panics on a run that points far outside the file.
pub fn fragments_fit(bytes: &[u8]) -> bool {
    let len = bytes.len() as u64;
    let mut samples = 0u64;
    for (start, _, moof) in boxes_at(bytes).filter(|(_, kind, _)| kind == b"moof") {
        for (_, traf) in boxes(moof).filter(|(kind, _)| kind == b"traf") {
            let Some(tfhd) = child(traf, b"tfhd") else { continue };
            // tfhd: base-data-offset-present (0x1), else the moof is the base.
            let base = match flags(tfhd) {
                Some(flags) if flags & 1 != 0 => read_u64(tfhd, 8),
                Some(_) => Some(start as u64),
                None => None,
            };
            let Some(base) = base else { continue };
            if base > len {
                return false;
            }
            for (_, trun) in boxes(traf).filter(|(kind, _)| kind == b"trun") {
                let Some(count) = read_u32(trun, 4) else { continue };
                samples += u64::from(count);
                // trun: data-offset-present (0x1), a signed offset from the base.
                if flags(trun).is_some_and(|flags| flags & 1 != 0) {
                    let Some(offset) = read_u32(trun, 8) else { continue };
                    let at = i128::from(base) + i128::from(offset as i32);
                    if !(0..=i128::from(len)).contains(&at) {
                        return false;
                    }
                }
            }
        }
    }
    samples <= len
}

/// The 24 flag bits of a full box.
fn flags(payload: &[u8]) -> Option<u32> {
    read_u32(payload, 0).map(|word| word & 0x00ff_ffff)
}

/// The boxes in `bytes` as (type, payload), up to the first malformed one.
/// A box of size 0 extends to the end.
fn boxes(bytes: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    boxes_at(bytes).map(|(_, kind, payload)| (kind, payload))
}

/// `boxes`, with the offset of each box in `bytes`.
fn boxes_at(bytes: &[u8]) -> impl Iterator<Item = (usize, [u8; 4], &[u8])> {
    let mut rest = bytes;
    let mut at = 0;
    std::iter::from_fn(move || {
        let size = read_u32(rest, 0)?;
        let kind: [u8; 4] = rest.get(4..8)?.try_into().ok()?;
        let (header, size) = match size {
            0 => (8, rest.len() as u64),
            1 => (16, read_u64(rest, 8)?),
            size => (8, u64::from(size)),
        };
        let size = usize::try_from(size).ok().filter(|&size| size >= header && size <= rest.len());
        let Some(size) = size else {
            rest = &[];
            return None;
        };
        let payload = &rest[header..size];
        rest = &rest[size..];
        let start = at;
        at += size;
        Some((start, kind, payload))
    })
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(payload);
        out
    }

    /// A full box of `version` with `fields` after the version and flags.
    fn full(kind: &[u8; 4], version: u8, fields: &[u8]) -> Vec<u8> {
        let mut payload = vec![version, 0, 0, 0];
        payload.extend(fields);
        mp4_box(kind, &payload)
    }

    /// mvhd, tkhd or mdhd version 0: creation and modification times, then
    /// `value` (timescale or track ID) and 0.
    fn header(kind: &[u8; 4], value: u32) -> Vec<u8> {
        let mut fields = vec![0; 8];
        fields.extend(value.to_be_bytes());
        fields.extend([0; 4]);
        full(kind, 0, &fields)
    }

    /// Version 0 elst entries: (duration, media time, rate).
    fn elst(entries: &[(u32, i32, u32)]) -> Vec<u8> {
        let mut fields = (entries.len() as u32).to_be_bytes().to_vec();
        for &(duration, time, rate) in entries {
            fields.extend(duration.to_be_bytes());
            fields.extend(time.to_be_bytes());
            fields.extend(rate.to_be_bytes());
        }
        full(b"elst", 0, &fields)
    }

    fn trak(id: u32, timescale: u32, elst: Option<Vec<u8>>) -> Vec<u8> {
        let mut payload = header(b"tkhd", id);
        if let Some(elst) = elst {
            payload.extend(mp4_box(b"edts", &elst));
        }
        payload.extend(mp4_box(b"mdia", &header(b"mdhd", timescale)));
        mp4_box(b"trak", &payload)
    }

    fn file(movie_timescale: u32, traks: &[Vec<u8>]) -> Vec<u8> {
        let mut moov = header(b"mvhd", movie_timescale);
        for trak in traks {
            moov.extend(trak);
        }
        let mut out = mp4_box(b"ftyp", b"M4A \0\0\0\0");
        out.extend(mp4_box(b"mdat", &[0; 16]));
        out.extend(mp4_box(b"moov", &moov));
        out
    }

    const ONE: u32 = 0x0001_0000;

    #[test]
    fn reads_the_priming_edit() {
        let bytes = file(44_100, &[trak(1, 44_100, Some(elst(&[(441_000, 1024, ONE)])))]);
        let edit = edit(&bytes, 1).unwrap();
        assert_eq!(edit, Edit { timescale: 44_100, start: 1024, length: Some(441_000) });
        assert_eq!(edit.scale(1024, 48_000), 1115);
        assert_eq!(super::edit(&bytes, 2), None);
    }

    #[test]
    fn scales_the_duration_to_the_media_timescale() {
        // 10,000 ms; 2112 is Apple's AAC priming.
        let bytes = file(
            1000,
            &[
                trak(1, 90_000, None),
                trak(2, 44_100, Some(elst(&[(500, -1, ONE), (10_000, 2112, ONE)]))),
            ],
        );
        let edit = edit(&bytes, 2).unwrap();
        assert_eq!(edit, Edit { timescale: 44_100, start: 2112, length: Some(441_000) });
        assert_eq!(super::edit(&bytes, 1), None, "no edit list");
    }

    #[test]
    fn version_1_and_unbounded_edits() {
        let mut fields = 1u32.to_be_bytes().to_vec();
        fields.extend(0u64.to_be_bytes());
        fields.extend(312i64.to_be_bytes());
        fields.extend(ONE.to_be_bytes());
        let bytes = file(48_000, &[trak(7, 48_000, Some(full(b"elst", 1, &fields)))]);
        assert_eq!(edit(&bytes, 7), Some(Edit { timescale: 48_000, start: 312, length: None }));
    }

    #[test]
    fn plays_everything_without_a_single_plain_edit() {
        for entries in [
            vec![(100, 0, ONE), (100, 200, ONE)],
            vec![(100, 0, ONE / 2)],
            vec![(100, -5, ONE)],
            vec![(100, -1, ONE)],
            vec![],
        ] {
            let bytes = file(1000, &[trak(1, 1000, Some(elst(&entries)))]);
            assert_eq!(edit(&bytes, 1), None, "{entries:?}");
        }
        assert_eq!(edit(&file(0, &[trak(1, 1000, Some(elst(&[(1, 0, ONE)])))]), 1), None);
        assert_eq!(edit(&file(1000, &[trak(1, 0, Some(elst(&[(1, 0, ONE)])))]), 1), None);
    }

    #[test]
    fn rejects_malformed_boxes() {
        let bytes = file(1000, &[trak(1, 1000, Some(elst(&[(100, 10, ONE)])))]);
        assert!(edit(&bytes, 1).is_some());
        // Every truncation, and an entry count past the box.
        for len in 0..bytes.len() {
            assert_eq!(edit(&bytes[..len], 1), None, "{len} bytes");
        }
        let mut bytes = file(1000, &[trak(1, 1000, Some(elst(&[(100, 10, ONE)])))]);
        let count = bytes.windows(4).position(|w| w == b"elst").unwrap() + 8;
        bytes[count + 3] = 2;
        assert_eq!(edit(&bytes, 1), None);
        // A 64-bit size, and a last box of size 0.
        let moov = file(1000, &[trak(1, 1000, Some(elst(&[(100, 10, ONE)])))]);
        let at = moov.windows(4).position(|w| w == b"moov").unwrap() - 4;
        let mut large = moov[..at].to_vec();
        large.extend(1u32.to_be_bytes());
        large.extend(b"moov");
        large.extend(((moov.len() - at + 8) as u64).to_be_bytes());
        large.extend(&moov[at + 8..]);
        assert!(edit(&large, 1).is_some());
        let mut open = moov.clone();
        open[at..at + 4].copy_from_slice(&[0; 4]);
        assert!(edit(&open, 1).is_some());
    }

    /// A fragmented file: one moof whose track run of `count` samples has
    /// `data_offset` from the base, which tfhd gives as `base` or, without
    /// it, is the moof; then 64 bytes of media data.
    fn fragmented(base: Option<u64>, count: u32, data_offset: Option<i32>) -> Vec<u8> {
        let mut tfhd = 1u32.to_be_bytes().to_vec();
        tfhd.extend(base.map(u64::to_be_bytes).unwrap_or_default());
        let mut trun = count.to_be_bytes().to_vec();
        trun.extend(data_offset.map(i32::to_be_bytes).unwrap_or_default());
        let mut traf = full(b"tfhd", 0, &tfhd);
        traf[11] = u8::from(base.is_some());
        let mut run = full(b"trun", 0, &trun);
        run[11] = u8::from(data_offset.is_some());
        traf.extend(run);
        let mut moof = header(b"mfhd", 1);
        moof.extend(mp4_box(b"traf", &traf));
        let mut out = file(48_000, &[trak(1, 48_000, None)]);
        out.extend(mp4_box(b"moof", &moof));
        out.extend(mp4_box(b"mdat", &[0; 64]));
        out
    }

    #[test]
    fn fragments_stay_in_the_file() {
        assert!(fragments_fit(&file(1000, &[trak(1, 1000, None)])), "not fragmented");
        assert!(fragments_fit(&fragmented(None, 8, Some(100))));
        assert!(fragments_fit(&fragmented(Some(64), 8, Some(-64))));
        assert!(fragments_fit(&fragmented(None, 8, None)));
        // More samples than bytes: symphonia loops once per sample.
        assert!(!fragments_fit(&fragmented(None, u32::MAX, Some(100))));
        let len = fragmented(None, 0, None).len() as u32;
        assert!(fragments_fit(&fragmented(None, len, None)));
        assert!(!fragments_fit(&fragmented(None, len + 1, None)));
        // Data before the file, past its end, or a base past its end.
        assert!(!fragments_fit(&fragmented(Some(0), 8, Some(-1))));
        assert!(!fragments_fit(&fragmented(None, 8, Some(i32::MAX))));
        assert!(!fragments_fit(&fragmented(Some(u64::MAX - 8), 8, Some(16))));
        assert!(!fragments_fit(&fragmented(Some(1 << 40), 8, None)));
    }
}
