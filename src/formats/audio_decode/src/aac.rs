//! HE-AAC as its AAC-LC core. Symphonia's AAC decoder has no spectral band
//! replication or parametric stereo and refuses a stream whose
//! AudioSpecificConfig (ISO/IEC 14496-3, 1.6.2.1) announces them, explicitly
//! (object type 5 or 29) or through the backward-compatible extension
//! (sync 0x2b7). The core decodes on its own, at half the output rate and
//! with the core's bandwidth, as a decoder without SBR plays it; a stream
//! that signals SBR only inside its packets already decodes this way.

const AOT_LC: u32 = 2;
const AOT_SBR: u32 = 5;
const AOT_PS: u32 = 29;
const SYNC_EXTENSION: u32 = 0x2b7;
const FREQUENCY_ESCAPE: u32 = 15;

/// The AudioSpecificConfig of the AAC-LC core of `config`, when `config`
/// announces SBR or PS over AAC-LC; `None` otherwise.
pub fn core_config(config: &[u8]) -> Option<Vec<u8>> {
    let mut bits = Bits { bytes: config, at: 0 };
    let mut object_type = bits.object_type()?;
    let frequency = bits.frequency()?;
    let channels = bits.read(4)?;
    let explicit = object_type == AOT_SBR || object_type == AOT_PS;
    if explicit {
        bits.frequency()?;
        object_type = bits.object_type()?;
    }
    if object_type != AOT_LC {
        return None;
    }
    // GASpecificConfig: frameLengthFlag, dependsOnCoreCoder, extensionFlag.
    let ga = bits.read(3)?;
    if ga & 0b011 != 0 {
        return None;
    }
    if !explicit && bits.read(11) != Some(SYNC_EXTENSION) {
        return None;
    }
    let mut out = Writer::default();
    out.write(AOT_LC, 5);
    match frequency {
        Frequency::Index(index) => out.write(index, 4),
        Frequency::Explicit(hz) => {
            out.write(FREQUENCY_ESCAPE, 4);
            out.write(hz, 24);
        }
    }
    out.write(channels, 4);
    out.write(ga, 3);
    Some(out.finish())
}

#[derive(Debug, Clone, Copy)]
enum Frequency {
    Index(u32),
    Explicit(u32),
}

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, count: usize) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            let byte = *self.bytes.get(self.at / 8)?;
            value = value << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(value)
    }

    fn object_type(&mut self) -> Option<u32> {
        match self.read(5)? {
            31 => Some(32 + self.read(6)?),
            object_type => Some(object_type),
        }
    }

    fn frequency(&mut self) -> Option<Frequency> {
        match self.read(4)? {
            FREQUENCY_ESCAPE => Some(Frequency::Explicit(self.read(24)?)),
            index => Some(Frequency::Index(index)),
        }
    }
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    bits: usize,
}

impl Writer {
    fn write(&mut self, value: u32, count: usize) {
        for bit in (0..count).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= ((value >> bit & 1) as u8) << (7 - self.bits % 8);
            self.bits += 1;
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(fields: &[(u32, usize)]) -> Vec<u8> {
        let mut out = Writer::default();
        for &(value, count) in fields {
            out.write(value, count);
        }
        out.finish()
    }

    /// AAC-LC at 22.05 kHz (index 7), mono.
    const CORE: [u8; 2] = [0x13, 0x88];

    #[test]
    fn explicit_sbr_and_ps() {
        assert_eq!(config(&[(2, 5), (7, 4), (1, 4), (0, 3)]), CORE);
        // HE-AAC: SBR at 44.1 kHz (index 4) over the core.
        let he = config(&[(5, 5), (7, 4), (1, 4), (4, 4), (2, 5), (0, 3)]);
        assert_eq!(core_config(&he).unwrap(), CORE);
        // HE-AAC v2 over a mono core.
        let v2 = config(&[(29, 5), (7, 4), (1, 4), (4, 4), (2, 5), (0, 3)]);
        assert_eq!(core_config(&v2).unwrap(), CORE);
        // A 960-sample frame length is kept for the decoder to refuse.
        let he960 = config(&[(5, 5), (7, 4), (1, 4), (4, 4), (2, 5), (4, 3)]);
        assert_eq!(core_config(&he960).unwrap(), [0x13, 0x8c]);
    }

    #[test]
    fn backward_compatible_extension() {
        // LC, then sync 0x2b7, SBR, sbrPresentFlag and the output rate.
        let compatible =
            config(&[(2, 5), (7, 4), (1, 4), (0, 3), (0x2b7, 11), (5, 5), (1, 1), (4, 4)]);
        assert_eq!(core_config(&compatible).unwrap(), CORE);
        // An explicit 24-bit core rate.
        let explicit = config(&[(5, 5), (15, 4), (22_050, 24), (2, 4), (4, 4), (2, 5), (0, 3)]);
        let expected = config(&[(2, 5), (15, 4), (22_050, 24), (2, 4), (0, 3)]);
        assert_eq!(core_config(&explicit).unwrap(), expected);
    }

    #[test]
    fn leaves_other_configs_alone() {
        assert_eq!(core_config(&CORE), None, "plain AAC-LC");
        assert_eq!(core_config(&[0x13, 0x88, 0x12, 0x34]), None, "no sync word");
        // SBR over AAC Main, and over an object type escape.
        assert_eq!(core_config(&config(&[(5, 5), (7, 4), (1, 4), (4, 4), (1, 5), (0, 3)])), None);
        assert_eq!(core_config(&config(&[(31, 5), (3, 6), (7, 4), (1, 4), (0, 3)])), None);
        // dependsOnCoreCoder.
        assert_eq!(core_config(&config(&[(5, 5), (7, 4), (1, 4), (4, 4), (2, 5), (2, 3)])), None);
        for len in 0..4 {
            let he = config(&[(5, 5), (7, 4), (1, 4), (4, 4), (2, 5), (0, 3)]);
            assert_eq!(core_config(&he[..len]), None, "{len} bytes");
        }
    }
}
