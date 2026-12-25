//! SHA-256 over `gufo_crypto`: the incremental hashers of the `sha256_*`
//! host calls and `crypto::Sha256FileHex`.

use crate::error::{Error, Result, fail};
use gufo_crypto::sha256::Sha256;
use std::io::Read;
use std::path::Path;

/// Lower-case hex of a digest.
pub fn hex(digest: &[u8]) -> Vec<u8> {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    digest
        .iter()
        .flat_map(|byte| [DIGITS[usize::from(byte >> 4)], DIGITS[usize::from(byte & 15)]])
        .collect()
}

/// The hashers a command opened, by index; a finished one is gone.
#[derive(Default)]
pub struct Hashers {
    hashers: Vec<Option<Sha256>>,
}

impl Hashers {
    pub fn begin(&mut self) -> Result<u64> {
        self.hashers.try_reserve(1)?;
        self.hashers.push(Some(Sha256::new()));
        Ok(self.hashers.len() as u64 - 1)
    }

    fn slot(&mut self, hasher: u64) -> Result<&mut Sha256> {
        let slot = usize::try_from(hasher).ok().and_then(|at| self.hashers.get_mut(at));
        slot.and_then(Option::as_mut).ok_or(Error::Internal)
    }

    pub fn update(&mut self, hasher: u64, data: &[u8]) -> Result<()> {
        self.slot(hasher)?.update(data).map_err(|_| Error::Internal)
    }

    pub fn finish(&mut self, hasher: u64) -> Result<Vec<u8>> {
        let digest = self.slot(hasher)?.finish().map_err(|_| Error::Internal)?;
        self.hashers[hasher as usize] = None;
        Ok(hex(&digest))
    }
}

/// `crypto::Sha256FileHex`: the hex digest of a file read in 8 MiB blocks.
pub fn file_hex(path: &Path) -> Result<String> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Err(fail(&[b"cannot open file for SHA-256"]));
    };
    let mut hasher = Sha256::new();
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(8 << 20)?;
    buffer.resize(8 << 20, 0);
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => hasher.update(&buffer[..count]).map_err(|_| Error::Internal)?,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(fail(&[b"cannot read file for SHA-256"])),
        }
    }
    let digest = hasher.finish().map_err(|_| Error::Internal)?;
    String::from_utf8(hex(&digest)).map_err(|_| Error::Internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_testing::TempDir;

    #[test]
    fn hashers_match_the_file_digest() {
        let dir = TempDir::new("sha256");
        let file = dir.join("data");
        std::fs::write(&file, b"abc").unwrap();
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(file_hex(&file).unwrap(), expected);
        let mut hashers = Hashers::default();
        let first = hashers.begin().unwrap();
        hashers.update(first, b"a").unwrap();
        hashers.update(first, b"bc").unwrap();
        assert_eq!(hashers.finish(first).unwrap(), expected.as_bytes());
        assert_eq!(hashers.finish(first), Err(Error::Internal));
        assert_eq!(hashers.update(7, b""), Err(Error::Internal));
        let missing = fail(&[b"cannot open file for SHA-256"]);
        assert_eq!(file_hex(&dir.join("missing")).unwrap_err(), missing);
    }
}
