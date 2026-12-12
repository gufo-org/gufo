//! Little-endian fields, written and read in order.

pub struct Writer(pub Vec<u8>);

impl Writer {
    /// Reserves `bytes` up front: a request's frame can be a gigabyte, and
    /// running out of memory must fail the frame, not abort the process.
    pub fn with_capacity(bytes: usize) -> crate::error::Result<Self> {
        let mut out = Vec::new();
        out.try_reserve_exact(bytes).map_err(|_| crate::error::Error::Memory)?;
        Ok(Self(out))
    }

    /// Reserves `bytes` more.
    pub fn reserve(&mut self, bytes: usize) -> crate::error::Result<()> {
        self.0.try_reserve(bytes).map_err(|_| crate::error::Error::Memory)
    }

    pub fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub fn bytes(&mut self, value: &[u8]) {
        self.0.extend_from_slice(value);
    }

    /// A length-prefixed byte string. Callers bound `value` below 4 GiB.
    pub fn string(&mut self, value: &[u8]) {
        self.u32(value.len() as u32);
        self.bytes(value);
    }
}

/// Reads fields from a payload; every read returns `None` past its end.
pub struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.at
    }

    pub fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        if self.remaining() < len {
            return None;
        }
        let taken = &self.data[self.at..self.at + len];
        self.at += len;
        Some(taken)
    }

    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    pub fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    pub fn string(&mut self) -> Option<&'a [u8]> {
        let len = self.u32()? as usize;
        self.take(len)
    }
}
