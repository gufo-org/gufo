//! A receive queue's description, sent over the bootstrap connection before
//! frames move to an RDMA link.

use crate::abi::GufoTpLinkInfo;
use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};

const BYTES: usize = 48;
pub const MAX_SLOTS: u32 = 1024;
pub const MIN_SLOT_BYTES: u32 = 4 << 10;
pub const MAX_SLOT_BYTES: u32 = 16 << 20;

pub fn validate(info: &GufoTpLinkInfo) -> Result<()> {
    if info.qp_number > 0xff_ffff
        || info.packet_sequence > 0xff_ffff
        || !(2..=MAX_SLOTS).contains(&info.slots)
        || !(MIN_SLOT_BYTES..=MAX_SLOT_BYTES).contains(&info.slot_bytes)
        || !info.slot_bytes.is_power_of_two()
        || !(1..=5).contains(&info.mtu)
        || info.credit_address == 0
        || !info.credit_address.is_multiple_of(8)
    {
        return Err(Error::invalid("TP link description is invalid"));
    }
    Ok(())
}

pub fn encode(info: &GufoTpLinkInfo, out: &mut Writer) -> Result<()> {
    validate(info)?;
    out.bytes(&info.gid);
    for value in [info.qp_number, info.packet_sequence, info.slots, info.slot_bytes, info.mtu] {
        out.u32(value);
    }
    out.u64(info.credit_address);
    out.u32(info.credit_key);
    Ok(())
}

pub fn decode(payload: &[u8]) -> Result<GufoTpLinkInfo> {
    let mut read = Reader::new(payload);
    let info = (|| {
        Some(GufoTpLinkInfo {
            gid: read.take(16)?.try_into().ok()?,
            qp_number: read.u32()?,
            packet_sequence: read.u32()?,
            slots: read.u32()?,
            slot_bytes: read.u32()?,
            mtu: read.u32()?,
            credit_address: read.u64()?,
            credit_key: read.u32()?,
        })
    })();
    match info {
        Some(info) if payload.len() == BYTES => {
            validate(&info)?;
            Ok(info)
        }
        _ => Err(Error::invalid("TP link description is invalid")),
    }
}
