//! The transport offer of rank 1 and rank 0's decision, which cross the
//! proven control connection as the payloads of bulk frames. Both are fixed
//! records of zero-padded fields: a text longer than its field is cut.

use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};

/// The bulk frame kind that carries either record, `TpBulkKind::kHello`.
pub const FRAME_KIND: u32 = 1;
pub const MAX_DEVICES: usize = 16;
/// A verbs device name or node description with its terminator
/// (`IB_DEVICE_NAME_MAX`, `IB_DEVICE_NODE_DESC_MAX`).
pub const NAME_BYTES: usize = 64;
const TEXT_BYTES: usize = 512;
const DEVICE_BYTES: usize = 2 * NAME_BYTES + 8;
pub const OFFER_BYTES: usize = 16 + NAME_BYTES + TEXT_BYTES + MAX_DEVICES * DEVICE_BYTES;
pub const DECISION_BYTES: usize = 16 + 2 * NAME_BYTES + TEXT_BYTES;
const OFFER_MAGIC: u32 = u32::from_le_bytes(*b"GTPO");
const DECISION_MAGIC: u32 = u32::from_le_bytes(*b"GTPD");

/// What carries the control messages once the ranks are paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Tcp,
    Rdma,
}

/// One verbs device of a rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Device {
    pub name: Vec<u8>,
    pub node_desc: Vec<u8>,
    /// Whether the device's TP port is active.
    pub active: bool,
}

/// What a rank brings to the choice of the transport.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Offer {
    /// Its `--tp-transport`, if given.
    pub transport: Option<Transport>,
    /// Its `--tp-rdma-device`, or nothing.
    pub rdma_device: Vec<u8>,
    pub devices: Vec<Device>,
    /// Why the devices could not be listed; empty when they were.
    pub devices_error: Vec<u8>,
}

/// Rank 0's choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub transport: Transport,
    /// RDMA: the device of rank 0 and of rank 1.
    pub rdma_device: [Vec<u8>; 2],
    /// RDMA: chosen by cable rather than as named.
    pub by_cable: bool,
    /// The pair cannot start, and `text` says why.
    pub failed: bool,
    /// Otherwise why TCP was chosen.
    pub text: Vec<u8>,
}

fn code(transport: Option<Transport>) -> u32 {
    match transport {
        None => 0,
        Some(Transport::Tcp) => 1,
        Some(Transport::Rdma) => 2,
    }
}

fn transport(code: u32) -> Option<Option<Transport>> {
    match code {
        0 => Some(None),
        1 => Some(Some(Transport::Tcp)),
        2 => Some(Some(Transport::Rdma)),
        _ => None,
    }
}

/// Writes `text` into a field of `size` bytes, the last of which stays zero.
fn field(out: &mut Writer, text: &[u8], size: usize) {
    let text = &text[..text.len().min(size - 1)];
    out.bytes(text);
    out.bytes(&[0; TEXT_BYTES][..size - text.len()]);
}

/// Reads a field up to its first zero.
fn text(read: &mut Reader, size: usize) -> Option<Vec<u8>> {
    let field = read.take(size)?;
    Some(field.split(|&byte| byte == 0).next().unwrap_or_default().to_vec())
}

fn device(read: &mut Reader) -> Option<Device> {
    let device = Device {
        name: text(read, NAME_BYTES)?,
        node_desc: text(read, NAME_BYTES)?,
        active: read.u32()? != 0,
    };
    read.u32()?;
    Some(device)
}

fn unexpected() -> Error {
    Error::invalid("unexpected TP transport frame")
}

/// Devices past `MAX_DEVICES` are left out.
pub fn encode_offer(offer: &Offer) -> Vec<u8> {
    let devices = &offer.devices[..offer.devices.len().min(MAX_DEVICES)];
    let mut out = Writer(Vec::with_capacity(OFFER_BYTES));
    out.u32(OFFER_MAGIC);
    out.u32(code(offer.transport));
    out.u32(devices.len() as u32);
    out.u32(0);
    field(&mut out, &offer.rdma_device, NAME_BYTES);
    field(&mut out, &offer.devices_error, TEXT_BYTES);
    for device in devices {
        field(&mut out, &device.name, NAME_BYTES);
        field(&mut out, &device.node_desc, NAME_BYTES);
        out.u32(device.active.into());
        out.u32(0);
    }
    out.0.resize(OFFER_BYTES, 0);
    out.0
}

pub fn decode_offer(payload: &[u8]) -> Result<Offer> {
    let mut read = Reader::new(payload);
    if payload.len() != OFFER_BYTES || read.u32() != Some(OFFER_MAGIC) {
        return Err(unexpected());
    }
    let mut decode = || {
        let transport = transport(read.u32()?)?;
        let count = read.u32().filter(|&count| count as usize <= MAX_DEVICES)?;
        read.u32()?;
        Some(Offer {
            transport,
            rdma_device: text(&mut read, NAME_BYTES)?,
            devices_error: text(&mut read, TEXT_BYTES)?,
            devices: (0..count).map(|_| device(&mut read)).collect::<Option<_>>()?,
        })
    };
    decode().ok_or_else(|| Error::invalid("TP rank 1 sent an invalid transport offer"))
}

pub fn encode_decision(decision: &Decision) -> Vec<u8> {
    let mut out = Writer(Vec::with_capacity(DECISION_BYTES));
    out.u32(DECISION_MAGIC);
    out.u32(decision.failed.into());
    out.u32(code(Some(decision.transport)));
    out.u32(decision.by_cable.into());
    for device in &decision.rdma_device {
        field(&mut out, device, NAME_BYTES);
    }
    field(&mut out, &decision.text, TEXT_BYTES);
    out.0
}

pub fn decode_decision(payload: &[u8]) -> Result<Decision> {
    let mut read = Reader::new(payload);
    if payload.len() != DECISION_BYTES || read.u32() != Some(DECISION_MAGIC) {
        return Err(unexpected());
    }
    let mut decode = || {
        let failed = read.u32().filter(|&failed| failed <= 1)? != 0;
        Some(Decision {
            failed,
            transport: transport(read.u32()?)??,
            by_cable: read.u32()? != 0,
            rdma_device: [text(&mut read, NAME_BYTES)?, text(&mut read, NAME_BYTES)?],
            text: text(&mut read, TEXT_BYTES)?,
        })
    };
    decode().ok_or_else(|| Error::invalid("TP rank 0 sent an invalid transport decision"))
}
