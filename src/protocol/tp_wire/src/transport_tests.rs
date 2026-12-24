//! The transport records against bytes captured from the C++ encoder that this
//! crate replaced, including padding, field order and cut texts.

use crate::transport::*;

/// A captured record, with long runs of one byte written as such.
enum Part {
    Bytes(&'static [u8]),
    Run(u8, usize),
}
use Part::{Bytes, Run};

fn captured(parts: &[Part]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Bytes(bytes) => out.extend_from_slice(bytes),
            Run(byte, count) => out.resize(out.len() + count, *byte),
        }
    }
    out
}

const OFFER_EMPTY: &[Part] = &[Bytes(b"GTPO"), Run(0x00, 2764)];

const OFFER_DEVICES: &[Part] = &[
    Bytes(b"GTPO\x02\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00usb4_rdma1"),
    Run(0x00, 566),
    Bytes(b"usb4_rdma0"),
    Run(0x00, 54),
    Bytes(b"tbv l=aa r=bb"),
    Run(0x00, 51),
    Bytes(b"\x01\x00\x00\x00\x00\x00\x00\x00usb4_rdma1"),
    Run(0x00, 2030),
];

const OFFER_LONG: &[Part] = &[
    Bytes(b"GTPO\x01\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x64, 63),
    Bytes(b"\x00"),
    Run(0x65, 511),
    Bytes(b"\x00"),
    Run(0x61, 63),
    Bytes(b"\x00"),
    Run(0x41, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x62, 63),
    Bytes(b"\x00"),
    Run(0x42, 63),
    Run(0x00, 9),
    Run(0x63, 63),
    Bytes(b"\x00"),
    Run(0x43, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x64, 63),
    Bytes(b"\x00"),
    Run(0x44, 63),
    Run(0x00, 9),
    Run(0x65, 63),
    Bytes(b"\x00"),
    Run(0x45, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x66, 63),
    Bytes(b"\x00"),
    Run(0x46, 63),
    Run(0x00, 9),
    Run(0x67, 63),
    Bytes(b"\x00"),
    Run(0x47, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x68, 63),
    Bytes(b"\x00"),
    Run(0x48, 63),
    Run(0x00, 9),
    Run(0x69, 63),
    Bytes(b"\x00"),
    Run(0x49, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x6a, 63),
    Bytes(b"\x00"),
    Run(0x4a, 63),
    Run(0x00, 9),
    Run(0x6b, 63),
    Bytes(b"\x00"),
    Run(0x4b, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x6c, 63),
    Bytes(b"\x00"),
    Run(0x4c, 63),
    Run(0x00, 9),
    Run(0x6d, 63),
    Bytes(b"\x00"),
    Run(0x4d, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x6e, 63),
    Bytes(b"\x00"),
    Run(0x4e, 63),
    Run(0x00, 9),
    Run(0x6f, 63),
    Bytes(b"\x00"),
    Run(0x4f, 63),
    Bytes(b"\x00\x01\x00\x00\x00\x00\x00\x00\x00"),
    Run(0x70, 63),
    Bytes(b"\x00"),
    Run(0x50, 63),
    Run(0x00, 9),
];

const DECISION_TCP: &[Part] = &[
    Bytes(b"GTPD\x00\x00\x00\x00\x01"),
    Run(0x00, 135),
    Bytes(b"--tp-transport tcp"),
    Run(0x00, 494),
];

const DECISION_RDMA: &[Part] = &[
    Bytes(b"GTPD\x00\x00\x00\x00\x02\x00\x00\x00\x01\x00\x00\x00usb4_rdma1"),
    Run(0x00, 54),
    Bytes(b"usb4_rdma3"),
    Run(0x00, 566),
];

const DECISION_ERROR: &[Part] =
    &[Bytes(b"GTPD\x01\x00\x00\x00\x01"), Run(0x00, 135), Run(0x78, 511), Bytes(b"\x00")];

fn device(name: &[u8], node_desc: &[u8], active: bool) -> Device {
    Device { name: name.to_vec(), node_desc: node_desc.to_vec(), active }
}

#[test]
fn offers_match_the_captured_records() {
    let empty = Offer::default();
    let devices = Offer {
        transport: Some(Transport::Rdma),
        rdma_device: b"usb4_rdma1".to_vec(),
        devices: vec![
            device(b"usb4_rdma0", b"tbv l=aa r=bb", true),
            device(b"usb4_rdma1", b"", false),
        ],
        devices_error: Vec::new(),
    };
    for (offer, bytes) in [(empty, OFFER_EMPTY), (devices, OFFER_DEVICES)] {
        assert_eq!(encode_offer(&offer), captured(bytes));
        assert_eq!(decode_offer(&captured(bytes)).expect("offer"), offer);
    }
    // Twenty devices and texts that their fields cannot hold.
    let named = |count: usize, length: usize| Offer {
        transport: Some(Transport::Tcp),
        rdma_device: vec![b'd'; length.min(80)],
        devices: (0..count as u8)
            .map(|at| device(&vec![b'a' + at; length], &vec![b'A' + at; length], at % 2 == 0))
            .collect(),
        devices_error: vec![b'e'; if length == 63 { 511 } else { 600 }],
    };
    assert_eq!(encode_offer(&named(20, 70)), captured(OFFER_LONG));
    assert_eq!(decode_offer(&captured(OFFER_LONG)).expect("offer"), named(16, 63));
}

#[test]
fn decisions_match_the_captured_records() {
    let tcp = Decision {
        transport: Transport::Tcp,
        rdma_device: Default::default(),
        by_cable: false,
        failed: false,
        text: b"--tp-transport tcp".to_vec(),
    };
    let rdma = Decision {
        transport: Transport::Rdma,
        rdma_device: [b"usb4_rdma1".to_vec(), b"usb4_rdma3".to_vec()],
        by_cable: true,
        failed: false,
        text: Vec::new(),
    };
    let failed = |length| Decision { failed: true, text: vec![b'x'; length], ..tcp.clone() };
    for (decision, bytes) in [(&tcp, DECISION_TCP), (&rdma, DECISION_RDMA)] {
        assert_eq!(encode_decision(decision), captured(bytes));
        assert_eq!(&decode_decision(&captured(bytes)).expect("decision"), decision);
    }
    assert_eq!(encode_decision(&failed(600)), captured(DECISION_ERROR));
    assert_eq!(decode_decision(&captured(DECISION_ERROR)).expect("decision"), failed(511));
}

#[test]
fn malformed_records_are_refused() {
    let changed = |bytes: &[Part], at: usize, value: u8| {
        let mut bytes = captured(bytes);
        bytes[at] = value;
        bytes
    };
    let offer = |bytes: &[u8]| decode_offer(bytes).unwrap_err().message().to_owned();
    let decision = |bytes: &[u8]| decode_decision(bytes).unwrap_err().message().to_owned();
    let unexpected = "unexpected TP transport frame";
    assert_eq!(offer(&captured(OFFER_EMPTY)[1..]), unexpected);
    assert_eq!(offer(&captured(DECISION_TCP)), unexpected);
    assert_eq!(offer(&changed(OFFER_EMPTY, 3, b'D')), unexpected);
    let invalid = "TP rank 1 sent an invalid transport offer";
    assert_eq!(offer(&changed(OFFER_EMPTY, 4, 3)), invalid);
    assert_eq!(offer(&changed(OFFER_EMPTY, 8, 17)), invalid);
    assert_eq!(decision(&captured(OFFER_EMPTY)), unexpected);
    assert_eq!(decision(&changed(DECISION_TCP, 0, b'X')), unexpected);
    let invalid = "TP rank 0 sent an invalid transport decision";
    assert_eq!(decision(&changed(DECISION_TCP, 4, 2)), invalid);
    assert_eq!(decision(&changed(DECISION_TCP, 8, 0)), invalid);
    assert_eq!(decision(&changed(DECISION_TCP, 8, 3)), invalid);
}
