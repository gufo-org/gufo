//! Rank 0's choice of the transport that carries the pair's messages.

use crate::Result;
use gufo_tp_wire::transport::{Decision, Offer, Transport};

/// The devices of rank 0 and of rank 1, and whether a cable chose them.
pub struct Choice {
    pub device: [Vec<u8>; 2],
    pub by_cable: bool,
}

pub fn name(transport: Transport) -> &'static str {
    match transport {
        Transport::Tcp => "tcp",
        Transport::Rdma => "rdma",
    }
}

fn over_tcp(failed: bool, text: String) -> Decision {
    Decision {
        transport: Transport::Tcp,
        rdma_device: Default::default(),
        by_cable: false,
        failed,
        text: text.into_bytes(),
    }
}

/// An explicit transport on either rank wins, and two that differ fail.
/// Otherwise RDMA when `select` finds a device pair in both ranks' offers, and
/// TCP when it tells why there is none.
pub fn decide(
    rank0: &Offer,
    rank1: &Offer,
    select: impl FnOnce(&Offer, &Offer) -> Result<Choice>,
) -> Decision {
    if let (Some(zero), Some(one)) = (rank0.transport, rank1.transport)
        && zero != one
    {
        return over_tcp(
            true,
            format!(
                "TP rank 0 was given --tp-transport {}, rank 1 {}: give both ranks the same \
                 one, or leave it out",
                name(zero),
                name(one)
            ),
        );
    }
    let requested = rank0.transport.or(rank1.transport);
    if requested == Some(Transport::Tcp) {
        return over_tcp(false, "--tp-transport tcp".to_owned());
    }
    let mut why = match select(rank0, rank1) {
        Ok(Choice { device, by_cable }) => {
            return Decision {
                transport: Transport::Rdma,
                rdma_device: device,
                by_cable,
                failed: false,
                text: Vec::new(),
            };
        }
        Err(why) => why,
    };
    for (rank, offer) in [rank0, rank1].into_iter().enumerate() {
        if !offer.devices_error.is_empty() {
            let separator = if why.is_empty() { "" } else { "; " };
            why += &format!(
                "{separator}rank {rank} lists no RDMA devices: {}",
                String::from_utf8_lossy(&offer.devices_error)
            );
        }
    }
    if requested == Some(Transport::Rdma) {
        return over_tcp(true, format!("--tp-transport rdma found no RDMA device pair: {why}"));
    }
    over_tcp(false, format!("no RDMA device pair: {why}"))
}
