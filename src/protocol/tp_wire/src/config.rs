//! Each rank's configuration, exchanged once after the handshake so a pair
//! started with different model options or model files refuses to serve.

use crate::abi::GufoTpConfig;
use crate::error::{Error, Result};
use crate::wire::{Reader, Writer};

pub const BYTES: usize = 44 + 2 * IDENTITY_BYTES + 8;
const IDENTITY_BYTES: usize = 32;

pub fn encode(config: &GufoTpConfig, out: &mut Writer) -> Result<()> {
    if config.use_mtp > 1 || config.vision > 1 || config.yarn > 1 {
        return Err(Error::invalid("TP control configuration is invalid"));
    }
    for value in [
        config.rank,
        config.world_size,
        config.max_context,
        config.prefill_chunk_tokens,
        config.max_draft_tokens,
        u32::from(config.use_mtp),
        config.sessions,
        u32::from(config.vision),
        u32::from(config.yarn),
        config.decode_rows,
        config.lora_count,
    ] {
        out.u32(value);
    }
    out.bytes(&config.model_identity);
    out.bytes(&config.lora_identity);
    out.u64(config.disk_cache_bytes);
    Ok(())
}

pub fn decode(payload: &[u8]) -> Result<GufoTpConfig> {
    let mut read = Reader::new(payload);
    let mut field = || read.u32();
    let fields: Option<[u32; 11]> = (|| {
        Some([
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
            field()?,
        ])
    })();
    let identity: Option<[u8; IDENTITY_BYTES]> =
        read.take(IDENTITY_BYTES).and_then(|bytes| bytes.try_into().ok());
    let lora_identity: Option<[u8; IDENTITY_BYTES]> =
        read.take(IDENTITY_BYTES).and_then(|bytes| bytes.try_into().ok());
    let disk_cache_bytes = read.u64();
    let flag = |value: u32| u8::try_from(value).ok().filter(|&value| value <= 1);
    match (fields, identity, lora_identity, disk_cache_bytes) {
        (
            Some(
                [
                    rank,
                    world_size,
                    max_context,
                    prefill_chunk_tokens,
                    max_draft_tokens,
                    mtp,
                    sessions,
                    vision,
                    yarn,
                    decode_rows,
                    lora_count,
                ],
            ),
            Some(model_identity),
            Some(lora_identity),
            Some(disk_cache_bytes),
        ) if payload.len() == BYTES => match (flag(mtp), flag(vision), flag(yarn)) {
            (Some(use_mtp), Some(vision), Some(yarn)) => Ok(GufoTpConfig {
                rank,
                world_size,
                max_context,
                prefill_chunk_tokens,
                max_draft_tokens,
                sessions,
                use_mtp,
                vision,
                yarn,
                model_identity,
                disk_cache_bytes,
                decode_rows,
                lora_count,
                lora_identity,
            }),
            _ => Err(Error::invalid("TP control hello payload is invalid")),
        },
        _ => Err(Error::invalid("TP control hello payload is invalid")),
    }
}
