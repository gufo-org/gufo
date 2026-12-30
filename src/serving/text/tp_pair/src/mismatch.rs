//! Comparing the two ranks' configurations.

use gufo_tp_wire::abi::GufoTpConfig;

/// Names every setting the ranks disagree on, or `None`: both must be started
/// with the same model options, and a bare mismatch leaves the operator
/// guessing.
pub fn mismatch(mine: &GufoTpConfig, peer: &GufoTpConfig) -> Option<String> {
    let settings: [(&str, u64, u64); 11] = [
        ("rank", u64::from(mine.rank ^ 1), peer.rank.into()),
        ("world size", mine.world_size.into(), peer.world_size.into()),
        ("context", mine.max_context.into(), peer.max_context.into()),
        ("prefill chunk", mine.prefill_chunk_tokens.into(), peer.prefill_chunk_tokens.into()),
        ("MTP", mine.use_mtp.into(), peer.use_mtp.into()),
        ("draft tokens", mine.max_draft_tokens.into(), peer.max_draft_tokens.into()),
        ("sessions", mine.sessions.into(), peer.sessions.into()),
        ("vision (--mmproj)", mine.vision.into(), peer.vision.into()),
        ("YaRN (--enable-yarn)", mine.yarn.into(), peer.yarn.into()),
        ("disk cache bytes (--cache-disk-*)", mine.disk_cache_bytes, peer.disk_cache_bytes),
        ("LoRA adapters (--lora)", mine.lora_count.into(), peer.lora_count.into()),
    ];
    let mut differences: Vec<_> = settings
        .iter()
        .filter(|(_, own, peers)| own != peers)
        .map(|(what, own, peers)| format!("{what} {own} here, {peers} on the peer"))
        .collect();
    if mine.model_identity != peer.model_identity {
        differences.push(
            "the ranks loaded different model files (weights, MTP or draft model, or vision \
             encoder --mmproj)"
                .to_owned(),
        );
    }
    if mine.lora_count == peer.lora_count && mine.lora_identity != peer.lora_identity {
        differences.push(
            "the ranks loaded different LoRA adapters (files, order, kinds, or scales)".to_owned(),
        );
    }
    (!differences.is_empty()).then(|| differences.join(", "))
}
