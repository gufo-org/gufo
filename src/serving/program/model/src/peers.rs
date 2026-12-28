use crate::GufoCliBytes;

/// The GPU and NPU memory of this process.
#[repr(C)]
#[derive(Default)]
pub struct GufoCliPeersMemory {
    pub held_bytes: u64,
    pub npu_bytes: u64,
    pub managed_bytes: u64,
    pub outstanding_bytes: u64,
    pub pooled_bytes: u64,
    pub lendable_bytes: u64,
    pub lender_grant_bytes: u64,
    pub need_bytes: u64,
    pub need_managed_bytes: u64,
    pub need_npu_bytes: u64,
    pub need_host_bytes: u64,
    /// `u64::MAX` when it was never measured.
    pub need_error_bytes: u64,
    pub need_weight_bytes: u64,
    pub need_state_bytes: u64,
    pub need_later_bytes: u64,
    pub cached_bytes: u64,
}

/// The memory of the machine.
#[repr(C)]
#[derive(Default)]
pub struct GufoCliPeersMachine {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub gpu_used_bytes: u64,
    pub gpu_free_bytes: u64,
    pub hidden_cache: bool,
}

/// What a server that tells the others about itself needs (`gufo_peers`).
#[repr(C)]
pub struct GufoCliPeersHost {
    pub beat_ms: u32,
    pub log: Option<unsafe extern "C" fn(level: u32, component: GufoCliBytes, text: GufoCliBytes)>,
    pub memory: Option<unsafe extern "C" fn(found: *mut GufoCliPeersMemory)>,
    /// Only tests set it, to a machine of their own; else Rust reads the real one.
    pub machine: Option<unsafe extern "C" fn(found: *mut GufoCliPeersMachine) -> bool>,
    pub observe_need:
        Option<unsafe extern "C" fn(announced: extern "C" fn(found: *const GufoCliPeersMemory))>,
    /// Only tests set it, to a directory of their own; empty is `/`.
    pub cgroup_root: GufoCliBytes,
}

impl GufoCliPeersMemory {
    /// The model told its need. One that loads on demand may need nothing yet.
    pub fn has_need(&self) -> bool {
        self.need_bytes != 0 || self.need_later_bytes != 0
    }

    /// Promised to sessions and the prompt cache, and not taken yet.
    pub fn promised_bytes(&self) -> u64 {
        self.outstanding_bytes
            .wrapping_add(self.lender_grant_bytes.saturating_sub(self.lendable_bytes))
    }

    /// The most the caches give back when the machine runs short of memory.
    pub fn releasable_bytes(&self) -> u64 {
        self.pooled_bytes.wrapping_add(self.lendable_bytes).wrapping_add(self.cached_bytes)
    }
}
