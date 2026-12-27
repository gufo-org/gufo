//! What the C++ host adds to the kernel's files: the HIP devices, the values
//! the OS reports where there is no `/proc`, and how Gufo was built.

/// A device HIP counts. HIP's order is that of the ROCr topology, not of the
/// cards in `/sys/class/drm`.
#[derive(Debug, Clone, Default)]
pub struct HipDevice {
    /// Empty when HIP does not tell.
    pub pci_slot: Vec<u8>,
    pub properties: Option<HipProperties>,
}

#[derive(Debug, Clone, Default)]
pub struct HipProperties {
    pub name: Vec<u8>,
    pub arch: Vec<u8>,
    pub memory_bytes: u64,
    /// Workgroup processors of two compute units each in WGP mode, the RDNA
    /// default.
    pub processors: u32,
}

#[derive(Debug, Clone, Default)]
pub enum Hip {
    /// Gufo is built without HIP.
    #[default]
    Uncompiled,
    /// The name of HIP's error.
    Failed(Vec<u8>),
    Devices(Vec<HipDevice>),
}

#[derive(Debug, Clone, Default)]
pub struct OsCpu {
    pub model_name: Vec<u8>,
    pub vendor: Vec<u8>,
    pub logical_cores: u32,
    pub physical_cores: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OsMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Host {
    /// "Linux" or "Windows".
    pub os_name: Vec<u8>,
    pub kernel_release: Option<Vec<u8>>,
    /// Used without `/proc`, except on Linux.
    pub cpu: Option<OsCpu>,
    pub memory: Option<OsMemory>,
    pub hip: Hip,
    /// The source revision and the C++ compiler Gufo was built from and with,
    /// and the ROCm release it was built against.
    pub engine_revision: Vec<u8>,
    pub cxx_compiler: Vec<u8>,
    pub rocm_version: Vec<u8>,
}
