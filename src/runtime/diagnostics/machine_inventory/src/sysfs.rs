//! What Linux tells about the machine in `/proc` and `/sys`. Elsewhere these
//! files are missing, and every query says so.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::scan::{Fields, key_value, leading_u32, lines, pci_slot, trim, whole_u64};

#[derive(Debug, Clone, Default)]
pub(crate) struct Cpu {
    pub model_name: Vec<u8>,
    pub vendor: Vec<u8>,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub numa_nodes: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Memory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
}

/// The amdgpu GTT pool: the system memory the GPU can map
/// (`mem_info_gtt_total`, `mem_info_gtt_used`), and beside it the VRAM, on an
/// APU the memory the BIOS reserves for the GPU (`mem_info_vram_total`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gtt {
    pub total_bytes: u64,
    pub used_bytes: u64,
    /// 0 when the driver does not report it.
    pub vram_bytes: u64,
}

/// The room below a cgroup v2 memory limit. A ceiling: all the kernel can take
/// back before it ends a process counts as free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupRoom {
    /// `memory.max` of the level that leaves the least room.
    pub limit_bytes: u64,
    /// That limit less `memory.current`, with `active_file`, `inactive_file` and
    /// `slab_reclaimable` of `memory.stat` counted as free.
    pub room_bytes: u64,
}

/// A graphics card of `/sys/class/drm`.
#[derive(Debug, Clone, Default)]
pub(crate) struct Card {
    pub driver: Vec<u8>,
    /// In lower case, as HIP and the PCI database write it.
    pub pci_id: Vec<u8>,
    pub pci_slot: Vec<u8>,
    pub power_mode: Vec<u8>,
    /// Compute units of the KFD topology node at the card's PCI slot, as
    /// `rocminfo` reports them; 0 when no node matches.
    pub compute_units: u32,
    pub gtt: Option<Gtt>,
    pub edge_temperature: Option<String>,
}

/// A file name as the kernel gives it: any bytes on Unix.
#[cfg(unix)]
#[allow(clippy::unnecessary_wraps)]
fn os_name(name: &[u8]) -> Option<&OsStr> {
    Some(std::os::unix::ffi::OsStrExt::from_bytes(name))
}

#[cfg(not(unix))]
fn os_name(name: &[u8]) -> Option<&OsStr> {
    std::str::from_utf8(name).ok().map(OsStr::new)
}

/// The trees under `/sys` and `/proc`.
#[derive(Debug, Clone)]
pub struct Sysfs {
    sys: PathBuf,
    proc: PathBuf,
}

impl Default for Sysfs {
    fn default() -> Self {
        Self::new("/sys", "/proc")
    }
}

/// The trimmed text of a file that opens. One the driver then refuses to read,
/// as of a sleeping GPU, is empty.
fn read(path: impl AsRef<Path>) -> Option<Vec<u8>> {
    let mut file = fs::File::open(path).ok()?;
    let mut text = Vec::new();
    let _ = file.read_to_end(&mut text);
    Some(trim(&text).to_vec())
}

/// The names in a directory; none when it cannot be read.
fn names(directory: &Path) -> Vec<OsString> {
    fs::read_dir(directory)
        .map(|entries| entries.map_while(Result::ok).map(|entry| entry.file_name()).collect())
        .unwrap_or_default()
}

fn starts_with(name: &OsString, prefix: &str) -> bool {
    name.as_encoded_bytes().starts_with(prefix.as_bytes())
}

impl Sysfs {
    pub fn new(sys: impl Into<PathBuf>, proc: impl Into<PathBuf>) -> Self {
        Self { sys: sys.into(), proc: proc.into() }
    }

    pub(crate) fn cpu(&self) -> Option<Cpu> {
        let text = read(self.proc.join("cpuinfo"))?;
        let mut cpu = Cpu::default();
        let mut processors = 0;
        let mut packages = BTreeSet::new();
        for (key, value) in lines(&text).filter_map(key_value) {
            match key {
                b"model name" if cpu.model_name.is_empty() => cpu.model_name = value.to_vec(),
                b"vendor_id" if cpu.vendor.is_empty() => cpu.vendor = value.to_vec(),
                b"processor" => processors += 1,
                b"siblings" if cpu.logical_cores == 0 => cpu.logical_cores = leading_u32(value),
                b"cpu cores" if cpu.physical_cores == 0 => cpu.physical_cores = leading_u32(value),
                b"physical id" => {
                    packages.insert(value);
                }
                _ => {}
            }
        }
        if cpu.logical_cores == 0 {
            cpu.logical_cores = processors;
        }
        if cpu.physical_cores == 0 {
            cpu.physical_cores = processors / 2;
        }
        cpu.numa_nodes = u32::try_from(packages.len()).unwrap_or(u32::MAX).max(1);
        Some(cpu)
    }

    pub(crate) fn memory(&self) -> Option<Memory> {
        let text = read(self.proc.join("meminfo"))?;
        let mut memory = Memory::default();
        for (key, value) in lines(&text).filter_map(key_value) {
            let Some(kib) = Fields(value).number() else { continue };
            let bytes = kib.wrapping_mul(1024);
            match key {
                b"MemTotal" => memory.total_bytes = bytes,
                b"MemAvailable" => memory.available_bytes = bytes,
                b"MemFree" => memory.free_bytes = bytes,
                _ => {}
            }
        }
        Some(memory)
    }

    /// Physical memory over the NUMA nodes. A container's `/proc/meminfo` may
    /// report its cgroup limit instead (LXCFS); the node files keep the host's
    /// figure.
    pub(crate) fn node_memory_total(&self) -> Option<u64> {
        let nodes = self.sys.join("devices/system/node");
        let mut total = 0u64;
        for name in names(&nodes).iter().filter(|name| starts_with(name, "node")) {
            let Some(text) = read(nodes.join(name).join("meminfo")) else { continue };
            // "Node 0 MemTotal:       131156748 kB"
            let kib = lines(&text).find_map(|line| {
                let mut fields = Fields(line);
                let key = fields.word().and(fields.word()).and(fields.word())?;
                let kib = fields.number()?;
                (key == b"MemTotal:").then_some(kib)
            });
            total = total.wrapping_add(kib.unwrap_or(0).wrapping_mul(1024));
        }
        (total != 0).then_some(total)
    }

    /// The cgroup directories from the root to the process's own. `None`
    /// without a `0::/` line and for a path that is absolute or has `..`.
    fn cgroup_levels(&self) -> Option<Vec<PathBuf>> {
        let membership = read(self.proc.join("self/cgroup"))?;
        let group = lines(&membership).find_map(|line| line.strip_prefix(b"0::/"))?;
        let mut parts: Vec<&[u8]> = group.split(|&byte| byte == b'/').collect();
        if group.starts_with(b"/") || parts.contains(&b"..".as_slice()) {
            return None;
        }
        parts.retain(|part| !part.is_empty());
        // A child may say "max" beneath a limited ancestor: walk to the root.
        let root = self.sys.join("fs/cgroup");
        Some(
            (0..=parts.len())
                .filter_map(|depth| {
                    // Off Unix a name that is not UTF-8 names no directory, but its
                    // ancestors still count.
                    let names = parts[..depth].iter().map(|&name| os_name(name));
                    Some(root.join(names.collect::<Option<PathBuf>>()?))
                })
                .collect(),
        )
    }

    /// The process's cgroup v2 memory limit: the smallest `memory.max` from
    /// its cgroup up to the root.
    pub(crate) fn cgroup_memory_limit(&self) -> Option<u64> {
        let levels = self.cgroup_levels()?;
        levels.iter().filter_map(|level| whole_u64(&read(level.join("memory.max"))?)).min()
    }

    /// The room at the level that leaves the least; of equals, the one nearest
    /// the root. A level without a number for `memory.max`, `memory.current` or
    /// one of the three lines of `memory.stat` tells nothing. `None` also where
    /// the cgroup can swap: the kernel then moves pages out instead of ending a
    /// process.
    pub fn cgroup_memory_room(&self) -> Option<CgroupRoom> {
        let levels = self.cgroup_levels()?;
        if self.cgroup_can_swap(&levels) {
            return None;
        }
        levels.iter().filter_map(|level| cgroup_room(level)).min_by_key(|room| room.room_bytes)
    }

    /// `SwapTotal` of `/proc/meminfo` is not 0, or is missing, and no level has a
    /// `memory.swap.max` of 0.
    fn cgroup_can_swap(&self, levels: &[PathBuf]) -> bool {
        let swap_total = read(self.proc.join("meminfo")).and_then(|text| {
            lines(&text).filter_map(key_value).find_map(|(key, value)| {
                (key == b"SwapTotal").then(|| Fields(value).number()).flatten()
            })
        });
        let no_swap_here = |level: &PathBuf| {
            read(level.join("memory.swap.max")).as_deref().and_then(whole_u64) == Some(0)
        };
        swap_total != Some(0) && !levels.iter().any(no_swap_here)
    }

    /// The device directories of the cards in the order of their names, without
    /// their connectors.
    fn card_devices(&self) -> Vec<PathBuf> {
        let drm = self.sys.join("class/drm");
        let mut cards = names(&drm);
        cards.sort();
        cards
            .iter()
            .filter(|name| starts_with(name, "card") && !name.as_encoded_bytes().contains(&b'-'))
            .map(|name| drm.join(name).join("device"))
            .filter(|device| device.exists())
            .collect()
    }

    pub(crate) fn cards(&self) -> Vec<Card> {
        self.card_devices().iter().map(|device| self.card(device)).collect()
    }

    fn card(&self, device: &Path) -> Card {
        let mut card = Card::default();
        for line in lines(&read(device.join("uevent")).unwrap_or_default()) {
            if let Some(driver) = line.strip_prefix(b"DRIVER=") {
                card.driver = driver.to_vec();
            } else if let Some(id) = line.strip_prefix(b"PCI_ID=") {
                card.pci_id = id.to_ascii_lowercase();
            } else if let Some(slot) = line.strip_prefix(b"PCI_SLOT_NAME=") {
                card.pci_slot = slot.to_vec();
            }
        }
        card.compute_units = self.kfd_compute_units(&card.pci_slot).unwrap_or(0);
        card.gtt = card_gtt(device);
        card.power_mode = read(device.join("power_dpm_force_performance_level"))
            .unwrap_or_else(|| b"unavailable (unreadable or not exposed)".to_vec());
        let hwmon = device.join("hwmon");
        for name in names(&hwmon) {
            let input = read(hwmon.join(name).join("temp1_input")).unwrap_or_default();
            let millicelsius = leading_u32(&input);
            if millicelsius > 0 {
                let mut celsius = format!("{:.6}", f64::from(millicelsius) / 1000.0);
                celsius.truncate(5);
                card.edge_temperature = Some(celsius);
            }
        }
        card
    }

    /// Compute units of the KFD topology node at `slot`. KFD writes the PCI
    /// address as a domain and `bus << 8 | device << 3 | function`.
    fn kfd_compute_units(&self, slot: &[u8]) -> Option<u32> {
        let (domain, bus, device, function) = pci_slot(slot)?;
        let location = u64::from((bus << 8) | (device << 3) | function);
        let nodes = self.sys.join("class/kfd/kfd/topology/nodes");
        names(&nodes).iter().find_map(|name| {
            let text = read(nodes.join(name).join("properties"))?;
            let mut fields = Fields(&text);
            let mut values = BTreeMap::new();
            while let Some(pair) = fields.word().zip(fields.number()) {
                values.insert(pair.0, pair.1);
            }
            let field = |name: &[u8]| values.get(name).copied().unwrap_or(0);
            let (simds, per_unit) = (field(b"simd_count"), field(b"simd_per_cu"));
            let here = field(b"location_id") == location && field(b"domain") == u64::from(domain);
            if simds == 0 || per_unit == 0 || !here {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            Some((simds / per_unit) as u32)
        })
    }

    /// GTT of the cards that report it, in the order of their names. Reads only
    /// the counters, so a log line can afford it.
    pub fn gtts(&self) -> Vec<Gtt> {
        self.card_devices().iter().filter_map(|device| card_gtt(device)).collect()
    }
}

/// `None` unless all five numbers are there.
fn cgroup_room(level: &Path) -> Option<CgroupRoom> {
    let limit = whole_u64(&read(level.join("memory.max"))?)?;
    let current = whole_u64(&read(level.join("memory.current"))?)?;
    let stat = read(level.join("memory.stat"))?;
    let (mut active, mut inactive, mut slab) = (None, None, None);
    for (key, value) in lines(&stat).filter_map(|line| {
        let mut fields = Fields(line);
        fields.word().zip(fields.number())
    }) {
        match key {
            b"active_file" => active = Some(value),
            b"inactive_file" => inactive = Some(value),
            b"slab_reclaimable" => slab = Some(value),
            _ => {}
        }
    }
    let back = active?.saturating_add(inactive?).saturating_add(slab?);
    let held = current - current.min(back);
    Some(CgroupRoom { limit_bytes: limit, room_bytes: limit.saturating_sub(held) })
}

fn card_gtt(device: &Path) -> Option<Gtt> {
    let counter = |name| whole_u64(&read(device.join(name))?);
    let gtt = Gtt {
        total_bytes: counter("mem_info_gtt_total")?,
        used_bytes: counter("mem_info_gtt_used")?,
        vram_bytes: counter("mem_info_vram_total").unwrap_or(0),
    };
    (gtt.total_bytes != 0).then_some(gtt)
}
