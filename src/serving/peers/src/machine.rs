//! What the machine has for GPU memory, as Linux tells it in `/proc` and
//! `/sys`. Elsewhere these files are missing and nothing is known.

use std::fs;
use std::path::Path;

use gufo_machine_inventory::{CgroupRoom, Gtt, Sysfs};

use crate::Machine;

/// The figures of `/proc/meminfo` in KiB.
#[derive(Debug, Default, PartialEq, Eq)]
struct Meminfo {
    total: u64,
    available: u64,
    cma_free: u64,
    cma_total: u64,
    /// The page cache, active and inactive.
    file: u64,
    /// The pages that GPU memory has, from Linux 7.1 on.
    gpu_active: Option<u64>,
}

/// The unsigned number `word` starts with; `None` without one or beyond 64 bits.
fn leading_number(word: &str) -> Option<u64> {
    let end = word.bytes().position(|byte| !byte.is_ascii_digit()).unwrap_or(word.len());
    word[..end].parse().ok()
}

impl Meminfo {
    /// `None` without `MemAvailable`.
    fn parse(text: &str) -> Option<Self> {
        let mut found = Self::default();
        let mut available = None;
        for line in text.split('\n') {
            let mut words = line.split_ascii_whitespace();
            let Some((key, kib)) = words.next().zip(words.next().and_then(leading_number)) else {
                continue;
            };
            match key {
                "MemTotal:" => found.total = kib,
                "MemAvailable:" => available = Some(kib),
                "CmaFree:" => found.cma_free = kib,
                "CmaTotal:" => found.cma_total = kib,
                "GPUActive:" => found.gpu_active = Some(kib),
                "Active(file):" | "Inactive(file):" => found.file = found.file.saturating_add(kib),
                _ => {}
            }
        }
        found.available = available?;
        Some(found)
    }

    /// What pinned GPU memory can take, in bytes: it cannot use CMA pages, so
    /// the free ones and the page cache in the others are left out. The
    /// subtraction is in KiB, as the figures can exceed the byte range while
    /// their difference still fits.
    fn available_bytes(&self) -> u64 {
        let area = self.cma_total.max(self.cma_free);
        let cache = self.file.min(area - self.cma_free);
        bytes(self.available.saturating_sub(self.cma_free.saturating_add(cache)))
    }
}

fn bytes(kib: u64) -> u64 {
    kib.saturating_mul(1024)
}

/// Whether LXCFS serves `/proc/meminfo`, which then describes a container.
fn meminfo_is_lxcfs(mountinfo: &str) -> bool {
    mountinfo.split('\n').any(|line| {
        // "<id> <parent> <dev> <root> <mount point> <options> [tags] - <type>
        // <source> <super options>"
        let Some((mount, kind)) = line.split_once(" - ") else { return false };
        let mut kind = kind.split_ascii_whitespace();
        let Some((kind, source)) = kind.next().zip(kind.next()) else { return false };
        mount.split_ascii_whitespace().nth(4) == Some("/proc/meminfo")
            && (kind == "fuse.lxcfs" || (kind.starts_with("fuse") && source == "lxcfs"))
    })
}

/// The machine these texts and cards describe. `None` when `/proc/meminfo`
/// describes a container, when the GPU's use is unknown, and when its memory
/// is what the BIOS reserves, which the host does not see.
fn describe(mountinfo: &str, meminfo: &str, cards: &[Gtt], hidden_cache: bool) -> Option<Machine> {
    if meminfo_is_lxcfs(mountinfo) {
        return None;
    }
    let memory = Meminfo::parse(meminfo)?;
    // The integrated GPU is the one with the most host memory, the first of
    // equals. What a card beside it uses of that memory counts as well.
    let largest = cards.iter().rev().max_by_key(|card| card.total_bytes)?;
    if largest.vram_bytes >= largest.total_bytes {
        return None;
    }
    let used = cards.iter().fold(0u64, |used, card| used.wrapping_add(card.used_bytes));
    Some(Machine {
        total_bytes: bytes(memory.total),
        available_bytes: memory.available_bytes(),
        gpu_used_bytes: used,
        // The driver books a buffer as a whole and then takes its pages, which
        // can last seconds. Memory booked after the first text was read counts
        // as pending, which is how that text shows it.
        gpu_pending_bytes: memory.gpu_active.map_or(0, |pages| used.saturating_sub(bytes(pages))),
        gpu_free_bytes: largest.total_bytes.saturating_sub(largest.used_bytes),
        hidden_cache,
    })
}

/// The text of a file; empty when it cannot be read.
fn text(path: impl AsRef<Path>) -> String {
    fs::read(path).map(|text| String::from_utf8_lossy(&text).into_owned()).unwrap_or_default()
}

/// What the machine has for GPU memory. Cgroup limits stay out: whether the
/// kernel charges GPU memory to them shows only once it is taken.
#[must_use]
pub fn read_machine() -> Option<Machine> {
    describe(
        &text("/proc/self/mountinfo"),
        &text("/proc/meminfo"),
        &Sysfs::default().gtts(),
        // The cache of ZFS.
        !text("/proc/spl/kstat/zfs/arcstats").is_empty(),
    )
}

/// The room below the memory limits on the cgroup path of this process, as the
/// `proc` and `sys` under `root` tell it.
#[must_use]
pub fn read_cgroup(root: &Path) -> Option<CgroupRoom> {
    Sysfs::new(root.join("sys"), root.join("proc")).cgroup_memory_room()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const HOST: &str =
        "50 45 0:47 / /proc rw,nosuid,nodev,noexec,relatime shared:17 - proc proc rw\n";

    fn available(meminfo: &str) -> Option<u64> {
        Meminfo::parse(meminfo).map(|memory| memory.available_bytes())
    }

    fn card(total: u64, used: u64, vram: u64) -> Gtt {
        Gtt { total_bytes: total * GIB, used_bytes: used * GIB, vram_bytes: vram * GIB }
    }

    // The cases of `MeminfoAvailableBytes` in text_model_runner_test.cpp.
    #[test]
    fn cma_pages_are_not_available() {
        let kho = "MemTotal:       131072000 kB\nMemAvailable:   100000000 kB\n\
                   CmaTotal:               0 kB\nCmaFree:         13034628 kB\n";
        assert_eq!(available(kho), Some((100_000_000 - 13_034_628) * 1024));
        assert_eq!(available("MemAvailable:   8000000 kB\n"), Some(8_000_000 * 1024));
        assert_eq!(available("CmaFree:  9000 kB\nMemAvailable:  4000 kB\n"), Some(0));
        assert_eq!(available("MemTotal:  4000 kB\nCmaFree:  10 kB\n"), None);
        let area = "CmaTotal:        4194304 kB\nCmaFree:         1048576 kB\n";
        let much = format!("MemAvailable:   10485760 kB\nInactive(file):  8388608 kB\n{area}");
        assert_eq!(available(&much), Some(6 * GIB));
        let little = format!("MemAvailable:   10485760 kB\nActive(file):    1048576 kB\n{area}");
        assert_eq!(available(&little), Some(8 * GIB));
        let both = format!("{little}Inactive(file):  1048576 kB\n");
        assert_eq!(available(&both), Some(7 * GIB));
    }

    #[test]
    fn meminfo_saturates_in_bytes_and_skips_bad_lines() {
        let limit = 1u64 << 54;
        let text = |available: u64, free: u64| {
            format!("MemAvailable: {available} kB\nCmaFree: {free} kB\n")
        };
        assert_eq!(available(&text(limit, limit - 1)), Some(1024));
        assert_eq!(available(&text(limit + 1, limit)), Some(1024));
        assert_eq!(available(&text(limit, 0)), Some(u64::MAX));
        assert_eq!(available(&text(limit - 1, limit)), Some(0));
        assert_eq!(available("MemAvailable:\nMemAvailable: x\n"), None);
        assert_eq!(available("MemAvailable: 99999999999999999999 kB\n"), None);
    }

    #[test]
    fn a_container_does_not_describe_the_machine() {
        assert!(!meminfo_is_lxcfs(HOST));
        assert!(meminfo_is_lxcfs(&format!(
            "{HOST}123 50 0:52 /proc/meminfo /proc/meminfo rw,nosuid,nodev,relatime master:1 - \
             fuse.lxcfs lxcfs rw,user_id=0,group_id=0,allow_other\n"
        )));
        let plain = "88 50 0:40 /proc/meminfo /proc/meminfo rw - fuse lxcfs rw\n";
        assert!(meminfo_is_lxcfs(plain));
        assert!(!meminfo_is_lxcfs(
            "88 50 0:40 /proc/cpuinfo /proc/cpuinfo rw - fuse.lxcfs lxcfs rw\n"
        ));
        let meminfo = "MemTotal: 2097152 kB\nMemAvailable: 1048576 kB\n";
        assert!(describe(HOST, meminfo, &[card(8, 1, 0)], false).is_some());
        assert_eq!(describe(plain, meminfo, &[card(8, 1, 0)], false), None);
    }

    #[test]
    fn the_card_with_the_most_host_memory_is_the_integrated_one() {
        let meminfo = "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n";
        let found = |cards: &[Gtt]| describe(HOST, meminfo, cards, true);
        assert_eq!(
            found(&[card(16, 1, 8), card(120, 20, 1)]),
            Some(Machine {
                total_bytes: 128 * GIB,
                available_bytes: 100 * GIB,
                gpu_used_bytes: 21 * GIB,
                gpu_pending_bytes: 0,
                gpu_free_bytes: 100 * GIB,
                hidden_cache: true,
            })
        );
        // 15 of the 21 GiB have pages; more pages than booked leave nothing.
        let pending = |pages: u64| {
            let meminfo = format!("{meminfo}GPUActive: {} kB\nGPUReclaim: 8 kB\n", pages << 20);
            let cards = [card(16, 1, 8), card(120, 20, 1)];
            describe(HOST, &meminfo, &cards, false).unwrap().gpu_pending_bytes
        };
        assert_eq!((pending(15), pending(30)), (6 * GIB, 0));
        // The first of two equal cards.
        assert_eq!(found(&[card(64, 4, 0), card(64, 9, 0)]).unwrap().gpu_free_bytes, 60 * GIB);
        assert_eq!(found(&[card(8, 9, 0)]).unwrap().gpu_free_bytes, 0);
        assert_eq!(found(&[]), None);
        assert_eq!(found(&[card(96, 1, 96)]), None);
        assert_eq!(describe(HOST, "", &[card(8, 1, 0)], false), None);
    }
}
