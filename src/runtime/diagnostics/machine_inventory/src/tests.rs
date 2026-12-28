//! The machines of `tests/machines`: each `.machine` file has the kernel's
//! files and the host's values, and `.expected` what the C++ reader that this
//! crate replaced reported for them.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{Hip, HipDevice, HipProperties, OsCpu, OsMemory};
use crate::{CgroupRoom, Compatibility, Fingerprint, Host, Inventory, Sysfs};

fn machines() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/machines")
}

/// A directory of its own, removed with the value.
struct Tree(PathBuf);

impl Tree {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("gufo-machine-{}-{number}", std::process::id());
        let root = std::env::temp_dir().join(name);
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn write(&self, path: &str, text: &str) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    fn sysfs(&self) -> Sysfs {
        Sysfs::new(self.0.join("sys"), self.0.join("proc"))
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hip_device(line: &str) -> HipDevice {
    let fields: Vec<&str> = line.split('|').collect();
    let bytes = |index: usize| fields[index].as_bytes().to_vec();
    HipDevice {
        pci_slot: if fields[0] == "-" { Vec::new() } else { bytes(0) },
        properties: (fields[1] != "-").then(|| HipProperties {
            name: bytes(1),
            arch: bytes(2),
            memory_bytes: fields[3].parse().unwrap(),
            processors: fields[4].parse().unwrap(),
        }),
    }
}

fn host(lines: &[&str]) -> Host {
    let value = |key: &str| lines.iter().find_map(|line| line.strip_prefix(key)?.strip_prefix(' '));
    let number = |key: &str| value(key).map_or(0, |text| text.parse::<u64>().unwrap());
    let bytes = |key: &str| value(key).unwrap_or_default().as_bytes().to_vec();
    let hip = if lines.contains(&"hip_uncompiled") {
        Hip::Uncompiled
    } else if value("hip_error").is_some() {
        Hip::Failed(bytes("hip_error"))
    } else {
        let devices = lines.iter().filter_map(|line| line.strip_prefix("hip "));
        Hip::Devices(devices.map(hip_device).collect())
    };
    Host {
        os_name: bytes("os"),
        kernel_release: value("release").map(|text| text.as_bytes().to_vec()),
        cpu: value("cpu").map(|name| OsCpu {
            model_name: if name == "-" { Vec::new() } else { name.as_bytes().to_vec() },
            vendor: bytes("cpu_vendor"),
            logical_cores: number("cpu_logical").try_into().unwrap(),
            physical_cores: number("cpu_physical").try_into().unwrap(),
        }),
        memory: value("mem_total").map(|_| OsMemory {
            total_bytes: number("mem_total"),
            available_bytes: number("mem_available"),
        }),
        hip,
        engine_revision: b"abc1234".to_vec(),
        cxx_compiler: b"GCC 16.2.0".to_vec(),
        rocm_version: b"10.1.0".to_vec(),
    }
}

fn load(name: &str) -> (Tree, Host) {
    let text = fs::read_to_string(machines().join(format!("{name}.machine"))).unwrap();
    let mut files = text.split("\n== ");
    let head: Vec<&str> = files.next().unwrap().lines().filter(|l| !l.starts_with('#')).collect();
    let tree = Tree::new();
    for file in files {
        let (path, content) = file.split_once('\n').unwrap_or((file, ""));
        tree.write(path, content);
    }
    (tree, host(&head))
}

fn utf8(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

fn facts(inventory: &Inventory) -> String {
    let Inventory { cpu, memory, gpu, toolchain, engine_revision } = inventory;
    let index = gpu.hip_device_index.map_or(-1, |index| i64::try_from(index).unwrap());
    let lines: [(&str, String); 24] = [
        ("fingerprint_id", Fingerprint::new(inventory).id),
        ("os_name", utf8(&toolchain.os_name).into()),
        ("target_platform", utf8(&toolchain.target_platform).into()),
        ("kernel_release", utf8(&toolchain.kernel_release).into()),
        ("amdgpu_status", toolchain.amdgpu_status.into()),
        ("rocm_version", utf8(&toolchain.rocm_version).into()),
        ("engine_revision", utf8(engine_revision).into()),
        ("cpu_model", utf8(&cpu.model_name).into()),
        ("logical_cores", cpu.logical_cores.to_string()),
        ("physical_cores", cpu.physical_cores.to_string()),
        ("memory_total_bytes", memory.total_bytes.to_string()),
        ("memory_available_bytes", memory.available_bytes.to_string()),
        ("cgroup_limit_bytes", memory.cgroup_limit_bytes.to_string()),
        ("memory_type", memory.memory_type.into()),
        ("gpu_name", utf8(&gpu.name).into()),
        ("gpu_architecture", utf8(&gpu.architecture).into()),
        ("compute_units", gpu.compute_units.to_string()),
        ("gpu_driver", utf8(&gpu.driver).into()),
        ("gpu_pci_id", utf8(&gpu.pci_id).into()),
        ("gpu_power_mode", utf8(&gpu.power_mode).into()),
        ("gpu_availability", utf8(&gpu.availability).into()),
        ("hip_device_index", index.to_string()),
        ("gpu_supported", u8::from(inventory.supported_gpu()).to_string()),
        ("gpu_product", inventory.product().into()),
    ];
    lines.iter().fold(String::new(), |out, (key, value)| out + key + " " + value + "\n")
}

/// Everything the report takes from a machine, in the form of `.expected`.
fn report(sysfs: &Sysfs, host: &Host) -> String {
    let inventory = Inventory::collect(sysfs, host);
    let fingerprint = Fingerprint::new(&inventory);
    let mut out = String::from("=== gtt\n");
    let gtts = sysfs.gtts();
    for gtt in &gtts {
        writeln!(out, "{} {} {}", gtt.total_bytes, gtt.used_bytes, gtt.vram_bytes).unwrap();
    }
    if gtts.is_empty() {
        out.push_str("none\n");
    }
    let mut part = |title: &str, text: &[u8]| write!(out, "=== {title}\n{}", utf8(text)).unwrap();
    part("inventory text", &inventory.human());
    part("inventory json", &inventory.json());
    part("fingerprint text", &fingerprint.human());
    part("fingerprint json", &fingerprint.json());
    part("facts", facts(&inventory).as_bytes());
    let gtt = inventory.gtt_advice().map_or("none".to_owned(), |advice| {
        format!(
            "{},{},{},{},{},{}",
            advice.total_bytes,
            advice.used_bytes,
            advice.vram_bytes,
            advice.recommended_bytes,
            u8::from(advice.below_recommended),
            u8::from(advice.bios_reserve)
        )
    });
    part("gtt advice", format!("{gtt}\n").as_bytes());
    for section in ["all", "platform", "gpu", "npu"] {
        let compatibility = Compatibility::evaluate(&inventory, section.as_bytes());
        let supported = compatibility.supported();
        part(
            &format!("compatibility {section} supported={supported} text"),
            &compatibility.human(),
        );
        part(&format!("compatibility {section} supported={supported} json"), &compatibility.json());
    }
    out
}

#[test]
fn every_machine_is_reported_as_recorded() {
    let mut names: Vec<String> = fs::read_dir(machines())
        .unwrap()
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            name.strip_suffix(".machine").map(str::to_owned)
        })
        .collect();
    names.sort();
    assert!(names.len() > 20, "the recorded machines are missing");
    for name in names {
        // A directory stands for a file that opens and cannot be read. Windows
        // does not open one.
        if cfg!(windows) && name == "unreadable_power_mode" {
            continue;
        }
        let (tree, host) = load(&name);
        let got = report(&tree.sysfs(), &host);
        let want = fs::read_to_string(machines().join(format!("{name}.expected"))).unwrap();
        for (number, (got, want)) in got.lines().zip(want.lines()).enumerate() {
            assert_eq!(got, want, "{name}.expected:{}", number + 1);
        }
        assert_eq!(got, want, "{name}.expected has another length");
    }
}

/// A cgroup's name can be any bytes; its limit and its ancestors' count.
#[cfg(unix)]
#[test]
fn a_cgroup_that_is_not_utf8_has_its_limits() {
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::OsStr::from_bytes(b"job-\xff");
    let tree = Tree::new();
    let group = tree.0.join("sys/fs/cgroup/user").join(name);
    fs::create_dir_all(&group).unwrap();
    fs::create_dir_all(tree.0.join("proc/self")).unwrap();
    fs::write(tree.0.join("proc/self/cgroup"), b"0::/user/job-\xff\n").unwrap();
    let sysfs = Sysfs::new(tree.0.join("sys"), tree.0.join("proc"));
    assert_eq!(sysfs.cgroup_memory_limit(), None);
    fs::write(group.parent().unwrap().join("memory.max"), "4096\n").unwrap();
    fs::write(group.join("memory.max"), "max\n").unwrap();
    assert_eq!(sysfs.cgroup_memory_limit(), Some(4096));
    fs::write(group.join("memory.max"), "1024\n").unwrap();
    assert_eq!(sysfs.cgroup_memory_limit(), Some(1024));
}

/// A cgroup `a` with the files named, as paths from the root of the tree;
/// `proc/meminfo` says no swap unless the files do.
fn cgroup_room(files: &[(&str, &str)]) -> Option<(u64, u64)> {
    let tree = Tree::new();
    tree.write("proc/self/cgroup", "0::/a\n");
    tree.write("proc/meminfo", "SwapTotal:             0 kB\n");
    for (path, text) in files {
        tree.write(path, text);
    }
    tree.sysfs().cgroup_memory_room().map(|room| (room.limit_bytes, room.room_bytes))
}

fn stat(active: u64, inactive: u64, slab: u64) -> String {
    format!(
        "anon 7\nfile {}\nactive_file {active}\ninactive_file {inactive}\nfile_dirty 40\n\
         slab_reclaimable {slab}\n",
        active + inactive
    )
}

#[test]
fn the_room_below_a_cgroup_limit_counts_what_the_kernel_takes_back() {
    let held = |current, stat: &str| {
        cgroup_room(&[
            ("sys/fs/cgroup/a/memory.max", "100"),
            ("sys/fs/cgroup/a/memory.current", current),
            ("sys/fs/cgroup/a/memory.stat", stat),
        ])
    };
    assert_eq!(held("80", &stat(30, 10, 5)), Some((100, 65)));
    assert_eq!(held("80", &stat(0, 10, 0)), Some((100, 30)));
    assert_eq!(held("80", &stat(30, 0, 0)), Some((100, 50)));
    assert_eq!(held("20", &stat(50, 50, 5)), Some((100, 100)));
    assert_eq!(held("120", &stat(0, 0, 0)), Some((100, 0)));
}

#[test]
fn a_cgroup_level_without_its_numbers_tells_nothing() {
    let level = |stat: Option<&str>, current: Option<&str>| {
        let mut files = vec![("sys/fs/cgroup/a/memory.max", "100")];
        files.extend(current.map(|current| ("sys/fs/cgroup/a/memory.current", current)));
        files.extend(stat.map(|stat| ("sys/fs/cgroup/a/memory.stat", stat)));
        files.push(("sys/fs/cgroup/memory.max", "200"));
        files.push(("sys/fs/cgroup/memory.current", "100"));
        files.push((
            "sys/fs/cgroup/memory.stat",
            "active_file 0\ninactive_file 0\nslab_reclaimable 0\n",
        ));
        cgroup_room(&files)
    };
    let full = "active_file 30\ninactive_file 10\nslab_reclaimable 5\n";
    assert_eq!(level(Some(full), Some("80")), Some((100, 65)));
    assert_eq!(level(None, Some("80")), Some((200, 100)));
    assert_eq!(level(Some("active_file 30\ninactive_file 10\n"), Some("80")), Some((200, 100)));
    assert_eq!(
        level(Some("active_file x\ninactive_file 10\nslab_reclaimable 5\n"), Some("80")),
        Some((200, 100))
    );
    assert_eq!(level(Some(full), None), Some((200, 100)));
}

#[test]
fn the_level_with_the_least_room_decides() {
    let stat = "active_file 0\ninactive_file 0\nslab_reclaimable 0\n";
    let levels = |parent: &str, child: &str, child_max: &str| {
        cgroup_room(&[
            ("sys/fs/cgroup/memory.max", "200"),
            ("sys/fs/cgroup/memory.current", parent),
            ("sys/fs/cgroup/memory.stat", stat),
            ("sys/fs/cgroup/a/memory.max", child_max),
            ("sys/fs/cgroup/a/memory.current", child),
            ("sys/fs/cgroup/a/memory.stat", stat),
        ])
    };
    assert_eq!(levels("150", "10", "100"), Some((200, 50)));
    assert_eq!(levels("100", "50", "100"), Some((100, 50)));
    assert_eq!(levels("150", "50", "100"), Some((200, 50)));
    assert_eq!(levels("150", "10", "max"), Some((200, 50)));
    let all_max = cgroup_room(&[
        ("sys/fs/cgroup/memory.max", "max"),
        ("sys/fs/cgroup/memory.current", "1"),
        ("sys/fs/cgroup/memory.stat", stat),
        ("sys/fs/cgroup/a/memory.max", "max"),
        ("sys/fs/cgroup/a/memory.current", "1"),
        ("sys/fs/cgroup/a/memory.stat", stat),
    ]);
    assert_eq!(all_max, None);
}

#[test]
fn a_cgroup_that_can_swap_has_no_room_to_tell() {
    let stat = "active_file 0\ninactive_file 0\nslab_reclaimable 0\n";
    let with = |meminfo: &str, swap_max: Option<(&str, &str)>| {
        let mut files = vec![
            ("sys/fs/cgroup/memory.max", "200"),
            ("sys/fs/cgroup/memory.current", "150"),
            ("sys/fs/cgroup/memory.stat", stat),
            ("sys/fs/cgroup/a/memory.max", "max"),
            ("sys/fs/cgroup/a/memory.current", "1"),
            ("sys/fs/cgroup/a/memory.stat", stat),
            ("proc/meminfo", meminfo),
        ];
        files.extend(swap_max);
        cgroup_room(&files)
    };
    assert_eq!(with("SwapTotal: 8 kB\n", Some(("sys/fs/cgroup/a/memory.swap.max", "max"))), None);
    assert_eq!(
        with("SwapTotal: 0 kB\n", Some(("sys/fs/cgroup/a/memory.swap.max", "max"))),
        Some((200, 50))
    );
    assert_eq!(
        with("SwapTotal: 8 kB\n", Some(("sys/fs/cgroup/memory.swap.max", "0"))),
        Some((200, 50))
    );
    assert_eq!(with("MemTotal: 8 kB\n", None), None);
    let tree = Tree::new();
    tree.write("proc/self/cgroup", "0::/a\n");
    tree.write("sys/fs/cgroup/a/memory.max", "100");
    tree.write("sys/fs/cgroup/a/memory.current", "1");
    tree.write("sys/fs/cgroup/a/memory.stat", stat);
    assert_eq!(tree.sysfs().cgroup_memory_room(), None);
}

#[test]
fn a_cgroup_path_that_leaves_its_root_has_no_room() {
    let tree = Tree::new();
    tree.write("proc/meminfo", "SwapTotal: 0 kB\n");
    tree.write("sys/fs/cgroup/memory.max", "100");
    tree.write("sys/fs/cgroup/memory.current", "1");
    tree.write("sys/fs/cgroup/memory.stat", "active_file 0\ninactive_file 0\nslab_reclaimable 0\n");
    tree.write("proc/self/cgroup", "0::/../x\n");
    assert_eq!(tree.sysfs().cgroup_memory_room(), None);
    tree.write("proc/self/cgroup", "4:memory:/x\n");
    assert_eq!(tree.sysfs().cgroup_memory_room(), None);
    tree.write("proc/self/cgroup", "0::/\n");
    assert_eq!(
        tree.sysfs().cgroup_memory_room(),
        Some(CgroupRoom { limit_bytes: 100, room_bytes: 99 })
    );
}
