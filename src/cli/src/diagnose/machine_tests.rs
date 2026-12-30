use super::*;
use gufo_machine_inventory::{Gtt, Host};
use gufo_program_model::{
    GufoCliBytes, GufoCliHostPin, GufoCliMachine, GufoCliNpu, GufoCliRdmaPort,
};

const GIB: u64 = 1 << 30;

fn strix_halo() -> Machine<'static> {
    Machine {
        engine_revision: b"abc",
        timestamp: b"2026-12-24T08:00:00Z",
        fingerprint: b"FINGERPRINT\n",
        inventory: b"INVENTORY\n",
        compatibility: b"COMPATIBILITY\n",
        fingerprint_id: b"id",
        compatible: true,
        os_name: b"Linux",
        target_platform: b"x86_64-linux",
        kernel_release: b"7.3",
        amdgpu_status: b"loaded",
        rocm_version: b"10.1",
        cpu_model: b"Ryzen",
        logical_cores: 32,
        physical_cores: 16,
        memory_total_bytes: 128 * GIB,
        memory_available_bytes: 100 * GIB,
        memory_type: b"LPDDR5X",
        gpu_name: b"Radeon 8060S",
        gpu_architecture: b"gfx1151",
        compute_units: 40,
        gpu_driver: b"amdgpu",
        gpu_pci_id: b"1002:1586",
        gpu_power_mode: b"auto",
        gpu_availability: b"available",
        gpu_supported: true,
        gpu_product: b"Strix Halo",
        ..Machine::default()
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn details(check: &Check) -> Vec<(String, String)> {
    check.details.iter().map(|(key, value)| (text(key), text(value))).collect()
}

fn names(machine: &Machine<'_>, section: &str) -> Vec<&'static str> {
    Report::new(machine, section.as_bytes()).checks.iter().map(|check| check.name).collect()
}

fn port(
    number: u32,
    active: bool,
    mtu: u32,
    link_layer: i32,
    gids: (usize, usize),
) -> GufoCliRdmaPort {
    GufoCliRdmaPort {
        number,
        active,
        mtu,
        link_layer,
        gid_count: gids.0,
        roce_v2_gid_count: gids.1,
    }
}

#[test]
fn a_section_has_its_checks_in_order() {
    let mut machine = strix_halo();
    machine.npu = Some(Npu::default());
    machine.rdma = Some(Rdma::Devices(Vec::new()));
    machine.host_pin = Some(HostPin::default());
    machine.gtt = Some(GttAdvice {
        total_bytes: 124 * GIB,
        used_bytes: 0,
        vram_bytes: 0,
        recommended_bytes: 124 * GIB,
        below_recommended: false,
        bios_reserve: false,
    });
    let all = [
        "platform",
        "system",
        "cpu",
        "memory",
        "gpu",
        "gtt",
        "pinning",
        "npu",
        "rdma",
        "toolchain",
    ];
    assert_eq!(names(&machine, "all"), all);
    assert_eq!(names(&machine, "inventory"), all);
    assert_eq!(names(&strix_halo(), "platform"), ["platform"]);
    assert_eq!(names(&strix_halo(), "gpu"), ["gpu"]);
    // The host gives these for their sections only.
    let npu = Machine { npu: Some(Npu::default()), ..strix_halo() };
    assert_eq!(names(&npu, "npu"), ["npu"]);
}

#[test]
fn the_servers_are_summed_beside_the_real_memory() {
    let server = |model: &str, held: u64, expected: u64, responding: bool| {
        let status = gufo_peers::Status {
            id: model.to_owned(),
            pid: 7,
            version: String::new(),
            kind: "llm".to_owned(),
            model: model.to_owned(),
            state: "ready".to_owned(),
            held_bytes: held * GIB,
            npu_bytes: 0,
            need_npu_bytes: 0,
            expected_bytes: expected * GIB,
            need_bytes: if responding { 0 } else { GIB },
            managed_bytes: 0,
            need_error_bytes: None,
            later_bytes: if responding { 0 } else { 4 * GIB },
            releasable_bytes: responding.then_some(2 * GIB),
        };
        let mut peer = Peer::from(status);
        peer.responding = responding;
        peer
    };
    // It took 1 of 2 GiB on the NPU for a request and tells the rest.
    let mut on_npu = server("d", 3, 0, true);
    (on_npu.status.npu_bytes, on_npu.status.later_bytes) = (3 * GIB, GIB);
    (on_npu.status.need_bytes, on_npu.status.need_npu_bytes) = (2 * GIB, 2 * GIB);
    let servers = Ok(vec![
        server("a", 80, 3, true),
        server("b", 1, 9, false),
        server("c", 4, 0, false),
        on_npu,
    ]);
    let machine = Machine { servers: Some(servers), ..strix_halo() };
    let report = Report::new(&machine, b"all");
    let check = report.checks.last().unwrap();
    assert_eq!((check.name, check.status), ("servers", Status::Pass));
    assert_eq!(
        text(&check.message),
        "4 gufo server(s) running, which report 88.0 GiB of GPU and NPU memory held and 3.0 GiB more \
         expected; 100.0 of 128.0 GiB RAM are available"
    );
    let expected = [
        ("expectedBytes", "3221225472"),
        ("heldBytes", "94489280512"),
        ("llm a (7)", "ready, 80.0 GiB held, 2.0 GiB in caches, 3.0 GiB expected"),
        (
            "llm b (7)",
            "not responding, 1.0 GiB held, 9.0 GiB expected, 4.0 GiB more at the peak of a request",
        ),
        // A request took most of it.
        (
            "llm c (7)",
            "not responding, 4.0 GiB held, 0.0 GiB expected, 1.0 GiB more at the peak of a request",
        ),
        (
            "llm d (7)",
            "ready, 3.0 GiB held, 2.0 GiB in caches, 0.0 GiB expected, 1.0 GiB more at the peak of \
             a request",
        ),
    ];
    assert_eq!(details(check), expected.map(|(key, value)| (key.to_owned(), value.to_owned())));
    let machine = Machine { servers: Some(Err("why".to_owned())), ..strix_halo() };
    assert_eq!(Report::new(&machine, b"all").status, Status::Warn);
}

#[test]
fn the_text_report() {
    let mut machine = strix_halo();
    machine.cgroup_limit_bytes = 5;
    let expected = "=== Gufo Diagnostics ===\n\
        Engine Revision : abc\n\
        Schema Version  : 1.0.0\n\
        Timestamp       : 2026-12-24T08:00:00Z\n\
        Overall Status  : [PASS]\n\
        \n\
        FINGERPRINT\n\
        \n\
        INVENTORY\n\
        \n\
        COMPATIBILITY\n\
        \n\
        --- Checks ---\n\
        \x20 [PASS] platform: Supported architecture: Linux x86-64\n\
        \x20     - targetArchitecture: x86_64-linux\n\
        \x20 [PASS] system: Host operating system and kernel identified\n\
        \x20     - kernelRelease: 7.3\n\
        \x20     - osName: Linux\n\
        \x20 [PASS] cpu: CPU processor topology queried\n\
        \x20     - logicalCores: 32\n\
        \x20     - modelName: Ryzen\n\
        \x20     - physicalCores: 16\n\
        \x20 [PASS] memory: Host unified memory pool identified\n\
        \x20     - availableBytes: 107374182400\n\
        \x20     - cgroupLimitBytes: 5\n\
        \x20     - memoryType: LPDDR5X\n\
        \x20     - totalBytes: 137438953472\n\
        \x20 [PASS] gpu: Strix Halo\n\
        \x20     - architecture: gfx1151\n\
        \x20     - computeUnits: 40\n\
        \x20     - driverName: amdgpu\n\
        \x20     - hipDeviceIndex: 0\n\
        \x20     - name: Radeon 8060S\n\
        \x20     - pciId: 1002:1586\n\
        \x20     - powerMode: auto\n\
        \x20 [PASS] toolchain: Toolchain and driver stack verified\n\
        \x20     - amdgpuStatus: loaded\n\
        \x20     - kernelRelease: 7.3\n\
        \x20     - rocmVersion: 10.1\n";
    assert_eq!(text(&Report::new(&machine, b"all").human()), expected);
}

#[test]
fn the_json_report() {
    let mut machine = strix_halo();
    machine.fingerprint = b"{1}";
    machine.inventory = b"{2}";
    machine.compatibility = b"{3}";
    machine.rdma = Some(Rdma::Unavailable(b"no \"rdma-core\"\n\x01"));
    let head = "{\n  \"schemaVersion\": \"1.0.0\",\n  \"engineRevision\": \"abc\",\n  \
        \"timestamp\": \"2026-12-24T08:00:00Z\",\n  \"status\": \"WARN\",\n  \
        \"fingerprintId\": \"id\",\n  \"fingerprint\": {1},\n  \"inventory\": {2},\n  \
        \"compatibility\": {3},\n  \"checks\": [\n";
    let expected = head.to_string()
        + "    {\n      \"name\": \"rdma\",\n      \"status\": \"WARN\",\n      \
           \"message\": \"TP=2 cannot use RDMA: no \\\"rdma-core\\\"\\n\\u0001\",\n      \
           \"details\": {}\n    }\n  ],\n  \"warnings\": [],\n  \"errors\": []\n}\n";
    assert_eq!(text(&Report::new(&machine, b"rdma").json()), expected);

    machine.rdma = None;
    machine.gpu_supported = false;
    machine.gpu_architecture = b"gfx1102";
    machine.hip_device_index = -1;
    machine.target_platform = b"arm-linux";
    let json = text(&Report::new(&machine, b"all").json());
    assert!(json.contains(
        "      \"details\": {\n        \"targetArchitecture\": \"arm-linux\"\n      }\n    },\n"
    ));
    assert!(json.ends_with(
        "  \"errors\": [\n    \"Unsupported platform architecture detected\",\n    \
         \"Unsupported GPU architecture: gfx1102\"\n  ]\n}\n"
    ));
    assert!(!json.contains("hipDeviceIndex"));
    let human = text(&Report::new(&machine, b"all").human());
    assert!(human.ends_with(
        "\n--- Errors ---\n  [ERROR] Unsupported platform architecture detected\n  \
         [ERROR] Unsupported GPU architecture: gfx1102\n"
    ));
}

#[test]
fn the_worst_check_or_an_unsupported_machine_decides_the_status() {
    let status = |machine: &Machine<'_>| Report::new(machine, b"all").status;
    assert_eq!(status(&strix_halo()), Status::Pass);
    let no_npu = Machine { npu: Some(Npu::default()), ..strix_halo() };
    assert_eq!(status(&no_npu), Status::Warn);
    assert_eq!(status(&Machine { compatible: false, ..strix_halo() }), Status::Fail);
    assert_eq!(status(&Machine { gpu_supported: false, ..no_npu }), Status::Fail);
}

#[test]
fn the_gpu_check_names_another_hip_device() {
    let mut machine = strix_halo();
    machine.hip_device_index = 1;
    let check = gpu_check(&machine, &mut Vec::new());
    assert_eq!(check.status, Status::Warn);
    assert_eq!(
        text(&check.message),
        "Strix Halo is HIP device 1; inference uses device 0, run with ROCR_VISIBLE_DEVICES=1"
    );
    machine.gpu_availability = b"available (no HIP device at 0000:c5:00.0)";
    let check = gpu_check(&machine, &mut Vec::new());
    assert_eq!(check.status, Status::Warn);
    assert_eq!(text(&check.message), "Strix Halo is available (no HIP device at 0000:c5:00.0)");
    machine.gpu_supported = false;
    machine.gpu_architecture = b"gfx1102";
    let mut errors = Vec::new();
    let check = gpu_check(&machine, &mut errors);
    assert_eq!(check.status, Status::Fail);
    assert_eq!(
        text(&check.message),
        "Unsupported GPU architecture: expected gfx1151 (Strix Halo or Gorgon Halo), gfx1150 \
         (Strix Point or Gorgon Point) or gfx1103 (Phoenix or Hawk Point), detected gfx1102"
    );
    assert_eq!(errors, [b"Unsupported GPU architecture: gfx1102"]);
}

#[test]
fn the_gtt_check_asks_for_the_bios_setting_first() {
    // #2105: 30 GiB of RAM beside a 96 GiB reserve, and half of it as GTT.
    let mut gtt = GttAdvice {
        total_bytes: 15 * GIB,
        used_bytes: 7,
        vram_bytes: 96 * GIB,
        recommended_bytes: 26 * GIB,
        below_recommended: true,
        bios_reserve: true,
    };
    let check = gtt_check(&gtt, 30 * GIB);
    assert_eq!(check.status, Status::Warn);
    assert_eq!(
        text(&check.message),
        "The BIOS reserves 96.0 GiB as GPU memory, leaving 30.0 GiB of RAM and a GTT limit of \
         15.0 GiB; set the UMA frame buffer to its 512 MiB minimum, then rerun gufo diagnose for \
         the amdgpu.gttsize to boot with (see docs/install/host.md)"
    );
    let pair = |key: &str, value: u64| (key.to_string(), value.to_string());
    assert_eq!(
        details(&check),
        [
            pair("recommendedBytes", 26 * GIB),
            pair("totalBytes", 15 * GIB),
            pair("usedBytes", 7),
            pair("vramBytes", 96 * GIB)
        ]
    );
    gtt.bios_reserve = false;
    gtt.vram_bytes = 0;
    let check = gtt_check(&gtt, 30 * GIB);
    assert_eq!(check.status, Status::Warn);
    assert_eq!(
        text(&check.message),
        "GTT limit 15.0 GiB is well below RAM less 4 GiB (26.0 GiB); boot with \
         amdgpu.gttsize=26624 ttm.pages_limit=6815744 (see docs/install/host.md)"
    );
    assert_eq!(check.details.len(), 3);
    gtt.below_recommended = false;
    let check = gtt_check(&gtt, 30 * GIB);
    assert_eq!(check.status, Status::Pass);
    assert_eq!(text(&check.message), "GTT limit 15.0 GiB reaches RAM less 4 GiB (26.0 GiB)");
}

#[test]
fn the_npu_check_tells_absent_from_unopened() {
    let check = npu_check(&Npu::default());
    assert_eq!(
        (check.status, text(&check.message)),
        (Status::Warn, "No XDNA NPU found (no amdxdna accel node)".into())
    );
    assert_eq!(details(&check), [("devices".into(), "0".into())]);
    let mut npu = Npu {
        device_count: 1,
        node: b"accel0",
        driver: b"amdxdna",
        pci_id: b"1022:17f0",
        firmware: b"1.2",
        opened: Some(Ok(b"RyzenAI")),
    };
    let check = npu_check(&npu);
    assert_eq!(
        (check.status, text(&check.message)),
        (Status::Pass, "XDNA NPU accel0 opens through XRT".into())
    );
    let keys: Vec<String> = details(&check).into_iter().map(|(key, _)| key).collect();
    assert_eq!(keys, ["devices", "driver", "firmware", "node", "pciId", "xrtDevice"]);
    npu.opened = Some(Err(b"no XRT"));
    let check = npu_check(&npu);
    assert_eq!(
        (check.status, text(&check.message)),
        (Status::Warn, "XDNA NPU accel0 found, but XRT cannot open it: no XRT".into())
    );
    assert_eq!(check.details.len(), 5);
}

#[test]
fn the_rdma_check_lists_ports_and_unopened_devices() {
    let message = |rdma: &Rdma<'_>| {
        let check = rdma_check(rdma);
        (check.status, text(&check.message))
    };
    assert_eq!(
        message(&Rdma::Unlisted(b"denied")),
        (Status::Warn, "libibverbs loads, but the RDMA device list cannot be read: denied".into())
    );
    assert_eq!(
        message(&Rdma::Devices(Vec::new())),
        (Status::Pass, "libibverbs loads; no RDMA device (only TP=2 over RDMA needs one)".into())
    );
    let ports = [port(1, true, 5, 2, (4, 2)), port(2, false, 0, 1, (0, 0))];
    let mut devices = vec![RdmaDevice { name: b"usb4_rdma0", error: b"", ports: &ports }];
    assert_eq!(
        message(&Rdma::Devices(devices.clone())),
        (Status::Pass, "libibverbs loads; 1 RDMA device(s), 1 active port(s)".into())
    );
    devices.push(RdmaDevice { name: b"mlx5_0", error: b"Permission denied", ports: &[] });
    let check = rdma_check(&Rdma::Devices(devices));
    assert_eq!(check.status, Status::Warn);
    assert_eq!(
        text(&check.message),
        "libibverbs loads; 2 RDMA device(s), 1 active port(s); 1 cannot be opened (check \
         /dev/infiniband permissions)"
    );
    let pair = |key: &str, value: &str| (key.to_string(), value.to_string());
    assert_eq!(
        details(&check),
        [
            pair("devices", "2"),
            pair("mlx5_0", "Permission denied"),
            pair("usb4_rdma0:1", "active, mtu 4096, ethernet, 4 GIDs (2 RoCE v2)"),
            pair("usb4_rdma0:2", "down, mtu unknown, infiniband, 0 GIDs"),
        ]
    );
}

#[test]
#[allow(unsafe_code)]
fn a_section_gets_its_gtt_and_the_npu_state() {
    let mut inventory = Inventory::collect(&Sysfs::new("none", "none"), &Host::default());
    inventory.memory.cgroup_limit_bytes = 92 * GIB;
    inventory.memory.total_bytes = 128 * GIB;
    inventory.gpu.gtt = Some(Gtt { total_bytes: GIB, used_bytes: 0, vram_bytes: 0 });
    let texts = Texts::new(&inventory, b"npu", false);
    // SAFETY: zeros are null pointers, empty ranges and false.
    let (mut machine, mut npu): (GufoCliMachine, GufoCliNpu) = unsafe { std::mem::zeroed() };
    npu.xrt_device = GufoCliBytes::new(b"NPU");
    npu.error = GufoCliBytes::new(b"no driver");
    // SAFETY: what `machine` points to is alive.
    let read = unsafe { Machine::read(&machine, &inventory, &texts, "", b"npu") };
    assert_eq!((read.cgroup_limit_bytes, read.hip_device_index), (92 * GIB, -1));
    assert!(read.npu.is_none() && read.gtt.is_none() && read.rdma.is_none());
    for section in [&b"all"[..], b"inventory", b"gpu"] {
        // SAFETY: as above.
        let read = unsafe { Machine::read(&machine, &inventory, &texts, "now", section) };
        assert_eq!(read.timestamp, b"now");
        assert!(read.gtt.unwrap().below_recommended);
    }
    for (devices, opens, opened) in [
        (0, false, None),
        (1, false, Some(Err(&b"no driver"[..]))),
        (1, true, Some(Ok(&b"NPU"[..]))),
    ] {
        (npu.device_count, npu.opens) = (devices, opens);
        machine.npu = &raw const npu;
        // SAFETY: as above.
        let read = unsafe { Machine::read(&machine, &inventory, &texts, "", b"npu") };
        assert_eq!(read.npu.unwrap().opened, opened);
    }
}

#[test]
#[allow(unsafe_code)]
fn memory_that_cannot_be_pinned_warns_and_does_not_fail() {
    let mut machine = strix_halo();
    machine.host_pin = Some(HostPin { trial_bytes: 16 << 20, limit_bytes: None, failure: None });
    let report = Report::new(&machine, b"gpu");
    let check = report.checks.last().unwrap();
    assert_eq!((check.name, check.status), ("pinning", Status::Pass));
    assert_eq!(text(&check.message), "Host memory can be pinned (a 16 MiB trial)");
    let pair = |key: &str, value: &str| (key.to_owned(), value.to_owned());
    assert_eq!(
        details(check),
        [pair("lockedMemoryLimitBytes", "unlimited"), pair("trialBytes", "16777216")]
    );

    let inventory = Inventory::collect(&Sysfs::new("none", "none"), &Host::default());
    let texts = Texts::new(&inventory, b"gpu", false);
    let mut pin = GufoCliHostPin {
        pinned: false,
        trial_bytes: 16 << 20,
        limit_bytes: 8 << 20,
        failure: GufoCliBytes::new(b"cannot pin"),
    };
    // SAFETY: zeros are null pointers.
    let mut host: GufoCliMachine = unsafe { std::mem::zeroed() };
    host.host_pin = &raw const pin;
    // SAFETY: what `host` points to is alive.
    let read = unsafe { Machine::read(&host, &inventory, &texts, "", b"gpu") };
    machine.host_pin = read.host_pin;
    let report = Report::new(&machine, b"gpu");
    assert_eq!(report.status, Status::Warn);
    assert!(report.errors.is_empty());
    let check = report.checks.last().unwrap();
    assert_eq!((check.name, check.status), ("pinning", Status::Warn));
    assert_eq!(text(&check.message), "cannot pin");
    assert_eq!(details(check)[0], pair("lockedMemoryLimitBytes", "8388608"));
    let json = text(&report.json());
    assert!(json.contains("\"name\": \"pinning\",\n      \"status\": \"WARN\""), "{json}");

    (pin.pinned, pin.limit_bytes) = (true, u64::MAX);
    host.host_pin = &raw const pin;
    // SAFETY: as above.
    let read = unsafe { Machine::read(&host, &inventory, &texts, "", b"gpu") }.host_pin.unwrap();
    assert!(read.failure.is_none() && read.limit_bytes.is_none());
}

#[test]
#[allow(unsafe_code)]
fn a_gpu_the_system_refuses_fails() {
    let inventory = Inventory::collect(&Sysfs::new("none", "none"), &Host::default());
    let texts = Texts::new(&inventory, b"gpu", false);
    // SAFETY: zeros are null pointers.
    let mut host: GufoCliMachine = unsafe { std::mem::zeroed() };
    // SAFETY: what `host` points to is alive.
    let read = unsafe { Machine::read(&host, &inventory, &texts, "", b"gpu") };
    assert!(read.gpu_refusal.is_empty());
    host.gpu_refusal = GufoCliBytes::new(b"no mapping");
    // SAFETY: as above.
    let read = unsafe { Machine::read(&host, &inventory, &texts, "", b"gpu") };

    // HIP lists the GPU as usual.
    let mut machine = Machine { gpu_refusal: read.gpu_refusal, ..strix_halo() };
    let report = Report::new(&machine, b"gpu");
    assert_eq!(report.status, Status::Fail);
    assert_eq!(report.checks[0].status, Status::Fail);
    assert_eq!(text(&report.checks[0].message), "Strix Halo cannot be used: no mapping");
    assert_eq!(report.errors, [b"Strix Halo cannot be used"]);

    // An unsupported GPU stays the first thing to know.
    machine.gpu_supported = false;
    let report = Report::new(&machine, b"gpu");
    assert!(text(&report.checks[0].message).starts_with("Unsupported GPU architecture"));
}
