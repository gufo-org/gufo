//! Whether Gufo runs on the machine, and what to change where it does not.

use crate::inventory::Inventory;
use crate::text::Json;

#[derive(Debug, Clone)]
struct Item {
    component: &'static str,
    detected: Vec<u8>,
    required: Vec<u8>,
    evidence: &'static str,
    /// What to change on an unsupported machine.
    remediation: Option<Vec<u8>>,
}

impl Item {
    fn verdict(&self) -> &'static str {
        verdict(self.remediation.is_none())
    }
}

fn verdict(supported: bool) -> &'static str {
    if supported { "supported" } else { "unsupported" }
}

#[derive(Debug, Clone)]
pub struct Compatibility {
    items: Vec<Item>,
}

impl Compatibility {
    /// The checks that `section` of the report has.
    pub fn evaluate(inventory: &Inventory, section: &[u8]) -> Self {
        let everything = matches!(section, b"all" | b"inventory");
        let mut items = Vec::new();
        if everything || section == b"platform" {
            items.push(platform(inventory));
        }
        if everything || section == b"gpu" {
            items.push(gpu(inventory));
        }
        if everything {
            items.push(driver(inventory));
        }
        Self { items }
    }

    pub fn supported(&self) -> bool {
        self.items.iter().all(|item| item.remediation.is_none())
    }

    pub fn json(&self) -> Vec<u8> {
        let mut items = b"[\n".to_vec();
        for (index, item) in self.items.iter().enumerate() {
            let mut json = Json::nested(2);
            json.text("component", item.component);
            json.text("verdict", item.verdict());
            json.text("detectedValue", &item.detected);
            json.text("requiredValue", &item.required);
            json.text("evidence", item.evidence);
            json.text("remediationHint", item.remediation.as_deref().unwrap_or(b"None"));
            items.extend_from_slice(b"    ");
            items.extend_from_slice(&json.finish_bare());
            let last = index + 1 == self.items.len();
            items.extend_from_slice(if last { b"\n" } else { b",\n" });
        }
        items.extend_from_slice(b"  ]");
        let mut json = Json::new();
        json.text("overallVerdict", verdict(self.supported()));
        json.raw("items", &items);
        json.finish()
    }

    pub fn human(&self) -> Vec<u8> {
        let overall = verdict(self.supported());
        let mut out = format!("=== Compatibility Verdict: [{overall}] ===\n\n").into_bytes();
        for item in &self.items {
            let title = format!("  - {} [{}]\n", item.component, item.verdict());
            out.extend_from_slice(title.as_bytes());
            let mut line = |label: &[u8], value: &[u8]| {
                out.extend_from_slice(&[b"      ", label, b": ", value, b"\n"].concat());
            };
            line(b"Detected   ", &item.detected);
            line(b"Required   ", &item.required);
            if let Some(remediation) = &item.remediation {
                line(b"Remediation", remediation);
            }
        }
        out
    }
}

fn platform(inventory: &Inventory) -> Item {
    let target = &inventory.toolchain.target_platform;
    let supported = matches!(&target[..], b"x86_64-linux" | b"x86_64-windows");
    Item {
        component: "platform",
        detected: target.clone(),
        required: b"x86_64-linux or x86_64-windows".to_vec(),
        evidence: "CPU architecture / host OS",
        remediation: (!supported)
            .then(|| b"gufo supports Linux x86-64 and Windows x86-64".to_vec()),
    }
}

fn gpu(inventory: &Inventory) -> Item {
    let detected = &inventory.gpu.architecture;
    let needed: &[u8] = b"gufo requires an AMD RDNA 3 or RDNA 3.5 integrated GPU: gfx1151 (Strix \
        Halo, Radeon 8060S/8050S; Gorgon Halo, Radeon 8065S), gfx1150 \
        (Strix Point or Gorgon Point, Radeon 890M/880M), or gfx1103 \
        (Phoenix or Hawk Point, Radeon 780M). Detected: ";
    Item {
        component: "gpu",
        detected: detected.clone(),
        required: b"gfx1151, gfx1150, or gfx1103".to_vec(),
        evidence: inventory.gpu.source,
        remediation: (!inventory.supported_gpu()).then(|| [needed, detected].concat()),
    }
}

fn driver(inventory: &Inventory) -> Item {
    let linux = inventory.toolchain.os_name == b"Linux";
    let driver: &[u8] = if linux { b"amdgpu" } else { &inventory.gpu.driver };
    let status = inventory.toolchain.amdgpu_status;
    let hint: &[u8] = if linux {
        b"Ensure Linux kernel >= 6.10 with the amdgpu driver loaded"
    } else {
        b"Install an AMD graphics driver with HIP support"
    };
    Item {
        component: "kernel_driver",
        detected: [driver, b": ", status.as_bytes()].concat(),
        required: [driver, b": loaded"].concat(),
        evidence: if linux { "/sys/class/drm" } else { "HIP device enumeration" },
        remediation: (status != "loaded").then(|| hint.to_vec()),
    }
}
