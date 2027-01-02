//! `gufo diagnose --validate-artifact`: whether a file is an artifact that
//! `gufo diagnose` wrote, unchanged where a fingerprint covers it.

use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use gufo_json::{Limits, Numbers, Object, Value, ValueError, dump, parse_value};
use gufo_machine_inventory::arch;
use gufo_machine_inventory::fingerprint::Canonical;

use crate::SCHEMA;

const MAX_BYTES: usize = 16 << 20;
/// The largest whole number a JSON number holds exactly.
const MAX_WHOLE: u64 = 9_007_199_254_740_991;

#[derive(Debug, Clone)]
pub struct Validation {
    /// The current one until the artifact gives its own.
    schema_version: String,
    fingerprint_id: String,
    errors: Vec<String>,
    warnings: Vec<String>,
}

impl Default for Validation {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA.into(),
            fingerprint_id: String::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

type Checked<T> = Result<T, String>;

fn object<'a>(parent: &'a Value, name: &str) -> Checked<&'a Value> {
    let value = parent.get(name).filter(|value| value.as_object().is_some());
    value.ok_or_else(|| format!("Expected object '{name}'"))
}

fn string<'a>(object: &'a Value, name: &str) -> Checked<&'a str> {
    object.get(name).and_then(Value::as_str).ok_or_else(|| format!("Expected string '{name}'"))
}

fn boolean(object: &Value, name: &str) -> Checked<bool> {
    object.get(name).and_then(Value::as_bool).ok_or_else(|| format!("Expected boolean '{name}'"))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, clippy::cast_sign_loss)]
fn whole(object: &Value, name: &str, maximum: u64) -> Checked<u64> {
    let number = object.get(name).and_then(Value::as_number).map(gufo_json::Number::value);
    number
        .filter(|value| (0.0..=maximum as f64).contains(value) && value.fract() == 0.0)
        .map(|value| value as u64)
        .ok_or_else(|| format!("Expected bounded unsigned integer '{name}'"))
}

fn count(object: &Value, name: &str) -> Checked<u32> {
    whole(object, name, u32::MAX.into()).map(|value| u32::try_from(value).unwrap_or(u32::MAX))
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn contains_local_metadata(value: &Value) -> bool {
    match value {
        Value::String(text) => text.contains("/home/"),
        Value::Array(items) => items.iter().any(contains_local_metadata),
        Value::Object(object) => object.members().iter().any(|(name, member)| {
            matches!(name.as_str(), "hostname" | "username" | "secret")
                || contains_local_metadata(member)
        }),
        _ => false,
    }
}

fn fingerprint_of(block: &Value) -> Checked<String> {
    let text = |name| string(block, name).map(str::as_bytes);
    // In the order of the messages for a block with several faults.
    Ok(Canonical {
        schema_version: text("schemaVersion")?,
        cpp_standard: text("cppStandard")?,
        cpu_architecture: text("cpuArchitecture")?,
        cpu_logical_cores: count(block, "cpuLogicalCores")?,
        cpu_model: text("cpuModel")?,
        cpu_physical_cores: count(block, "cpuPhysicalCores")?,
        cxx_compiler: text("cxxCompiler")?,
        gpu_architecture: text("gpuArchitecture")?,
        gpu_compute_units: count(block, "gpuComputeUnits")?,
        gpu_driver: text("gpuDriver")?,
        gpu_name: text("gpuName")?,
        gpu_pci_id: text("gpuPciId")?,
        kernel_release: text("kernelRelease")?,
        memory_total_bytes: whole(block, "memoryTotalBytes", MAX_WHOLE)?,
        memory_type: text("memoryType")?,
        rocm_version: text("rocmVersion")?,
    }
    .id())
}

/// Bandwidth artifacts refer to a fingerprint and do not have it. The schema
/// and some hash alone are no artifact, so their structure is checked.
fn check_bandwidth(root: &Value) -> Checked<()> {
    let options = object(root, "options")?;
    for name in ["warmup", "repetitions", "durationMs", "workingSetBytes"] {
        whole(options, name, MAX_WHOLE)?;
    }
    let paths = root.get("paths").and_then(Value::as_array);
    for path in paths.ok_or("Expected bandwidth paths array")? {
        if path.as_object().is_none() {
            return Err("Expected bandwidth path object".into());
        }
        string(path, "backend")?;
        string(path, "pathName")?;
        boolean(path, "sentinelVerified")?;
        whole(path, "workingSetBytes", MAX_WHOLE)?;
        let samples = path.get("rawRepetitionsGbps").and_then(Value::as_array);
        for sample in samples.ok_or("Expected bandwidth samples array")? {
            if !sample.as_number().is_some_and(|number| number.value() >= 0.0) {
                return Err("Invalid bandwidth sample".into());
            }
        }
    }
    Ok(())
}

impl Validation {
    pub fn of_file(path: &Path) -> Self {
        let failed = |error: String| Self { errors: vec![error], ..Self::default() };
        let Ok(file) = File::open(path) else {
            return failed(format!("Could not open artifact file: {}", path.display()));
        };
        let mut content = Vec::new();
        match file.take(MAX_BYTES as u64 + 1).read_to_end(&mut content) {
            Ok(_) => Self::of(&content),
            Err(_) => failed("Could not read artifact file".into()),
        }
    }

    pub fn of(content: &[u8]) -> Self {
        let mut found = Self::default();
        if let Err(error) = found.check(content) {
            found.errors.push(error);
        }
        found
    }

    fn check_architecture(&mut self, object: &Value) -> Checked<()> {
        if object.get("gpuArchitecture").is_some() {
            let arch = string(object, "gpuArchitecture")?;
            if !arch.is_empty()
                && !arch::is_rdna35(arch.as_bytes())
                && !arch::is_rdna3(arch.as_bytes())
            {
                self.errors.push(format!("Incompatible GPU architecture: {arch}"));
            }
        }
        Ok(())
    }

    /// Records what is wrong; an `Err` is the fault that ends the check.
    fn check(&mut self, content: &[u8]) -> Checked<()> {
        if content.len() > MAX_BYTES {
            return Err("Artifact exceeds the 16 MiB limit".into());
        }
        let root = parse_value(content, Limits::NONE).map_err(|error| match error {
            ValueError::Rejected(reason) => format!("JSON parse error: {reason}"),
            ValueError::NoMemory => "std::bad_alloc".into(),
            ValueError::TooLarge | ValueError::Internal => "JSON parser failed".into(),
        })?;
        if root.as_object().is_none() {
            return Err("Artifact must be a JSON object".into());
        }
        string(&root, "schemaVersion")?.clone_into(&mut self.schema_version);
        if self.schema_version != SCHEMA {
            self.errors.push(format!("Unsupported schema version: {}", self.schema_version));
        }
        string(&root, "fingerprintId")?.clone_into(&mut self.fingerprint_id);
        if !is_sha256(&self.fingerprint_id) {
            let error = "Invalid fingerprintId: expected a lowercase hexadecimal SHA-256";
            self.errors.push(error.into());
        }
        self.check_architecture(&root)?;
        if root.get("machine").is_some() {
            self.check_architecture(object(&root, "machine")?)?;
        }
        if root.get("canonical").is_some() {
            let block = object(&root, "canonical")?;
            let id = fingerprint_of(block)?;
            if string(block, "schemaVersion")? != self.schema_version {
                self.errors.push("Canonical schemaVersion does not match the artifact".into());
            }
            if id != self.fingerprint_id {
                self.errors.push("Fingerprint ID mismatch over canonical fields".into());
            }
            self.check_architecture(block)?;
        }
        let kind = match root.get("artifactType") {
            Some(_) => string(&root, "artifactType")?,
            None => "",
        };
        match kind {
            "hipAllocation" => {
                let summary = object(&root, "summary")?;
                if !(boolean(summary, "allRequestedPathsReported")?
                    && boolean(summary, "checksumsVerified")?
                    && boolean(summary, "phasesSeparated")?
                    && string(summary, "status")? == "completed")
                {
                    let error = "HIP allocation diagnostic did not complete all paths and checks";
                    self.errors.push(error.into());
                }
            }
            "" if root.get("canonical").is_none() => check_bandwidth(&root)?,
            "" => {}
            _ => self.errors.push(format!("Unknown diagnostic artifactType: {kind}")),
        }
        if contains_local_metadata(&root) {
            let warning = "Artifact contains unredacted local host metadata or paths";
            self.warnings.push(warning.into());
        }
        Ok(())
    }

    pub fn is_valid(&self) -> bool {
        self.errors.is_empty()
    }

    pub fn json(&self) -> Vec<u8> {
        let texts =
            |list: &[String]| Value::Array(list.iter().cloned().map(Value::String).collect());
        let mut object = Object::new();
        for (name, value) in [
            ("isValid", Value::Bool(self.is_valid())),
            ("schemaVersion", Value::String(self.schema_version.clone())),
            ("fingerprintId", Value::String(self.fingerprint_id.clone())),
            ("errors", texts(&self.errors)),
            ("warnings", texts(&self.warnings)),
        ] {
            object.push(name.into(), value).expect("five members fit into memory");
        }
        let text = dump(&Value::Object(object), Numbers::Canonical);
        let mut out = text.expect("the messages fit into memory").into_bytes();
        out.push(b'\n');
        out
    }

    pub fn human(&self) -> Vec<u8> {
        let mut out = format!(
            "=== Artifact Validation Result: [{}] ===\nSchema Version  : {}\nFingerprint ID  : {}\n",
            if self.is_valid() { "VALID" } else { "INVALID" },
            self.schema_version,
            self.fingerprint_id
        );
        for (list, title, label) in
            [(&self.errors, "Errors", "ERROR"), (&self.warnings, "Warnings", "WARN")]
        {
            if !list.is_empty() {
                out += &format!("\n--- Validation {title} ---\n");
                list.iter().for_each(|text| out += &format!("  [{label}] {text}\n"));
            }
        }
        out.into_bytes()
    }
}
