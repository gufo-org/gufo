//! The models extensions offer (catalog.cpp): each extension declares its
//! models' components in extension.json ("models") and pins every file's
//! size and SHA-256 in models.lock.json. Built-in extensions come from
//! `Config::builtin_models`; installed ones from their pinned source.

use super::{pattern, registry};
use crate::config::Config;
use crate::error::{Error, Result, parse};
use crate::fields::{array, member_str, object_member, text};
use crate::fs;
use crate::host::Host;
use crate::store;
use gufo_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct File {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// A catalog component, or an installed one (with an empty `install`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Component {
    pub role: String,
    /// The command-line option its path fills, or empty.
    pub option: String,
    /// "required", "default" or "optional".
    pub install: &'static str,
    pub repo: String,
    pub revision: String,
    pub entry: String,
    /// Paths are relative to the model directory. A catalog component that
    /// installs into its own subdirectory also records that directory here,
    /// so a download can strip it to reach the repository path.
    pub files: Vec<File>,
    pub directory: String,
}

impl Component {
    /// `file`'s path in the component's repository.
    pub fn repository_path<'a>(&self, file: &'a File) -> &'a str {
        match self.directory.is_empty() {
            true => &file.path,
            false => file.path.get(self.directory.len() + 1..).unwrap_or(&file.path),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Model {
    pub id: String,
    pub provider: String,
    pub license: String,
    pub description: String,
    pub extension: String,
    pub extension_version: String,
    /// "built-in", "installed" or "not installed".
    pub extension_status: &'static str,
    /// Set by `"automatic_download": false`: `gufo serve` never downloads it,
    /// only `gufo model install` does.
    pub manual_download: bool,
    pub components: Vec<Component>,
}

pub fn find<'a>(components: &'a [Component], role: &[u8]) -> Option<&'a Component> {
    components.iter().find(|c| c.role.as_bytes() == role)
}

#[derive(Debug, Default)]
pub struct Catalog {
    pub models: Vec<Model>,
    /// Extensions whose models could not be read, with the reason.
    pub problems: Vec<Vec<u8>>,
}

impl Catalog {
    pub fn find(&self, id: &[u8]) -> Option<&Model> {
        self.models.iter().find(|model| model.id.as_bytes() == id)
    }

    /// A failure's message becomes a problem after `prefix`; other errors
    /// end the command, as C++ caught only a `std::exception`.
    pub fn problem<T>(&mut self, prefix: &str, result: Result<T>) -> Result<Option<T>> {
        match result {
            Err(Error::Message(text)) => {
                self.problems.push([prefix.as_bytes(), &text].concat());
                Ok(None)
            }
            result => result.map(Some),
        }
    }

    /// Adds one extension's models; a broken extension becomes a problem.
    pub fn add(
        &mut self,
        models: Result<Vec<Model>>,
        name: &str,
        status: &'static str,
    ) -> Result<()> {
        let models = self.problem(&format!("{name}: "), models)?;
        for mut model in models.unwrap_or_default() {
            if let Some(other) = self.find(model.id.as_bytes()) {
                let (id, by) = (&model.id, &other.extension);
                let problem = format!("{name}: model {id} is already provided by {by}");
                self.problems.push(problem.into_bytes());
                continue;
            }
            model.extension_status = status;
            self.models.try_reserve(1)?;
            self.models.push(model);
        }
        Ok(())
    }
}

/// The string array `key` (absent is empty).
pub fn strings(object: &Value, key: &str) -> Result<Vec<String>> {
    let bad = || message!("{key} must be an array of strings");
    let Some(value) = object.get(key) else {
        return Ok(Vec::new());
    };
    let text = |item: &Value| item.as_str().map(str::to_owned).ok_or_else(bad);
    value.as_array().ok_or_else(bad)?.iter().map(text).collect()
}

/// The lock pins an exact byte count. Work from the original JSON digits so
/// decimal points and exponents cannot round an invalid size to an integer.
pub(super) fn byte_count(token: &str) -> Option<u64> {
    if let Ok(bytes) = token.parse::<u64>() {
        return Some(bytes);
    }
    let (mantissa, exponent) = token.split_once(['e', 'E']).unwrap_or((token, "0"));
    let unsigned = mantissa.strip_prefix('-').unwrap_or(mantissa);
    if unsigned.bytes().all(|b| matches!(b, b'0' | b'.')) {
        return Some(0);
    }
    if mantissa.starts_with('-') {
        return None;
    }
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let exponent = exponent.parse::<i64>().ok()?;
    let shift = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
    let digits = whole.bytes().chain(fraction.bytes());
    let mut length = whole.len() + fraction.len();
    if shift < 0 {
        let discard = usize::try_from(shift.unsigned_abs()).ok()?;
        length = length.checked_sub(discard)?;
        if digits.clone().skip(length).any(|byte| byte != b'0') {
            return None;
        }
    }
    let bytes = digits
        .take(length)
        .try_fold(0u64, |n, digit| n.checked_mul(10)?.checked_add(u64::from(digit - b'0')))?;
    bytes.checked_mul(10u64.checked_pow(u32::try_from(shift.max(0)).ok()?)?)
}

fn component(declared: &Value, lock: Option<&Value>) -> Result<Component> {
    let mut component = Component::default();
    let role = text(declared, "role");
    if !pattern::role(role.as_bytes()) {
        return Err(message!("invalid component role '{role}'"));
    }
    let fail = |text: &str| message!("component {role}: {text}");
    component.option = text(declared, "option");
    // Without an option the model finds the files in its own directory.
    if !component.option.is_empty() && !pattern::option(component.option.as_bytes()) {
        return Err(fail(&format!("invalid option '{}'", component.option)));
    }
    component.install = match member_str(declared, "install") {
        "required" => "required",
        "default" => "default",
        "optional" => "optional",
        _ => return Err(message!("install must be required, default or optional")),
    };
    let Some(source) = declared.get("source").filter(|s| s.as_object().is_some()) else {
        return Err(fail("missing source"));
    };
    (component.repo, component.revision) = (text(source, "hf"), text(source, "revision"));
    if !pattern::repo(component.repo.as_bytes()) {
        return Err(fail("source.hf must be <owner>/<name>"));
    }
    if !pattern::hex(component.revision.as_bytes(), 40) {
        return Err(fail("source.revision must be a 40-hex commit"));
    }
    let Some(lock) = lock.filter(|lock| lock.as_object().is_some()) else {
        return Err(fail("not in models.lock.json; run tools/models/lock.py"));
    };
    let same = |key| Ok::<_, Error>(strings(lock, key)? == strings(declared, key)?);
    let current = lock.get("source").is_some_and(|locked| {
        member_str(locked, "hf") == component.repo
            && member_str(locked, "revision") == component.revision
    });
    if !current || !same("include")? || !same("exclude")? {
        return Err(fail("models.lock.json is stale; run tools/models/lock.py"));
    }
    let files = array(lock, "files").unwrap_or_default();
    if files.is_empty() {
        return Err(fail("the lock lists no files"));
    }
    for item in files {
        let (path, sha256) = (text(item, "path"), text(item, "sha256"));
        if !safe_relative_path(path.as_bytes()) {
            return Err(fail(&format!("unsafe file path '{path}'")));
        }
        if !pattern::hex(sha256.as_bytes(), 64) {
            return Err(fail(&format!("{path} has no SHA-256")));
        }
        let size = item
            .get("size")
            .and_then(Value::as_number)
            .and_then(|n| n.token())
            .and_then(byte_count);
        let Some(size) = size else {
            return Err(fail(&format!("{path} has no size")));
        };
        component.files.try_reserve(1)?;
        component.files.push(File { path, size, sha256 });
    }
    component.entry = text(declared, "entry");
    let entry = &component.entry;
    if entry.is_empty() {
        if component.files.len() != 1 {
            return Err(fail("several files: name the entry, or \".\" for the model directory"));
        }
        component.entry = component.files[0].path.clone();
    } else if entry != "." && !component.files.iter().any(|f| &f.path == entry) {
        return Err(fail(&format!("entry {entry} is not one of its files")));
    } else if entry == "." && component.option.is_empty() {
        return Err(fail("without an option, name the entry the model looks for"));
    } else if entry == "." && component.option != "--model" {
        // A whole repository beside the model's own goes into a directory
        // named by its role, so files such as config.json don't collide.
        for file in &mut component.files {
            file.path = format!("{role}/{}", file.path);
        }
        component.entry = role.clone();
        component.directory = role.clone();
    }
    component.role = role;
    Ok(component)
}

fn model(declared: &Value, lock: &Value) -> Result<Model> {
    let mut model = Model::default();
    let id = text(declared, "id");
    if !pattern::id(id.as_bytes()) || id.contains("..") {
        return Err(message!("invalid model id '{id}'"));
    }
    let fail = |text: &[u8]| Error::Message([format!("model {id}: ").as_bytes(), text].concat());
    model.provider = text(declared, "provider");
    model.license = text(declared, "license");
    model.description = text(declared, "description");
    if model.provider.is_empty() {
        return Err(fail(b"missing provider"));
    }
    if let Some(value) = declared.get("automatic_download") {
        let automatic = value.as_bool();
        model.manual_download =
            !automatic.ok_or_else(|| fail(b"automatic_download must be true or false"))?;
    }
    let components = array(declared, "components").unwrap_or_default();
    if components.is_empty() {
        return Err(fail(b"no components"));
    }
    let locked = lock.as_object().and_then(|lock| lock.get(&id));
    let locked = locked.and_then(Value::as_object);
    let parsed = &mut model.components;
    for item in components {
        let role_lock = locked.and_then(|locked| locked.get(member_str(item, "role")));
        let checked = component(item, role_lock).and_then(|component| {
            if find(parsed, component.role.as_bytes()).is_some() {
                return Err(message!("duplicate component {}", component.role));
            }
            if component.option == "--model" && component.install != "required" {
                return Err(message!("the --model component must be required"));
            }
            Ok(component)
        });
        match checked {
            Err(Error::Message(text)) => return Err(fail(&text)),
            checked => parsed.push(checked?),
        }
    }
    if parsed.iter().filter(|c| c.option == "--model").count() != 1 {
        return Err(fail(b"exactly one component must fill --model"));
    }
    let drafts = parsed.iter().filter(|c| super::is_draft(c) && c.install != "optional");
    let drafts: Vec<&str> = drafts.map(|c| c.role.as_str()).collect();
    if drafts.len() > 1 {
        let text = format!(
            "only one draft model can be installed by default, not {}; make the others optional",
            drafts.join(" and ")
        );
        return Err(fail(text.as_bytes()));
    }
    // Components share the model directory: one path, one file.
    let files: Vec<&File> = parsed.iter().flat_map(|c| &c.files).collect();
    for (at, file) in files.iter().enumerate() {
        let clash = |other: &&&File| other.path == file.path && other.sha256 != file.sha256;
        if files[..at].iter().any(|other| clash(&other)) {
            return Err(fail(format!("two files at {}", file.path).as_bytes()));
        }
    }
    model.id = id;
    Ok(model)
}

/// Validates one extension's models against its lock.
pub fn parse_models(models: &Value, lock: &Value, name: &str, version: &str) -> Result<Vec<Model>> {
    let items = models.as_array();
    let items = items.ok_or_else(|| message!("models must be an array"))?;
    let mut parsed: Vec<Model> = Vec::new();
    for item in items {
        let mut model = model(item, lock)?;
        if parsed.iter().any(|other| other.id == model.id) {
            return Err(message!("duplicate model {}", model.id));
        }
        (model.extension, model.extension_version) = (name.to_owned(), version.to_owned());
        parsed.push(model);
    }
    Ok(parsed)
}

/// An installed extension's models and their lock, if it declares any.
fn installed_models(source: &std::path::Path) -> Result<Option<(Value, Value)>> {
    let (manifest, _) = store::manifest(source)?;
    let Some(models) = manifest.get("models") else {
        return Ok(None);
    };
    let path = source.join("models.lock.json");
    let lock = match fs::exists(&path)? {
        true => parse(&fs::read_text(&path)?)?,
        false => empty(),
    };
    let locked = lock.get("models").cloned();
    Ok(Some((models.clone(), locked.unwrap_or_else(empty))))
}

pub fn empty() -> Value {
    Value::Object(Default::default())
}

/// The built-in and installed extensions' models, by ID; an installed
/// extension replaces a built-in of the same name. With `include_registry`,
/// also those of reviewed registry extensions not available locally.
pub fn load(host: &mut impl Host, config: &Config, include_registry: bool) -> Result<Catalog> {
    let mut catalog = Catalog::default();
    let directory = store::directory(config);
    let read = directory.clone().and_then(|store| store::read(&store));
    let installed = catalog.problem("installed extensions: ", read)?;
    let (installed, store) = (installed.unwrap_or_default(), directory.unwrap_or_default());
    for extension in &installed {
        let (name, version) = (&extension.name, &extension.version);
        let models = installed_models(&store::source_directory(&store, name));
        if let Some((models, lock)) = catalog.problem(&format!("{name}: "), models)?.flatten() {
            let parsed = parse_models(&models, &lock, name, version);
            catalog.add(parsed, name, "installed")?;
        }
    }
    let builtin = parse(&config.builtin_models)?;
    let entries = builtin.as_array().unwrap_or_default();
    for entry in entries {
        let name = member_str(entry, "name");
        if installed.iter().any(|extension| extension.name == name) {
            continue;
        }
        let models = entry.get("models").cloned();
        let models = models.unwrap_or(Value::Array(Vec::new()));
        let lock = object_member(entry, "lock").and_then(|lock| lock.get("models"));
        let version = member_str(entry, "version");
        let parsed = parse_models(&models, lock.unwrap_or(&empty()), name, version);
        catalog.add(parsed, name, "built-in")?;
    }
    if include_registry {
        let builtins = entries.iter().map(|entry| member_str(entry, "name"));
        let local: Vec<&str> = installed.iter().map(|e| e.name.as_str()).chain(builtins).collect();
        let cache = match store.as_os_str().is_empty() {
            true => store.clone(),
            false => store.join(".registry-metadata"),
        };
        registry::add(host, config, &mut catalog, &local, &cache)?;
    }
    catalog.models.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(catalog)
}

/// True when `path` is a safe relative path inside a model directory.
pub fn safe_relative_path(path: &[u8]) -> bool {
    let part = |part: &[u8]| !matches!(part, b"" | b"." | b"..");
    let unsafe_byte = |c: &u8| matches!(c, b'\\' | b':' | 0);
    !path.is_empty() && !path.iter().any(unsafe_byte) && path.split(|&c| c == b'/').all(part)
}
