//! Named input prefixes, as in a checkpoint's
//! config_sentence_transformers.json `prompts`.

use gufo_json::{Limits, Value, ValueError, parse_value};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

const FILE: &str = "config_sentence_transformers.json";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prompts {
    pub by_name: BTreeMap<Vec<u8>, Vec<u8>>,
    /// Applied when a request names none; empty applies none.
    pub default_name: Vec<u8>,
}

impl Prompts {
    /// Why the default prompt cannot be applied.
    pub(crate) fn check_default(&self) -> Result<(), Vec<u8>> {
        if self.default_name.is_empty() || self.by_name.contains_key(&self.default_name) {
            return Ok(());
        }
        let name = &self.default_name[..];
        Err([b"--default-prompt-name '", name, b"' is not a prompt of this model"].concat())
    }
}

/// Reads the prompts of the checkpoint in `model_root`. A missing file has
/// none; a malformed one fails with a message that names it.
pub(crate) fn load(model_root: &Path) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, Vec<u8>> {
    let path = model_root.join(FILE);
    let failed =
        |reason: &str| [path.as_os_str().as_encoded_bytes(), b": ", reason.as_bytes()].concat();
    let Ok(mut file) = std::fs::File::open(&path) else { return Ok(BTreeMap::new()) };
    let mut text = Vec::new();
    file.read_to_end(&mut text).map_err(|error| failed(&error.to_string()))?;
    parse(&text).map_err(|reason| failed(&reason))
}

fn parse(text: &[u8]) -> Result<BTreeMap<Vec<u8>, Vec<u8>>, String> {
    let root = parse_value(text, Limits::NONE).map_err(|error| match error {
        ValueError::Rejected(reason) => format!("JSON parse error: {reason}"),
        ValueError::TooLarge | ValueError::NoMemory => "out of memory".to_owned(),
        ValueError::Internal => "JSON parser failed".to_owned(),
    })?;
    let table = match root.get("prompts") {
        None | Some(Value::Null) => return Ok(BTreeMap::new()),
        Some(Value::Object(table)) => table,
        Some(_) => return Err("'prompts' must be an object".to_owned()),
    };
    table
        .into_iter()
        .map(|(name, prefix)| match prefix.as_str() {
            Some(prefix) => Ok((name.clone().into_bytes(), prefix.as_bytes().to_vec())),
            None => Err(format!("prompt '{name}' must be a string")),
        })
        .collect()
}
