//! How much a model will probably take, before it loads.

use std::fs;
use std::path::Path;

/// Directories below a model's own, as image models have them.
const DEPTH: u32 = 3;

fn is_weights(path: &Path) -> bool {
    path.extension().is_some_and(|extension| extension == "gguf" || extension == "safetensors")
}

/// The files a GGUF in several parts consists of share this start.
fn parts_prefix(name: &str) -> Option<&str> {
    let (rest, _) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (prefix, number) = rest.rsplit_once('-')?;
    number.bytes().all(|b| b.is_ascii_digit()).then_some(prefix)
}

fn sum(directory: &Path, depth: u32, wanted: &dyn Fn(&Path) -> bool) -> u64 {
    let entries = fs::read_dir(directory).into_iter().flatten().flatten();
    entries
        .map(|entry| {
            let path = entry.path();
            match fs::metadata(&path) {
                Ok(data) if data.is_dir() && depth > 0 => sum(&path, depth - 1, wanted),
                Ok(data) if data.is_file() && wanted(&path) => data.len(),
                _ => 0,
            }
        })
        .fold(0, u64::saturating_add)
}

/// The size of the weight files of `model`, a file or a directory: what a
/// server is expected to take until its model tells its need, and for a model
/// that never does. It is only near it: tables that stay in the page cache
/// make it too high, sessions and scratch memory too low.
pub(crate) fn weight_bytes(model: &Path) -> u64 {
    if model.is_dir() {
        return sum(model, DEPTH, &is_weights);
    }
    let name = model.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    match (parts_prefix(name), model.parent()) {
        (Some(prefix), Some(directory)) => sum(directory, 0, &|path| {
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
            parts_prefix(name) == Some(prefix)
        }),
        _ => fs::metadata(model).map_or(0, |data| data.len()),
    }
}
