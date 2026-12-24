//! The adapters of a request and their scales.

use crate::chat::parse_body;
use crate::error::{Outcome, bad_request};
use gufo_json::Value;

/// Reads a body that is the list itself, of at most `count` adapters.
pub fn decode(body: &[u8], count: usize) -> Outcome<Vec<(u32, f32)>> {
    read(&parse_body(body)?, count)
}

pub fn read(value: &Value, count: usize) -> Outcome<Vec<(u32, f32)>> {
    let items =
        value.as_array().ok_or_else(|| bad_request("invalid_lora", "lora must be an array"))?;
    if items.len() > count {
        return Err(bad_request(
            "invalid_lora",
            format!("lora entry {count}: list exceeds registered adapter count"),
        ));
    }
    let mut entries = Vec::new();
    entries.try_reserve_exact(items.len())?;
    for (index, item) in items.iter().enumerate() {
        let reject = |why| bad_request("invalid_lora", format!("lora entry {index}: {why}"));
        let id = item
            .get("id")
            .and_then(|n| n.as_number()?.token()?.parse::<u32>().ok())
            .ok_or_else(|| reject("id must be a nonnegative integer"))?;
        let number = item
            .get("scale")
            .and_then(|n| n.as_number())
            .and_then(|n| n.token())
            .ok_or_else(|| reject("scale must be numeric"))?;
        let scale = number.parse::<f32>().map_err(|_| reject("invalid scale"))?;
        let significand = number.split(['e', 'E']).next().unwrap_or(number);
        if !scale.is_finite()
            || (scale == 0.0 && significand.bytes().any(|b| matches!(b, b'1'..=b'9')))
        {
            return Err(reject("scale outside float32 range"));
        }
        entries.push((id, scale));
    }
    Ok(entries)
}
