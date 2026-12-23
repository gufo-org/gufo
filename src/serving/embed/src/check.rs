//! Whether a runner's result is usable, before the call is counted as `ok`.

use crate::request::Report;

/// Why `report` does not embed `inputs` inputs, cut to `truncate_to` values
/// (0 keeps them all).
pub(crate) fn embeddings(
    report: &Report<'_>,
    inputs: usize,
    truncate_to: usize,
) -> Result<(), &'static str> {
    if report.vectors.len() != inputs || report.token_counts.len() != inputs {
        return Err("embedding runtime returned an inconsistent batch");
    }
    for values in &report.vectors {
        if values.is_empty() {
            return Err("embedding runtime returned an empty embedding");
        }
        if !all_finite(values) {
            return Err("embedding runtime returned a non-finite value");
        }
        let cut = truncate_to != 0 && truncate_to < values.len();
        if cut && !has_usable_norm(&values[..truncate_to]) {
            return Err("embedding cannot be truncated to the requested size");
        }
    }
    Ok(())
}

/// Why `report` does not score `documents` documents.
pub(crate) fn scores(report: &Report<'_>, documents: usize) -> Result<(), &'static str> {
    let scores = report.vectors.first().copied().unwrap_or_default();
    if scores.len() != documents || report.token_counts.len() != documents {
        return Err("rerank runtime returned an inconsistent result");
    }
    if !all_finite(scores) {
        return Err("rerank runtime returned a non-finite score");
    }
    Ok(())
}

/// Reads every value even after a bad one: without an early exit the loop
/// vectorizes, and a result is almost always good.
fn all_finite(values: &[f32]) -> bool {
    values.iter().fold(true, |finite, value| finite & value.is_finite())
}

/// Whether a cut embedding can be normalized again.
fn has_usable_norm(values: &[f32]) -> bool {
    let sum: f64 = values.iter().map(|&value| f64::from(value) * f64::from(value)).sum();
    sum > 0.0 && sum.is_finite()
}
