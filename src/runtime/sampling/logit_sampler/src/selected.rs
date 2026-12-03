//! Distributions over a selected candidate list: top-k/top-p selection from a
//! full row or from compact candidates, then the top-p and min-p filters and
//! normalization.

use crate::penalty::{adjusted_logit, finite};
use crate::row::LogitRow;
use crate::top_p::{self, select_top_p};
use crate::types::{
    Error, GufoSamplingCandidate, GufoSamplingConfig, GufoSamplingPenalty, GufoSamplingProbability,
    Result, partial_sort_truncate, std_min, with_capacity,
};

/// Whether a token may be sampled: a byte mask, or a per-token query for
/// grammars whose mask is not built.
pub trait Allowed {
    fn allows(&mut self, token: u32) -> bool;
}

/// The candidates of a full row after top-k or top-p selection, best first,
/// in a reused buffer; give it back with `scratch::give_candidates`.
pub fn select_row(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
) -> Result<Vec<GufoSamplingProbability>> {
    let row = LogitRow::new(logits, config, penalties)?;
    let minimum_keep = config.min_keep.max(1);
    let mut candidates = crate::scratch::take_candidates();
    let mut top_p_keep = None;
    if config.top_k > 0 {
        let limit = logits.len().min((config.top_k as usize).max(minimum_keep));
        row.collect(limit, &mut candidates, true)?;
    } else if config.top_p < 1.0 && logits.len() > 1024 {
        top_p_keep = Some(select_top_p(&row, config, &mut candidates)?);
    } else {
        row.collect(logits.len(), &mut candidates, true)?;
    }
    filter(&mut candidates, config, top_p_keep);
    Ok(candidates)
}

/// The top-p and min-p filters over candidates sorted best first.
pub fn filter(
    candidates: &mut Vec<GufoSamplingProbability>,
    config: &GufoSamplingConfig,
    top_p_keep: Option<usize>,
) {
    let mut keep = candidates.len();
    let minimum = config.minimum_kept(candidates.len());
    let temperature = f64::from(config.temperature);
    if config.top_p < 1.0 && keep > 1 {
        keep = top_p_keep.unwrap_or_else(|| {
            let maximum = candidates[0].value;
            let mut sum = 0.0;
            for candidate in candidates.iter() {
                sum += ((candidate.value - maximum) / temperature).exp();
            }
            top_p::top_p_keep(candidates, temperature, minimum, f64::from(config.top_p) * sum)
        });
    }
    if config.min_p > 0.0 && keep > 1 {
        let threshold = candidates[0].value + temperature * f64::from(config.min_p).ln();
        let min_p_keep =
            candidates[..keep].iter().take_while(|candidate| candidate.value >= threshold).count();
        keep = keep.min(min_p_keep.max(minimum));
    }
    candidates.truncate(keep);
}

/// Replaces logits with their softmax probabilities, dropping zeros.
pub fn normalize_selected(
    candidates: &mut Vec<GufoSamplingProbability>,
    config: &GufoSamplingConfig,
) -> Result<()> {
    let temperature = f64::from(config.temperature);
    let maximum = candidates.first().ok_or(Error::EmptyDistribution)?.value;
    let mut total = 0.0;
    for candidate in candidates.iter_mut() {
        candidate.value = ((candidate.value - maximum) / temperature).exp();
        total += candidate.value;
    }
    let kept = crate::draw::normalize_total(candidates, total)?;
    candidates.truncate(kept);
    Ok(())
}

/// Exact top-k from a complete candidate union (`DistributionFromCandidates`).
pub fn from_candidates(
    logits: &[GufoSamplingCandidate],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
) -> Result<Vec<GufoSamplingProbability>> {
    if config.top_k <= 0 {
        return Err(Error::Internal);
    }
    let mut candidates = with_capacity(logits.len())?;
    for candidate in logits {
        if !candidate.value.is_finite() {
            continue;
        }
        let adjusted = finite(adjusted_logit(config, penalties, candidate.token, candidate.value))?;
        candidates.push(GufoSamplingProbability { token: candidate.token, value: adjusted });
    }
    if candidates.is_empty() {
        return Err(Error::NoFiniteLogits);
    }
    let keep = candidates.len().min((config.top_k as usize).max(config.min_keep.max(1)));
    partial_sort_truncate(&mut candidates, keep)?;
    filter(&mut candidates, config, None);
    normalize_selected(&mut candidates, config)?;
    Ok(candidates)
}

/// `TryDistributionFromCandidates` under a grammar: the first
/// `unpenalized_count` candidates are the largest raw logits (an invalid ID
/// or a non-finite value marks fewer); every penalized token follows. None
/// when they cannot prove the full-row top-k.
pub fn from_constrained_candidates(
    logits: &[GufoSamplingCandidate],
    unpenalized_count: usize,
    vocabulary: usize,
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    allowed: &mut impl Allowed,
) -> Result<Option<Vec<GufoSamplingProbability>>> {
    if config.top_k <= 0 {
        return Err(Error::Internal);
    }
    let keep = (config.top_k as usize).max(config.min_keep.max(1));
    let empty = |candidate: &GufoSamplingCandidate| {
        candidate.token == u32::MAX || !candidate.value.is_finite()
    };
    let saw_empty = logits[..unpenalized_count].iter().any(empty);
    let floor_logit = if saw_empty {
        f64::NEG_INFINITY
    } else {
        logits[..unpenalized_count]
            .iter()
            .fold(f64::INFINITY, |floor, candidate| std_min(floor, f64::from(candidate.value)))
    };
    let mut candidates = with_capacity(logits.len())?;
    for candidate in logits {
        if empty(candidate) {
            continue;
        }
        if candidate.token as usize >= vocabulary {
            return Err(Error::CompactToken);
        }
        let adjusted = if penalties.is_empty() {
            f64::from(candidate.value)
        } else {
            adjusted_logit(config, penalties, candidate.token, candidate.value)
        };
        if !saw_empty && adjusted.is_finite() && adjusted <= floor_logit {
            continue;
        }
        if !allowed.allows(candidate.token) {
            continue;
        }
        candidates
            .push(GufoSamplingProbability { token: candidate.token, value: finite(adjusted)? });
    }
    if candidates.is_empty() || (!saw_empty && candidates.len() < keep) {
        return Ok(None);
    }
    let final_keep = candidates.len().min(keep);
    partial_sort_truncate(&mut candidates, final_keep)?;
    filter(&mut candidates, config, None);
    normalize_selected(&mut candidates, config)?;
    Ok(Some(candidates))
}
