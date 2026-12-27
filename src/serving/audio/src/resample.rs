//! The resampler of transcription audio: a windowed sinc over 48 samples.
//!
//! Its response differs from the one in `src/formats/resample`, and another
//! response would change transcripts.

use std::alloc::{Layout, handle_alloc_error};
use std::collections::TryReserveError;
use std::collections::hash_map::{Entry, HashMap};
use std::f64::consts::PI;
use std::hash::{BuildHasherDefault, Hasher};

/// Input samples on each side of an output sample.
const RADIUS: i64 = 24;
/// The first input sample of a filter, from the one at or before the output.
const FIRST: i64 = 1 - RADIUS;

/// The filter for output samples that lie equally far past an input sample.
struct Phase {
    /// For consecutive input samples, from `FIRST`.
    weights: Vec<f64>,
    normalization: f64,
}

impl Phase {
    /// For an output `fraction` of a sample past an input sample.
    fn new(fraction: f64, cutoff: f64) -> Result<Self, TryReserveError> {
        // The last sample is at the window's edge when the output lies on an
        // input sample.
        let distances = (FIRST..=RADIUS)
            .map(|tap| fraction - tap as f64)
            .take_while(|distance| distance.abs() < RADIUS as f64);
        let mut weights = Vec::new();
        weights.try_reserve_exact((FIRST..=RADIUS).count())?;
        weights.extend(distances.map(|distance| {
            let angle = PI * cutoff * distance;
            let sinc = if angle == 0.0 { 1.0 } else { angle.sin() / angle };
            let window = 0.5 + 0.5 * (PI * (distance.abs() / RADIUS as f64)).cos();
            cutoff * sinc * window
        }));
        let normalization = weights.iter().fold(0.0, |sum, weight| sum + weight);
        Ok(Self { weights, normalization })
    }

    fn apply(&self, input: &[f32], center: i64) -> f32 {
        let first = center + FIRST;
        let inside = usize::try_from(first)
            .ok()
            .and_then(|start| input.get(start..start + self.weights.len()));
        let weighted = match inside {
            Some(samples) => self.sum(samples.iter().copied()),
            None => self.sum((first..).map(|index| input[reflect(index, input.len())])),
        };
        if self.normalization == 0.0 { 0.0 } else { (weighted / self.normalization) as f32 }
    }

    fn sum(&self, samples: impl Iterator<Item = f32>) -> f64 {
        let products =
            self.weights.iter().zip(samples).map(|(weight, sample)| f64::from(sample) * weight);
        products.fold(0.0, |sum, product| sum + product)
    }
}

/// Spreads the bits of a fraction. The default hash takes as long as a filter.
#[derive(Default)]
struct FractionHasher(u64);

impl Hasher for FractionHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(self.0 ^ u64::from(byte));
        }
    }

    fn write_u64(&mut self, bits: u64) {
        // An odd constant, 2^64 divided by the golden ratio.
        let product = u128::from(bits) * 0x9E37_79B9_7F4A_7C15;
        self.0 = product as u64 ^ (product >> 64) as u64;
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Mirrors an index past either end back into `len` samples.
fn reflect(mut index: i64, len: usize) -> usize {
    let len = len as i64;
    if len <= 1 {
        return 0;
    }
    while index < 0 || index >= len {
        index = if index < 0 { -index } else { 2 * len - index - 2 };
    }
    index as usize
}

/// The length of `input` samples at `from` Hz once they are at `to` Hz.
fn resampled_len(input: usize, from: u32, to: u32) -> usize {
    (input as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize
}

/// One channel at `to` Hz from `from` Hz; neither rate is 0. Aborts without
/// memory, as `Vec` does.
pub fn resample(input: Vec<f32>, from: u32, to: u32) -> Vec<f32> {
    try_resample(input, from, to).unwrap_or_else(|_| handle_alloc_error(Layout::new::<f32>()))
}

/// [`resample`] that reports missing memory.
pub fn try_resample(input: Vec<f32>, from: u32, to: u32) -> Result<Vec<f32>, TryReserveError> {
    if from == to || input.is_empty() {
        return Ok(input);
    }
    let len = resampled_len(input.len(), from, to);
    let mut output = Vec::new();
    output.try_reserve_exact(len)?;
    let scale = f64::from(from) / f64::from(to);
    let cutoff = (f64::from(to) / f64::from(from)).min(1.0);
    // Rounding can give every output sample a phase of its own.
    let mut phases = HashMap::<u64, Phase, BuildHasherDefault<FractionHasher>>::default();
    for frame in 0..len {
        let position = frame as f64 * scale;
        let center = position.floor();
        let fraction = position - center;
        phases.try_reserve(1)?;
        let phase = match phases.entry(fraction.to_bits()) {
            Entry::Occupied(phase) => phase.into_mut(),
            Entry::Vacant(entry) => entry.insert(Phase::new(fraction, cutoff)?),
        };
        output.push(phase.apply(&input, center as i64));
    }
    Ok(output)
}
