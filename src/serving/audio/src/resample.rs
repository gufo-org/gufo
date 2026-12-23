//! The resampler of transcription audio: a windowed sinc over 48 samples.
//!
//! Its response differs from the one in `src/formats/resample`, and another
//! response would change transcripts.

use std::collections::HashMap;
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
    fn new(fraction: f64, cutoff: f64) -> Self {
        // The last sample is at the window's edge when the output lies on an
        // input sample.
        let weights: Vec<f64> = (FIRST..=RADIUS)
            .map(|tap| fraction - tap as f64)
            .take_while(|distance| distance.abs() < RADIUS as f64)
            .map(|distance| {
                let angle = PI * cutoff * distance;
                let sinc = if angle == 0.0 { 1.0 } else { angle.sin() / angle };
                let window = 0.5 + 0.5 * (PI * (distance.abs() / RADIUS as f64)).cos();
                cutoff * sinc * window
            })
            .collect();
        let normalization = weights.iter().fold(0.0, |sum, weight| sum + weight);
        Self { weights, normalization }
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
pub fn resampled_len(input: usize, from: u32, to: u32) -> usize {
    (input as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize
}

/// One channel at `to` Hz from `from` Hz; neither rate is 0.
pub fn resample(input: Vec<f32>, from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input;
    }
    let mut output = vec![0.0; resampled_len(input.len(), from, to)];
    resample_into(&input, from, to, &mut output);
    output
}

/// Fills `output`, which holds at most `resampled_len` samples.
pub fn resample_into(input: &[f32], from: u32, to: u32, output: &mut [f32]) {
    let scale = f64::from(from) / f64::from(to);
    let cutoff = (f64::from(to) / f64::from(from)).min(1.0);
    let mut phases = HashMap::<u64, Phase, BuildHasherDefault<FractionHasher>>::default();
    for (frame, output) in output.iter_mut().enumerate() {
        let position = frame as f64 * scale;
        let center = position.floor();
        let fraction = position - center;
        let phase =
            phases.entry(fraction.to_bits()).or_insert_with(|| Phase::new(fraction, cutoff));
        *output = phase.apply(input, center as i64);
    }
}
