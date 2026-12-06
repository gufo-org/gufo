//! Per-block maxima, which let full-row scans skip blocks that cannot matter.

/// Logits per block of a full-vocabulary scan.
pub const SKIP_BLOCK: usize = 64;

/// The block-maximum code for this CPU, chosen once per scan.
#[derive(Clone, Copy)]
pub struct BlockMax {
    /// True only when the CPU has AVX: `detect` is the only constructor.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    avx: bool,
}

impl BlockMax {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        Self { avx }
    }

    /// Largest value in a block, ignoring NaN; +inf is returned as is. The
    /// sign of a zero maximum depends on the lane order; every caller only
    /// compares it, and -0 equals +0.
    #[inline]
    #[allow(unsafe_code)]
    pub fn of(self, block: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.avx {
            // SAFETY: `avx` is set only by `detect`, after AVX was detected.
            return unsafe { avx::block_maximum(block) };
        }
        portable_block_maximum(block)
    }
}

#[cfg(test)]
fn block_maximum(block: &[f32]) -> f32 {
    BlockMax::detect().of(block)
}

/// The scalar form: `value > maximum ? value : maximum` drops NaN values.
#[inline]
fn portable_block_maximum(block: &[f32]) -> f32 {
    if let Ok(block) = <&[f32; SKIP_BLOCK]>::try_from(block) {
        // A fixed trip count with independent lanes lets the compiler vectorize.
        let mut lanes = [f32::NEG_INFINITY; 8];
        for chunk in block.chunks_exact(lanes.len()) {
            for (lane, &value) in lanes.iter_mut().zip(chunk) {
                *lane = if value > *lane { value } else { *lane };
            }
        }
        return lanes
            .iter()
            .fold(lanes[0], |maximum, &lane| if lane > maximum { lane } else { maximum });
    }
    scalar_maximum(f32::NEG_INFINITY, block)
}

#[inline]
fn scalar_maximum(start: f32, values: &[f32]) -> f32 {
    values.iter().fold(start, |maximum, &value| if value > maximum { value } else { maximum })
}

/// The AVX form: four 8-lane accumulators (AVX-512 intrinsics need Rust
/// 1.89). `_mm256_max_ps(value, accumulator)` returns the accumulator when
/// the value is NaN, and accumulators never hold NaN.
#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::{
        __m256, _mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    /// The block maximum.
    ///
    /// # Safety
    /// The CPU supports AVX.
    #[target_feature(enable = "avx")]
    #[allow(unsafe_code)]
    pub unsafe fn block_maximum(block: &[f32]) -> f32 {
        let n = block.len();
        let p = block.as_ptr();
        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let (mut a0, mut a1, mut a2, mut a3) = (neg_inf, neg_inf, neg_inf, neg_inf);
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`, so the 32 floats lie in `block`; the
            // loads are unaligned.
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_ps(p.add(i)),
                    _mm256_loadu_ps(p.add(i + 8)),
                    _mm256_loadu_ps(p.add(i + 16)),
                    _mm256_loadu_ps(p.add(i + 24)),
                )
            };
            a0 = _mm256_max_ps(v0, a0);
            a1 = _mm256_max_ps(v1, a1);
            a2 = _mm256_max_ps(v2, a2);
            a3 = _mm256_max_ps(v3, a3);
            i += 32;
        }
        a0 = _mm256_max_ps(a1, a0);
        a0 = _mm256_max_ps(a2, a0);
        a0 = _mm256_max_ps(a3, a0);
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, so the eight floats lie in `block`.
            let value: __m256 = unsafe { _mm256_loadu_ps(p.add(i)) };
            a0 = _mm256_max_ps(value, a0);
            i += 8;
        }
        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` holds eight writable floats.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), a0) };
        let maximum = super::scalar_maximum(f32::NEG_INFINITY, &lanes);
        super::scalar_maximum(maximum, &block[i..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_nan_and_handles_every_tail() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for n in 0..=129usize {
            let mut values = vec![nan; n + 1];
            let block = &mut values[1..];
            for kind in 0..4 {
                for (i, value) in block.iter_mut().enumerate() {
                    *value = match kind {
                        0 => nan,
                        1 => -inf,
                        _ if i % 7 == 0 => nan,
                        _ => -((i + 1) as f32),
                    };
                }
                if kind == 3 && n != 0 {
                    block[n - 1] = inf;
                }
                let expected = scalar_maximum(f32::NEG_INFINITY, block);
                assert_eq!(block_maximum(block), expected, "n={n} kind={kind}");
                assert_eq!(portable_block_maximum(block), expected, "n={n} kind={kind}");
            }
            for winner in 0..n {
                block.fill(-inf);
                block[winner] = if winner % 2 == 0 { 0.0 } else { -0.0 };
                assert_eq!(block_maximum(block), 0.0);
                assert_eq!(portable_block_maximum(block), 0.0);
            }
        }
    }
}
