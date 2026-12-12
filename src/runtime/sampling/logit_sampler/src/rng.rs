//! The sampler's xorshift64* generator.

/// Advances `state` and returns the next value. A zero state is reseeded.
#[inline]
pub fn next_random(state: &mut u64) -> u64 {
    let mut value = *state;
    if value == 0 {
        value = 0x9e37_79b9_7f4a_7c15;
    }
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    value.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// A uniform double in [0, 1) from the top 53 bits of the next value.
#[inline]
pub fn uniform(state: &mut u64) -> f64 {
    (next_random(state) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// RNG state that a C caller may leave null when no draw is expected.
pub struct Draws<'a>(pub Option<&'a mut u64>);

impl Draws<'_> {
    /// The next uniform, or `MissingRng` without a state.
    #[inline]
    pub fn uniform(&mut self) -> crate::types::Result<f64> {
        self.0.as_deref_mut().map(uniform).ok_or(crate::types::Error::MissingRng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_state_reseeds_and_sequence_is_fixed() {
        let mut zero = 0;
        let mut seeded = 0x9e37_79b9_7f4a_7c15;
        assert_eq!(next_random(&mut zero), next_random(&mut seeded));
        let mut state = 42;
        let first = next_random(&mut state);
        assert_eq!(state, 0x5400_0020);
        assert_eq!(first, 0x5400_0020u64.wrapping_mul(0x2545_f491_4f6c_dd1d));
        assert_ne!(first, 0);
        let mut state = 7;
        let value = uniform(&mut state);
        assert!((0.0..1.0).contains(&value));
    }
}
