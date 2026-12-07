//! Repetition, frequency and presence penalties on single logits.

use crate::types::{Error, GufoSamplingConfig, GufoSamplingPenalty, Result};

/// The adjusted logit of a token with sparse penalty state. Every sampling
/// path rounds through this one function.
#[inline]
pub fn penalize(logit: f64, config: &GufoSamplingConfig, penalty: &GufoSamplingPenalty) -> f64 {
    let mut logit = logit;
    if penalty.repeated != 0 && config.repeat_penalty != 1.0 {
        let factor = f64::from(config.repeat_penalty);
        logit = if logit <= 0.0 { logit * factor } else { logit / factor };
    }
    logit -= f64::from(config.frequency_penalty) * f64::from(penalty.generated_count);
    if penalty.generated_count != 0 {
        logit -= f64::from(config.presence_penalty);
    }
    logit
}

/// The penalized logit of `token`, found by binary search.
#[inline]
pub fn adjusted_logit(
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    token: u32,
    logit: f32,
) -> f64 {
    match penalties.binary_search_by_key(&token, |penalty| penalty.token) {
        Ok(found) => penalize(f64::from(logit), config, &penalties[found]),
        Err(_) => f64::from(logit),
    }
}

/// Walks sorted penalties alongside increasing vocabulary indices.
pub struct Cursor<'a> {
    penalties: &'a [GufoSamplingPenalty],
    next: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(penalties: &'a [GufoSamplingPenalty]) -> Self {
        Self { penalties, next: 0 }
    }

    /// Skips penalties below `index`.
    #[inline]
    fn advance(&mut self, index: usize) {
        while self.next < self.penalties.len() && (self.penalties[self.next].token as usize) < index
        {
            self.next += 1;
        }
    }

    /// Whether a penalty falls in `[begin, end)`; later calls start at `begin`.
    #[inline]
    pub fn any_in(&mut self, begin: usize, end: usize) -> bool {
        self.advance(begin);
        self.next < self.penalties.len() && (self.penalties[self.next].token as usize) < end
    }

    /// The penalties in `[begin, end)`, without consuming them; later calls
    /// start at `begin`.
    #[inline]
    pub fn within(&mut self, begin: usize, end: usize) -> &'a [GufoSamplingPenalty] {
        self.advance(begin);
        let rest = &self.penalties[self.next..];
        &rest[..rest.iter().take_while(|penalty| (penalty.token as usize) < end).count()]
    }

    /// The penalty of `index`, if any; indices must not decrease.
    #[inline]
    pub fn at(&mut self, index: usize) -> Option<&'a GufoSamplingPenalty> {
        self.advance(index);
        self.penalties.get(self.next).filter(|penalty| penalty.token as usize == index)
    }

    /// The penalized logit at `index`, which must stay finite.
    #[inline]
    pub fn adjust_finite(
        &mut self,
        config: &GufoSamplingConfig,
        index: usize,
        logit: f32,
    ) -> Result<f64> {
        match self.at(index) {
            None => Ok(f64::from(logit)),
            Some(penalty) => finite(penalize(f64::from(logit), config, penalty)),
        }
    }
}

/// `value`, or `NonFinitePenalty` when it is not finite.
#[inline]
pub fn finite(value: f64) -> Result<f64> {
    if value.is_finite() { Ok(value) } else { Err(Error::NonFinitePenalty) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> GufoSamplingConfig {
        GufoSamplingConfig {
            repeat_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            ..Default::default()
        }
    }

    #[test]
    fn penalize_scales_by_sign_then_subtracts() {
        let penalty = GufoSamplingPenalty { token: 3, generated_count: 2, repeated: 1 };
        assert_eq!(penalize(4.0, &config(), &penalty), 4.0 / 2.0 - 1.0 - 0.25);
        assert_eq!(penalize(-4.0, &config(), &penalty), -8.0 - 1.0 - 0.25);
        let unrepeated = GufoSamplingPenalty { repeated: 0, ..penalty };
        assert_eq!(penalize(4.0, &config(), &unrepeated), 4.0 - 1.0 - 0.25);
    }

    #[test]
    fn cursor_matches_binary_search() {
        let penalties = [
            GufoSamplingPenalty { token: 1, generated_count: 1, repeated: 0 },
            GufoSamplingPenalty { token: 5, generated_count: 0, repeated: 1 },
            GufoSamplingPenalty { token: 64, generated_count: 3, repeated: 1 },
        ];
        let mut cursor = Cursor::new(&penalties);
        assert!(cursor.any_in(0, 2));
        assert!(!cursor.any_in(6, 64));
        assert_eq!(cursor.within(6, 65).len(), 1);
        assert!(cursor.within(6, 64).is_empty());
        let mut cursor = Cursor::new(&penalties);
        for index in 0..70 {
            let logit = index as f32 - 30.0;
            assert_eq!(
                cursor.adjust_finite(&config(), index, logit).unwrap(),
                adjusted_logit(&config(), &penalties, index as u32, logit)
            );
        }
    }
}
