//! Steps over a compiled pattern and answers which lengths can still match.

use crate::error::Result;
use crate::regex::{self, DEAD, Dfa, Id, UnicodeSets};

#[derive(Debug)]
pub struct Pattern {
    dfa: Dfa,
    classes: usize,
    /// Every accepting walk has the length `distance[start]` plus the sum of
    /// its edges' slacks, `1 + distance[next] - distance[current]`. This is
    /// the greatest common divisor of the slacks of all live edges.
    period: Id,
    /// The largest of the cheapest slacks that keep a path going at each
    /// state it can go on from; `DEAD` when one of them can only step into
    /// states that end.
    max_continuation_slack: Id,
}

const fn gcd(mut a: Id, mut b: Id) -> Id {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Pattern {
    /// Compiles the intersection of `patterns` for values of at most
    /// `maximum` codepoints, taking what it costs from `work`.
    pub fn compile(
        patterns: &[&[u8]],
        maximum: Id,
        sets: &dyn UnicodeSets,
        work: &mut u64,
    ) -> Result<Self> {
        let dfa = regex::compile(patterns, maximum, sets, work)?;
        let mut pattern =
            Self { classes: dfa.alphabet.len(), dfa, period: 0, max_continuation_slack: 0 };
        pattern.summarize_lengths();
        Ok(pattern)
    }

    pub const START: Id = 0;

    fn distance(&self, state: Id) -> Id {
        self.dfa.distance[state as usize]
    }

    fn successors(&self, state: Id) -> &[Id] {
        let offsets = &self.dfa.successor_offsets[state as usize..state as usize + 2];
        &self.dfa.successors[offsets[0] as usize..offsets[1] as usize]
    }

    fn has_accepting_successor_within(&self, state: Id, remaining: Id) -> bool {
        self.successors(state).iter().any(|&next| self.distance(next) <= remaining)
    }

    fn summarize_lengths(&mut self) {
        if self.dfa.successors.is_empty() {
            return;
        }
        let states = 0..self.dfa.states() as Id;
        let continues: Vec<bool> = states
            .clone()
            .map(|state| match self.distance(state) {
                0 => self.has_accepting_successor_within(state, DEAD - 1),
                distance => distance != DEAD,
            })
            .collect();
        let (mut period, mut continuation) = (0, 0);
        for state in states.filter(|&state| continues[state as usize]) {
            let mut least_slack = DEAD;
            for &next in self.successors(state) {
                if self.distance(next) == DEAD {
                    continue;
                }
                let slack = 1 + self.distance(next) - self.distance(state);
                if slack != 0 && period != 1 {
                    period = gcd(period, slack);
                }
                if continues[next as usize] {
                    least_slack = least_slack.min(slack);
                }
            }
            continuation = least_slack.max(continuation);
        }
        self.period = period;
        self.max_continuation_slack = continuation;
    }

    pub fn maximum_suffix(&self) -> Id {
        self.dfa.maximum_suffix
    }

    pub fn accepting(&self, state: Id) -> bool {
        state != DEAD && self.dfa.accepting[state as usize] != 0
    }

    pub fn advance(&self, state: Id, cp: u32) -> Id {
        if state == DEAD || cp > 0x10ffff {
            return DEAD;
        }
        let index = self.dfa.lookup_starts.partition_point(|&start| start <= cp) - 1;
        match self.dfa.lookup_classes[index] {
            DEAD => DEAD,
            class => self.dfa.next[state as usize * self.classes + class as usize],
        }
    }

    /// Whether some continuation of `minimum` to `maximum` codepoints is
    /// accepted.
    pub fn can_finish(&self, state: Id, minimum: Id, maximum: Id) -> bool {
        if state == DEAD || minimum > maximum {
            return false;
        }
        let distance = self.distance(state);
        if distance == DEAD || distance > maximum {
            return false;
        }
        distance >= minimum || self.can_finish_beyond_shortest(state, distance, minimum, maximum)
    }

    fn can_finish_beyond_shortest(
        &self,
        state: Id,
        distance: Id,
        minimum: Id,
        maximum: Id,
    ) -> bool {
        if minimum == 1 {
            return self.has_accepting_successor_within(state, maximum - 1);
        }
        let stride = self.period;
        if stride == 0 || (distance == 0 && !self.has_accepting_successor_within(state, DEAD - 1)) {
            return false;
        }
        let window = maximum - minimum;
        if self.max_continuation_slack != DEAD && window >= self.dfa.maximum_suffix {
            return true; // Follow any continuing path for `minimum` steps, then finish.
        }
        // Align the interval to the only possible residue without rounding
        // past `Id::MAX`. A shortest walk witnesses the first length in the
        // progression.
        if stride > 1 && window < stride - 1 {
            let remainder = (minimum - distance) % stride;
            if remainder != 0 && stride - remainder > window {
                return false;
            }
        }
        // When each state that goes on has an edge of slack 0 or one period to
        // do so, every later length in its progression is attainable: take
        // that edge and apply the same argument to the shorter remainder.
        if self.max_continuation_slack <= stride {
            return true;
        }
        // The caller already ruled out the shortest suffix.
        self.dfa.longer[state as usize] != 0 && self.walks_to_finish(state, minimum, window)
    }

    /// Whether a walk of `minimum` steps reaches a state that can finish
    /// within `window` more.
    fn walks_to_finish(&self, state: Id, minimum: Id, window: Id) -> bool {
        let mut active = vec![state];
        let mut anchor = active.clone();
        let mut reachable = vec![0u64; self.dfa.states().div_ceil(64)];
        let (mut steps, mut block, mut cycle_length) = (0, 1u64, 0u64);
        let mut cycle = false;
        while steps < minimum {
            for &current in &active {
                for &next in self.successors(current) {
                    if self.distance(next) != DEAD {
                        reachable[next as usize / 64] |= 1 << (next % 64);
                    }
                }
            }
            active.clear();
            for (word, bits) in reachable.iter_mut().enumerate() {
                let mut left = std::mem::take(bits);
                while left != 0 {
                    active.push((word * 64) as Id + left.trailing_zeros());
                    left &= left - 1;
                }
            }
            if active.is_empty() {
                return false;
            }
            steps += 1;
            if !cycle {
                cycle_length += 1;
                if active == anchor {
                    // Brent cycle detection bounds scratch memory even for a
                    // very large minimum. Whole periods preserve the set of
                    // possible states.
                    let left = u64::from(minimum - steps);
                    steps += (left / cycle_length * cycle_length) as Id;
                    cycle = true;
                } else if cycle_length == block {
                    anchor.clone_from(&active);
                    block *= 2;
                    cycle_length = 0;
                }
            }
        }
        active.iter().any(|&current| self.distance(current) <= window)
    }

    /// Whether a codepoint in `first..=last` leads to a state that can finish
    /// within the bounds.
    pub fn can_advance(&self, state: Id, first: u32, last: u32, minimum: Id, maximum: Id) -> bool {
        if state == DEAD || first > last {
            return false;
        }
        let row = state as usize * self.classes;
        let next = &self.dfa.next[row..row + self.classes];
        next.iter().zip(&self.dfa.alphabet).any(|(&next, class)| {
            next != DEAD
                && class.intersects(first, last)
                // Without a minimum, the shortest suffix decides exactly.
                && if minimum == 0 {
                    self.distance(next) <= maximum
                } else {
                    self.can_finish(next, minimum, maximum)
                }
        })
    }
}
