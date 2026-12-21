use serde::{Deserialize, Serialize};

const DIVISOR_53_BITS: f64 = 1.0 / 9_007_199_254_740_992.0;

pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Generator {
    state: [u64; 4],
    seed: u64,
}

impl Generator {
    pub fn from_seed(seed: u64) -> Self {
        let mut start_state = seed;
        let mut state = [0u64; 4];
        for cell in state.iter_mut() {
            *cell = splitmix64(&mut start_state);
        }
        Generator { state, seed }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn integer(&mut self) -> u64 {
        let outcome = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        outcome
    }

    pub fn float(&mut self) -> f64 {
        ((self.integer() >> 11) as f64) * DIVISOR_53_BITS
    }

    pub fn float_between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.float()
    }

    pub fn integers(&mut self, how_many: usize) -> Vec<u64> {
        (0..how_many).map(|_| self.integer()).collect()
    }

    pub fn floats(&mut self, how_many: usize) -> Vec<f64> {
        (0..how_many).map(|_| self.float()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_sequence() {
        let a = Generator::from_seed(2077).integers(20);
        let b = Generator::from_seed(2077).integers(20);
        assert_eq!(a, b);
    }

    #[test]
    fn different_seeds_different_sequences() {
        let a = Generator::from_seed(1).integers(20);
        let b = Generator::from_seed(2).integers(20);
        assert_ne!(a, b);
    }

    #[test]
    fn seed_is_kept_for_traceability() {
        let generator = Generator::from_seed(2077);
        assert_eq!(generator.seed(), 2077);
    }

    #[test]
    fn zero_seed_gives_nonzero_state() {
        let generator = Generator::from_seed(0);
        assert!(generator.state.iter().any(|&x| x != 0));
        let mut generator = generator;
        assert_ne!(generator.integer(), 0);
    }

    #[test]
    fn floats_stay_in_zero_one() {
        let mut generator = Generator::from_seed(7);
        for _ in 0..1000 {
            let value = generator.float();
            assert!((0.0..1.0).contains(&value), "{value}");
        }
    }

    #[test]
    fn mean_of_twenty_thousand_draws_is_close_to_one_half() {
        let mut generator = Generator::from_seed(2077);
        let values = generator.floats(20_000);
        let average: f64 = values.iter().sum::<f64>() / values.len() as f64;
        assert!((average - 0.5).abs() < 0.01, "{average}");
    }

    #[test]
    fn draw_in_interval_stays_in_interval() {
        let mut generator = Generator::from_seed(11);
        for _ in 0..1000 {
            let value = generator.float_between(0.8, 2.2);
            assert!((0.8..2.2).contains(&value), "{value}");
        }
    }

    #[test]
    fn splitmix64_is_deterministic_and_advances() {
        let mut state_a = 0u64;
        let mut state_b = 0u64;
        assert_eq!(splitmix64(&mut state_a), splitmix64(&mut state_b));
        assert_eq!(state_a, state_b);
        assert_ne!(state_a, 0);
    }

    #[test]
    fn sequence_does_not_repeat_immediately() {
        let mut generator = Generator::from_seed(3);
        let values = generator.integers(1000);
        let mut sorted = values.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), values.len(), "values repeat");
    }

    #[test]
    fn generator_serializes_for_replay() {
        let mut generator = Generator::from_seed(99);
        let _ = generator.integers(5);
        let text = serde_json::to_string(&generator).unwrap();
        let mut reread: Generator = serde_json::from_str(&text).unwrap();
        assert_eq!(generator.integers(10), reread.integers(10));
    }
}
