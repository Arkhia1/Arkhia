use base::rng::Generator;

#[derive(Debug, Clone)]
pub struct Sampler {
    generator: Generator,
}

impl Sampler {
    pub fn from_seed(seed: u64) -> Self {
        Sampler {
            generator: Generator::from_seed(seed),
        }
    }

    pub fn seed(&self) -> u64 {
        self.generator.seed()
    }

    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        let valid_interval = high > low;
        if !valid_interval {
            return low;
        }
        self.generator.float_between(low, high)
    }

    pub fn integer_between(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            return low;
        }
        let span = (high - low + 1) as f64;
        let picked = low + (self.generator.float() * span) as usize;
        picked.min(high)
    }

    pub fn chance(&mut self, probability: f64) -> bool {
        self.generator.float() < probability
    }

    pub fn among<'a, T>(&mut self, choice: &'a [T]) -> &'a T {
        let index = self.integer_between(0, choice.len().saturating_sub(1));
        &choice[index]
    }

    pub fn around(&mut self, value: f64, gap: f64) -> f64 {
        self.between(value - gap, value + gap)
    }

    pub fn around_bounded(&mut self, value: f64, gap: f64, low: f64, high: f64) -> f64 {
        self.around(value, gap).clamp(low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_draw_sequence() {
        let mut one = Sampler::from_seed(2077);
        let mut two = Sampler::from_seed(2077);
        for _ in 0..100 {
            assert_eq!(one.between(0.0, 1.0), two.between(0.0, 1.0));
            assert_eq!(one.integer_between(0, 9), two.integer_between(0, 9));
            assert_eq!(one.chance(0.5), two.chance(0.5));
        }
    }

    #[test]
    fn different_seeds_different_sequences() {
        let mut one = Sampler::from_seed(1);
        let mut two = Sampler::from_seed(2);
        let sequence_one: Vec<f64> = (0..20).map(|_| one.between(0.0, 1.0)).collect();
        let sequence_two: Vec<f64> = (0..20).map(|_| two.between(0.0, 1.0)).collect();
        assert_ne!(sequence_one, sequence_two);
    }

    #[test]
    fn seed_is_kept() {
        assert_eq!(Sampler::from_seed(42).seed(), 42);
    }

    #[test]
    fn float_stays_in_its_interval() {
        let mut sampler = Sampler::from_seed(7);
        for _ in 0..1000 {
            let value = sampler.between(0.06, 0.10);
            assert!((0.06..0.10).contains(&value), "{value}");
        }
    }

    #[test]
    fn reversed_interval_returns_its_low_bound() {
        let mut sampler = Sampler::from_seed(7);
        assert_eq!(sampler.between(0.5, 0.5), 0.5);
        assert_eq!(sampler.between(1.0, 0.0), 1.0);
    }

    #[test]
    fn integer_stays_within_inclusive_bounds() {
        let mut sampler = Sampler::from_seed(11);
        let mut seen_ones = [false; 4];
        for _ in 0..1000 {
            let value = sampler.integer_between(1, 4);
            assert!((1..=4).contains(&value), "{value}");
            seen_ones[value - 1] = true;
        }
        assert!(seen_ones.iter().all(|&v| v));
    }

    #[test]
    fn integer_with_equal_bounds_returns_that_bound() {
        let mut sampler = Sampler::from_seed(11);
        assert_eq!(sampler.integer_between(3, 3), 3);
        assert_eq!(sampler.integer_between(5, 2), 5);
    }

    #[test]
    fn one_in_two_chance_hits_about_half_the_time() {
        let mut sampler = Sampler::from_seed(2077);
        let success = (0..10_000).filter(|_| sampler.chance(0.5)).count();
        assert!(
            (4800..5200).contains(&success),
            "{success} successes out of 10,000"
        );
    }

    #[test]
    fn zero_or_certain_chance_behaves_as_stated() {
        let mut sampler = Sampler::from_seed(3);
        for _ in 0..200 {
            assert!(!sampler.chance(0.0));
            assert!(sampler.chance(1.0));
        }
    }

    #[test]
    fn choice_from_list_covers_whole_list() {
        let mut sampler = Sampler::from_seed(5);
        let materials = ["cast_iron", "pvc", "concrete"];
        let mut seen_ones = std::collections::BTreeSet::new();
        for _ in 0..1000 {
            seen_ones.insert(*sampler.among(&materials));
        }
        assert_eq!(seen_ones.len(), 3);
    }

    #[test]
    fn around_stays_within_requested_spread() {
        let mut sampler = Sampler::from_seed(13);
        for _ in 0..500 {
            let value = sampler.around(0.30, 0.05);
            assert!((0.25..0.35).contains(&value), "{value}");
        }
    }

    #[test]
    fn around_bounded_never_leaves_bounds() {
        let mut sampler = Sampler::from_seed(17);
        for _ in 0..500 {
            let value = sampler.around_bounded(0.95, 0.30, 0.0, 1.0);
            assert!((0.0..=1.0).contains(&value), "{value}");
        }
    }
}
