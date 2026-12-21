use crate::sampler::Sampler;

pub fn normal_law(sampler: &mut Sampler) -> f64 {
    let first_item = sampler.between(f64::MIN_POSITIVE, 1.0);
    let second = sampler.between(0.0, std::f64::consts::TAU);
    (-2.0 * first_item.ln()).sqrt() * second.cos()
}

pub fn normal_law_of(sampler: &mut Sampler, expectation: f64, std_dev: f64) -> f64 {
    expectation + std_dev * normal_law(sampler)
}

pub fn poisson_law(sampler: &mut Sampler, lambda: f64) -> f64 {
    let valid_expectation = lambda.is_finite() && lambda > 0.0;
    if !valid_expectation {
        return 0.0;
    }
    if lambda < 30.0 {
        let threshold = (-lambda).exp();
        let mut product = 1.0;
        let mut counted = 0.0;
        while counted < 1000.0 {
            product *= sampler.between(f64::MIN_POSITIVE, 1.0);
            if product <= threshold {
                return counted;
            }
            counted += 1.0;
        }
        counted
    } else {
        normal_law_of(sampler, lambda, lambda.sqrt())
            .round()
            .max(0.0)
    }
}

pub fn peak_noise(
    sampler: &mut Sampler,
    value: f64,
    std_dev: f64,
    outlier_probability: f64,
) -> f64 {
    if sampler.chance(outlier_probability) {
        let amplitude = sampler.between(10.0, 30.0);
        let sign = if sampler.chance(0.5) { 1.0 } else { -1.0 };
        value + sign * amplitude * std_dev
    } else {
        normal_law_of(sampler, value, std_dev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_and_std_dev(values: &[f64]) -> (f64, f64) {
        let average = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|value| (value - average) * (value - average))
            .sum::<f64>()
            / values.len() as f64;
        (average, variance.sqrt())
    }

    #[test]
    fn normal_law_is_standardized() {
        let mut sampler = Sampler::from_seed(2077);
        let values: Vec<f64> = (0..20_000).map(|_| normal_law(&mut sampler)).collect();
        let (average, gap) = mean_and_std_dev(&values);
        assert!(average.abs() < 0.03, "mean {average}");
        assert!((gap - 1.0).abs() < 0.03, "standard deviation {gap}");
    }

    #[test]
    fn normal_law_respects_its_mean_and_std_dev() {
        let mut sampler = Sampler::from_seed(7);
        let values: Vec<f64> = (0..20_000)
            .map(|_| normal_law_of(&mut sampler, 30e-9, 0.2e-9))
            .collect();
        let (average, gap) = mean_and_std_dev(&values);
        assert!((average - 30e-9).abs() < 0.01e-9, "mean {average}");
        assert!((gap - 0.2e-9).abs() < 0.01e-9, "standard deviation {gap}");
    }

    #[test]
    fn normal_law_is_reproducible() {
        let mut one = Sampler::from_seed(5);
        let mut two = Sampler::from_seed(5);
        for _ in 0..100 {
            assert_eq!(normal_law(&mut one), normal_law(&mut two));
        }
    }

    #[test]
    fn poisson_has_its_mean_and_variance_for_small_counts() {
        let mut sampler = Sampler::from_seed(11);
        let values: Vec<f64> = (0..40_000)
            .map(|_| poisson_law(&mut sampler, 2.14))
            .collect();
        let (average, gap) = mean_and_std_dev(&values);
        assert!((average - 2.14).abs() < 0.05, "mean {average}");
        assert!(
            (gap - 2.14_f64.sqrt()).abs() < 0.05,
            "standard deviation {gap}"
        );
    }

    #[test]
    fn poisson_has_its_mean_and_variance_for_large_counts() {
        let mut sampler = Sampler::from_seed(13);
        let values: Vec<f64> = (0..20_000)
            .map(|_| poisson_law(&mut sampler, 1060.0))
            .collect();
        let (average, gap) = mean_and_std_dev(&values);
        assert!((average - 1060.0).abs() / 1060.0 < 0.01, "mean {average}");
        assert!(
            (gap - 1060.0_f64.sqrt()).abs() / 1060.0_f64.sqrt() < 0.05,
            "standard deviation {gap}"
        );
    }

    #[test]
    fn poisson_never_returns_negative_count() {
        let mut sampler = Sampler::from_seed(17);
        for lambda in [0.001, 0.5, 2.0, 30.0, 100.0, 1e5] {
            for _ in 0..200 {
                assert!(poisson_law(&mut sampler, lambda) >= 0.0);
            }
        }
    }

    #[test]
    fn poisson_with_zero_or_absurd_mean_returns_zero() {
        let mut sampler = Sampler::from_seed(19);
        assert_eq!(poisson_law(&mut sampler, 0.0), 0.0);
        assert_eq!(poisson_law(&mut sampler, -1.0), 0.0);
        assert_eq!(poisson_law(&mut sampler, f64::NAN), 0.0);
    }

    #[test]
    fn poisson_returns_integers() {
        let mut sampler = Sampler::from_seed(23);
        for _ in 0..500 {
            let value = poisson_law(&mut sampler, 5.0);
            assert_eq!(value, value.round());
        }
    }

    #[test]
    fn spike_noise_stays_ordinary_most_of_the_time() {
        let mut sampler = Sampler::from_seed(29);
        let values: Vec<f64> = (0..20_000)
            .map(|_| peak_noise(&mut sampler, 30e-9, 0.2e-9, 0.0))
            .collect();
        let (average, gap) = mean_and_std_dev(&values);
        assert!((average - 30e-9).abs() < 0.01e-9);
        assert!((gap - 0.2e-9).abs() < 0.01e-9);
    }

    #[test]
    fn spike_noise_produces_rare_outliers() {
        let mut sampler = Sampler::from_seed(31);
        let std_dev = 0.2e-9;
        let values: Vec<f64> = (0..10_000)
            .map(|_| peak_noise(&mut sampler, 30e-9, std_dev, 0.02))
            .collect();
        let outliers = values
            .iter()
            .filter(|value| (**value - 30e-9).abs() > 5.0 * std_dev)
            .count();
        assert!(
            (120..320).contains(&outliers),
            "{outliers} outliers out of 10,000"
        );
    }

    #[test]
    fn spike_noise_is_reproducible() {
        let mut one = Sampler::from_seed(37);
        let mut two = Sampler::from_seed(37);
        for _ in 0..200 {
            assert_eq!(
                peak_noise(&mut one, 1.0, 0.1, 0.05),
                peak_noise(&mut two, 1.0, 0.1, 0.05)
            );
        }
    }
}
