use base::error::GprError;
use base::measurement::Measurement;
use scenes::noise::normal_law;
use scenes::sampler::Sampler;

use crate::direct::FastModel;
use crate::fusion::log_posterior;
use crate::parameters::{Bounds, Parameters, HOW_MANY};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McmcSettings {
    pub iterations: usize,
    pub burn_in: usize,
    pub step: [f64; HOW_MANY],
    pub seed: u64,
    pub steps: usize,
    pub max_temperature: f64,
    pub dispersed_start: bool,
}

impl McmcSettings {
    pub fn de_reference(seed: u64) -> Self {
        McmcSettings {
            iterations: 4000,
            burn_in: 1000,
            step: [0.8, 0.10, 0.02, 0.01, 0.05, 0.05, 0.03],
            seed,
            steps: 1,
            max_temperature: 1.0,
            dispersed_start: false,
        }
    }

    pub fn fast_ones(seed: u64) -> Self {
        McmcSettings {
            iterations: 300,
            burn_in: 100,
            ..McmcSettings::de_reference(seed)
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.burn_in >= self.iterations {
            return Err(GprError::MalformedFile(
                "burn-in cannot consume all iterations".to_string(),
            ));
        }
        for (rank, step) in self.step.iter().enumerate() {
            base::error::check_strictly_positive(Parameters::component_name(rank), *step)?;
        }
        if self.steps == 0 || !self.max_temperature.is_finite() || self.max_temperature < 1.0 {
            return Err(GprError::MalformedFile(
                "tempering requires at least one rung and a finite maximum temperature of at least 1"
                    .to_string(),
            ));
        }
        Ok(())
    }

    pub fn beta(&self, rank: usize) -> f64 {
        if self.steps < 2 {
            return 1.0;
        }
        self.max_temperature
            .powf(-(rank as f64) / (self.steps - 1) as f64)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chain {
    pub samples: Vec<Parameters>,
    pub acceptances: usize,
    pub proposals: usize,
    pub best: Parameters,
    pub best_log_density: f64,
}

impl Chain {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposals == 0 {
            return 0.0;
        }
        self.acceptances as f64 / self.proposals as f64
    }

    pub fn sorted(&self, component: usize) -> Vec<f64> {
        let mut values: Vec<f64> = self
            .samples
            .iter()
            .map(|point| point.components()[component])
            .collect();
        values.sort_by(|one, two| one.partial_cmp(two).unwrap_or(std::cmp::Ordering::Equal));
        values
    }

    pub fn quantile(&self, component: usize, fraction: f64) -> f64 {
        let values = self.sorted(component);
        if values.is_empty() {
            return f64::NAN;
        }
        let rank = fraction.clamp(0.0, 1.0) * (values.len() - 1) as f64;
        let low = rank.floor() as usize;
        let high = rank.ceil() as usize;
        let share = rank - low as f64;
        values[low] * (1.0 - share) + values[high] * share
    }

    pub fn median(&self) -> Parameters {
        let mut medians = [0.0; HOW_MANY];
        for (rank, median) in medians.iter_mut().enumerate() {
            *median = self.quantile(rank, 0.5);
        }
        Parameters::from_components(medians)
    }

    pub fn interval(&self, component: usize, level: f64) -> (f64, f64) {
        let remainder = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
        (
            self.quantile(component, remainder),
            self.quantile(component, 1.0 - remainder),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    pub acceptances: usize,
    pub proposals: usize,
    pub best: Parameters,
    pub best_log_density: f64,
    pub accepted_swaps: usize,
    pub proposed_swaps: usize,
}

pub fn explore(
    model: &FastModel,
    bounds: &Bounds,
    measurements: &[&Measurement],
    settings: &McmcSettings,
) -> Result<Chain, GprError> {
    let mut samples = Vec::with_capacity(settings.iterations.saturating_sub(settings.burn_in));
    let range = explore_in_flux(model, bounds, measurements, settings, |point| {
        samples.push(*point);
    })?;
    Ok(Chain {
        samples,
        acceptances: range.acceptances,
        proposals: range.proposals,
        best: range.best,
        best_log_density: range.best_log_density,
    })
}

pub fn explore_in_flux(
    model: &FastModel,
    bounds: &Bounds,
    measurements: &[&Measurement],
    settings: &McmcSettings,
    observe: impl FnMut(&Parameters),
) -> Result<Range, GprError> {
    settings.check()?;
    bounds.check()?;
    let b = model.budget().prior_common_share;
    if !(b.is_finite() && b >= 1.0) {
        return Err(GprError::out_of_domain(
            "Beta(1, b) prior of the common shares",
            b,
            "b finite and at least 1",
        ));
    }
    let mut sampler = Sampler::from_seed(settings.seed);
    let (departure, log_start) = starting_point(
        model,
        bounds,
        measurements,
        settings.dispersed_start,
        &mut sampler,
    )?;
    Ok(traverse(
        |point| log_posterior(model, bounds, point, measurements),
        (departure, log_start),
        bounds,
        settings,
        &mut sampler,
        observe,
    ))
}

fn traverse(
    density: impl Fn(&Parameters) -> f64,
    (departure, log_start): (Parameters, f64),
    bounds: &Bounds,
    settings: &McmcSettings,
    sampler: &mut Sampler,
    mut observe: impl FnMut(&Parameters),
) -> Range {
    let span = bounds.span();
    let setup = Setup {
        settings,
        free: (0..HOW_MANY).filter(|rank| span[*rank] > 0.0).collect(),
        span,
    };
    let mut walkers: Vec<Walker> = (0..settings.steps)
        .map(|rank| Walker::new(settings.beta(rank), departure, log_start))
        .collect();
    let mut best = departure;
    let mut log_of_best = log_start;
    let (mut acceptances, mut accepted_swaps, mut proposed_swaps) = (0, 0, 0);
    for iteration in 0..settings.iterations {
        for (rank, walker) in walkers.iter_mut().enumerate() {
            let accepted = walker.step_forward(iteration, &setup, sampler, &density);
            if accepted && rank == 0 && iteration >= settings.burn_in {
                acceptances += 1;
            }
            if walker.log_current > log_of_best {
                best = walker.current;
                log_of_best = walker.log_current;
            }
        }
        for cold in (iteration % 2..walkers.len().saturating_sub(1)).step_by(2) {
            let warm = cold + 1;
            let log_ratio = (walkers[cold].beta - walkers[warm].beta)
                * (walkers[warm].log_current - walkers[cold].log_current);
            let accepted = log_ratio >= 0.0 || sampler.between(0.0, 1.0).ln() < log_ratio;
            if iteration >= settings.burn_in {
                proposed_swaps += 1;
                accepted_swaps += usize::from(accepted);
            }
            if accepted {
                let (low, high) = walkers.split_at_mut(warm);
                std::mem::swap(&mut low[cold].current, &mut high[0].current);
                std::mem::swap(&mut low[cold].log_current, &mut high[0].log_current);
            }
        }
        if iteration >= settings.burn_in {
            observe(&walkers[0].current);
        }
    }

    Range {
        acceptances,
        proposals: settings.iterations - settings.burn_in,
        best,
        best_log_density: log_of_best,
        accepted_swaps,
        proposed_swaps,
    }
}

struct Setup<'a> {
    settings: &'a McmcSettings,
    free: Vec<usize>,
    span: [f64; HOW_MANY],
}

struct Walker {
    beta: f64,
    current: Parameters,
    log_current: f64,
    scale: f64,
    block_accepted: usize,
    visits: Vec<[f64; HOW_MANY]>,
    factor: Option<Vec<Vec<f64>>>,
}

impl Walker {
    fn new(beta: f64, departure: Parameters, log_start: f64) -> Self {
        Walker {
            beta,
            current: departure,
            log_current: log_start,
            scale: 1.0,
            block_accepted: 0,
            visits: Vec::new(),
            factor: None,
        }
    }

    fn step_forward(
        &mut self,
        iteration: usize,
        setup: &Setup,
        sampler: &mut Sampler,
        density: &impl Fn(&Parameters) -> f64,
    ) -> bool {
        const BLOCK: usize = 50;
        const TARGET: f64 = 0.234;
        let settings = setup.settings;
        let learned_start = settings.burn_in / 4;
        let toggle = settings.burn_in / 2;
        if iteration < settings.burn_in && iteration > 0 && iteration % BLOCK == 0 {
            let rate = self.block_accepted as f64 / BLOCK as f64;
            self.scale = (self.scale * (rate - TARGET).exp()).clamp(1e-3, 10.0);
            self.block_accepted = 0;
        }
        if iteration == toggle && self.visits.len() > 2 * setup.free.len() {
            self.factor = covariance_factor(&self.visits, &setup.free, &settings.step);
            if self.factor.is_some() {
                self.scale = 1.0;
            }
            self.visits = Vec::new();
        }
        let mut proposed = self.current.components();
        match &self.factor {
            Some(cholesky) => {
                let drawn_ones: Vec<f64> = setup.free.iter().map(|_| normal_law(sampler)).collect();
                let ratio = 2.38 / (setup.free.len() as f64).sqrt();
                for (line, rank) in setup.free.iter().enumerate() {
                    let step: f64 = (0..=line).map(|k| cholesky[line][k] * drawn_ones[k]).sum();
                    proposed[*rank] += self.scale * ratio * step;
                }
            }
            None => {
                for (rank, value) in proposed.iter_mut().enumerate() {
                    let step = self.scale * settings.step[rank] * normal_law(sampler);
                    if setup.span[rank] > 0.0 {
                        *value += step;
                    }
                }
            }
        }
        let proposed = Parameters::from_components(proposed);
        let log_proposed = density(&proposed);

        let accepted = (log_proposed > self.log_current
            || sampler.between(0.0, 1.0).ln() < self.beta * (log_proposed - self.log_current))
            && log_proposed > f64::NEG_INFINITY;
        if accepted {
            self.current = proposed;
            self.log_current = log_proposed;
            self.block_accepted += 1;
        }
        if iteration >= learned_start && iteration < toggle {
            self.visits.push(self.current.components());
        }
        accepted
    }
}

fn covariance_factor(
    visits: &[[f64; HOW_MANY]],
    free: &[usize],
    step: &[f64; HOW_MANY],
) -> Option<Vec<Vec<f64>>> {
    let n = visits.len() as f64;
    let d = free.len();
    let means: Vec<f64> = free
        .iter()
        .map(|rank| visits.iter().map(|v| v[*rank]).sum::<f64>() / n)
        .collect();
    let mut covariance = vec![vec![0.0; d]; d];
    for (i, ri) in free.iter().enumerate() {
        for (j, rj) in free.iter().enumerate().take(i + 1) {
            let sum: f64 = visits
                .iter()
                .map(|v| (v[*ri] - means[i]) * (v[*rj] - means[j]))
                .sum();
            covariance[i][j] = sum / (n - 1.0);
            covariance[j][i] = covariance[i][j];
        }
        covariance[i][i] += 0.01 * step[*ri] * step[*ri];
    }
    let mut factor = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| factor[i][k] * factor[j][k]).sum();
            if i == j {
                let remainder = covariance[i][i] - sum;
                if remainder <= 0.0 || !remainder.is_finite() {
                    return None;
                }
                factor[i][j] = remainder.sqrt();
            } else {
                factor[i][j] = (covariance[i][j] - sum) / factor[j][j];
            }
        }
    }
    Some(factor)
}

fn starting_point(
    model: &FastModel,
    bounds: &Bounds,
    measurements: &[&Measurement],
    dispersed: bool,
    sampler: &mut Sampler,
) -> Result<(Parameters, f64), GprError> {
    if !dispersed {
        let center = bounds.center();
        let log_center = log_posterior(model, bounds, &center, measurements);
        if log_center > f64::NEG_INFINITY {
            return Ok((center, log_center));
        }
    }
    let (low, high) = (bounds.low.components(), bounds.high.components());
    for _ in 0..200 {
        let mut components = [0.0; HOW_MANY];
        for rank in 0..HOW_MANY {
            components[rank] = sampler.between(low[rank], high[rank]);
        }
        let point = Parameters::from_components(components);
        let log_density = log_posterior(model, bounds, &point, measurements);
        if log_density > f64::NEG_INFINITY {
            return Ok((point, log_density));
        }
    }
    Err(GprError::MalformedFile(
        "no admissible starting point: the physics rejects the whole prior".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINGERPRINT_ONE_STEP: u64 = 4_694_244_380_063_258_517;
    use crate::experiments::case_measurements;
    use scenes::measurements::MeasurementSet;

    fn both_radars(measurements: &MeasurementSet) -> Vec<&Measurement> {
        measurements
            .radar_reflection
            .iter()
            .chain(measurements.croque_monsieur.iter())
            .collect()
    }

    #[test]
    fn cholesky_factor_rebuilds_covariance() {
        let mut sampler = Sampler::from_seed(5);
        let visits: Vec<[f64; HOW_MANY]> = (0..5_000)
            .map(|_| {
                let a = normal_law(&mut sampler);
                let b = 0.9 * a + 0.1 * normal_law(&mut sampler);
                [a, b, 0.0, 0.0, 0.0, 0.0, 0.0]
            })
            .collect();
        let step = [1e-6; HOW_MANY];
        let l = covariance_factor(&visits, &[0, 1], &step).unwrap();
        let c01 = l[1][0] * l[0][0];
        assert!((l[0][0] * l[0][0] - 1.0).abs() < 0.05);
        assert!((c01 - 0.9).abs() < 0.05, "{c01}");
        assert!(covariance_factor(&visits, &[0, 2], &[0.1; HOW_MANY]).is_some());
    }

    #[test]
    fn same_seed_gives_same_chain() {
        let (model, measurements, _) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let radars = both_radars(&measurements);
        let settings = McmcSettings::fast_ones(7);
        let single = explore(&model, &bounds, &radars, &settings).unwrap();
        let two = explore(&model, &bounds, &radars, &settings).unwrap();
        assert_eq!(single, two);
    }

    #[test]
    fn chain_moves_and_stays_in_bounds() {
        let (model, measurements, _) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let chain = explore(
            &model,
            &bounds,
            &both_radars(&measurements),
            &McmcSettings::fast_ones(7),
        )
        .unwrap();
        assert!(chain.acceptances > 0, "the chain never moved");
        assert_eq!(chain.samples.len(), 200);
        for point in &chain.samples {
            assert!(bounds.contains(point), "{point:?}");
        }
    }

    #[test]
    fn ninety_percent_interval_brackets_median() {
        let (model, measurements, _) = case_measurements(11);
        let chain = explore(
            &model,
            &Bounds::de_reference(),
            &both_radars(&measurements),
            &McmcSettings::fast_ones(7),
        )
        .unwrap();
        for component in 0..HOW_MANY {
            let (low, high) = chain.interval(component, 0.90);
            let median = chain.quantile(component, 0.5);
            assert!(low <= median && median <= high, "{low} {median} {high}");
            assert!(high >= low);
        }
    }

    fn two_modes(point: &Parameters) -> f64 {
        let bounds = Bounds::de_reference();
        if !bounds.contains(point) {
            return f64::NEG_INFINITY;
        }
        let (center, span, value) = (
            bounds.center().components(),
            bounds.span(),
            point.components(),
        );
        let mode = |x: f64| -0.5 * ((point.x_m - x) / 0.5).powi(2);
        let (one, two) = (mode(7.0), mode(13.0));
        let position = one.max(two) + (1.0 + (-(one - two).abs()).exp()).ln();
        position
            + (1..HOW_MANY)
                .map(|rank| -0.5 * ((value[rank] - center[rank]) / (0.05 * span[rank])).powi(2))
                .sum::<f64>()
    }

    fn share_in_second_mode(steps: usize) -> (f64, Range) {
        let bounds = Bounds::de_reference();
        let settings = McmcSettings {
            iterations: 20_000,
            burn_in: 5_000,
            steps,
            max_temperature: 20.0,
            ..McmcSettings::de_reference(2077)
        };
        let departure = Parameters {
            x_m: 7.0,
            ..bounds.center()
        };
        let (mut second, mut seen_ones) = (0, 0);
        let range = traverse(
            two_modes,
            (departure, two_modes(&departure)),
            &bounds,
            &settings,
            &mut Sampler::from_seed(settings.seed),
            |point| {
                second += usize::from(point.x_m > 10.0);
                seen_ones += 1;
            },
        );
        (second as f64 / seen_ones as f64, range)
    }

    #[test]
    fn tempering_crosses_between_modes_and_single_chain_does_not() {
        let (alone_one, _) = share_in_second_mode(1);
        assert!(alone_one < 0.01, "{alone_one}");
        let (tempered, range) = share_in_second_mode(4);
        assert!((tempered - 0.5).abs() < 0.15, "{tempered}");
        let swaps = range.accepted_swaps as f64 / range.proposed_swaps as f64;
        assert!(swaps > 0.1 && swaps < 0.9, "{swaps}");
    }

    fn two_unequal_modes(point: &Parameters) -> f64 {
        let weight = |x: f64, share: f64| share.ln() - 0.5 * ((point.x_m - x) / 0.5).powi(2);
        let (one, two) = (weight(7.0, 0.25), weight(13.0, 0.75));
        let position = one.max(two) + (1.0 + (-(one - two).abs()).exp()).ln();
        two_modes(point) - two_modes_position(point) + position
    }

    fn two_modes_position(point: &Parameters) -> f64 {
        let mode = |x: f64| -0.5 * ((point.x_m - x) / 0.5).powi(2);
        let (one, two) = (mode(7.0), mode(13.0));
        one.max(two) + (1.0 + (-(one - two).abs()).exp()).ln()
    }

    #[test]
    fn tempering_targets_exact_law_not_only_the_two_modes() {
        let bounds = Bounds::de_reference();
        let settings = McmcSettings {
            iterations: 60_000,
            burn_in: 10_000,
            steps: 4,
            max_temperature: 20.0,
            ..McmcSettings::de_reference(2077)
        };
        let departure = Parameters {
            x_m: 7.0,
            ..bounds.center()
        };
        let mut second: Vec<f64> = Vec::new();
        let mut seen_ones = 0;
        traverse(
            two_unequal_modes,
            (departure, two_unequal_modes(&departure)),
            &bounds,
            &settings,
            &mut Sampler::from_seed(settings.seed),
            |point| {
                seen_ones += 1;
                if point.x_m > 10.0 {
                    second.push(point.x_m);
                }
            },
        );
        let share = second.len() as f64 / seen_ones as f64;
        assert!((share - 0.75).abs() < 0.05, "{share}");
        let average = second.iter().sum::<f64>() / second.len() as f64;
        let gap = (second.iter().map(|x| (x - average).powi(2)).sum::<f64>() / second.len() as f64)
            .sqrt();
        assert!((average - 13.0).abs() < 0.05, "{average}");
        assert!((gap - 0.5).abs() < 0.05, "{gap}");
    }

    #[test]
    fn single_step_gives_pre_tempering_chain() {
        let (model, measurements, _) = case_measurements(11);
        let chain = explore(
            &model,
            &Bounds::de_reference(),
            &both_radars(&measurements),
            &McmcSettings::fast_ones(7),
        )
        .unwrap();
        let fingerprint: f64 = chain
            .samples
            .iter()
            .enumerate()
            .map(|(i, point)| {
                point
                    .components()
                    .iter()
                    .enumerate()
                    .map(|(k, v)| v * (1.0 + k as f64) * (1.0 + i as f64))
                    .sum::<f64>()
            })
            .sum();
        assert_eq!(fingerprint.to_bits(), FINGERPRINT_ONE_STEP, "{fingerprint}");
    }

    #[test]
    fn without_data_cold_step_recovers_beta_share_prior() {
        let (model, _, _) = case_measurements(11);
        let budget = crate::budget::Budget {
            prior_common_share: 10.0,
            ..model.budget()
        };
        let model = model.with_budget(budget);
        let mut shares: Vec<f64> = Vec::new();
        explore_in_flux(
            &model,
            &Bounds::de_reference(),
            &[],
            &McmcSettings {
                iterations: 40_000,
                burn_in: 8_000,
                steps: 4,
                max_temperature: 20.0,
                ..McmcSettings::de_reference(3)
            },
            |point| shares.push(point.reflection_common_share),
        )
        .unwrap();
        let average = shares.iter().sum::<f64>() / shares.len() as f64;
        let under = shares.iter().filter(|f| **f < 0.27).count() as f64 / shares.len() as f64;
        assert!((average - 1.0 / 11.0).abs() < 0.01, "{average}");
        assert!((under - 0.957).abs() < 0.02, "{under}");
    }

    #[test]
    fn out_of_domain_beta_prior_is_rejected() {
        let (model, measurements, _) = case_measurements(11);
        for b in [0.5, f64::NAN, -1.0] {
            let budget = crate::budget::Budget {
                prior_common_share: b,
                ..model.budget()
            };
            let (other, _, _) = case_measurements(11);
            let other = other.with_budget(budget);
            assert!(explore(
                &other,
                &Bounds::de_reference(),
                &both_radars(&measurements),
                &McmcSettings::fast_ones(1)
            )
            .is_err());
        }
    }

    #[test]
    fn steps_range_from_one_to_inverse_of_max_temperature() {
        let settings = McmcSettings {
            steps: 4,
            max_temperature: 8.0,
            ..McmcSettings::fast_ones(1)
        };
        assert_eq!(settings.beta(0), 1.0);
        assert!((settings.beta(3) - 0.125).abs() < 1e-12);
        assert!((settings.beta(1) / settings.beta(2) - 2.0).abs() < 1e-12);
        assert_eq!(McmcSettings::fast_ones(1).beta(0), 1.0);
        for bad in [(0, 20.0), (4, 0.5), (4, f64::NAN), (4, f64::INFINITY)] {
            let settings = McmcSettings {
                steps: bad.0,
                max_temperature: bad.1,
                ..McmcSettings::fast_ones(1)
            };
            assert!(settings.check().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn absurd_settings_are_rejected() {
        let (model, measurements, _) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let every: Vec<&Measurement> = both_radars(&measurements);
        let bad = McmcSettings {
            burn_in: 300,
            iterations: 300,
            ..McmcSettings::fast_ones(1)
        };
        assert!(explore(&model, &bounds, &every, &bad).is_err());
        let bad = McmcSettings {
            step: [0.0, 0.1, 0.01, 0.01, 0.05, 0.05, 0.03],
            ..McmcSettings::fast_ones(1)
        };
        assert!(explore(&model, &bounds, &every, &bad).is_err());
    }
}
