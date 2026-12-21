use base::error::GprError;
use base::measurement::SensorPhysics;
use base::measurement::{Measurement, NoiseModel};
use inference::bench::EvidenceCase;
use inference::budget::Budget;
use inference::direct::FastModel;
use inference::mcmc::{explore_in_flux, McmcSettings, Range};
use inference::parameters::{Bounds, Parameters};
use physics::xrays::{line_flux, XRaySimulator};
use serde::{Deserialize, Serialize};

pub fn reference_levels() -> [f64; 9] {
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dispersion {
    pub sensor: String,
    pub points: usize,
    pub chi2_per_point: f64,
}

impl Dispersion {
    pub fn factor(&self) -> f64 {
        self.chi2_per_point.sqrt()
    }
}

fn standardized_residual(
    measurement: &Measurement,
    observed: f64,
    predicted: f64,
    budget: Budget,
) -> Option<f64> {
    let sigma = budget
        .inflate(&measurement.noise, measurement.sensor.physics, predicted)
        .std_dev_at_point(predicted);
    if sigma.is_nan() || sigma <= 0.0 {
        return None;
    }
    Some((observed - predicted) / sigma)
}

pub fn measure_dispersion(bench: &[EvidenceCase], model: &FastModel) -> Vec<Dispersion> {
    let mut sums: std::collections::BTreeMap<String, (usize, f64)> =
        std::collections::BTreeMap::new();
    for case in bench {
        for measurement in case.measurements.every() {
            let Ok(prediction) = model.predict(&case.truth, measurement) else {
                continue;
            };
            let input = sums
                .entry(measurement.sensor.physics.label().to_string())
                .or_insert((0, 0.0));
            for (observed, predicted) in
                measurement.data.values.iter().zip(prediction.values.iter())
            {
                if let Some(residual) =
                    standardized_residual(measurement, *observed, *predicted, model.budget())
                {
                    input.0 += 1;
                    input.1 += residual * residual;
                }
            }
        }
    }
    sums.into_iter()
        .map(|(sensor, (points, sum))| Dispersion {
            sensor,
            points,
            chi2_per_point: if points == 0 {
                f64::NAN
            } else {
                sum / points as f64
            },
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityPoint {
    pub level: f64,
    pub depth_coverage: f64,
    pub position_coverage: f64,
}

impl ReliabilityPoint {
    pub fn depth_gap(&self) -> f64 {
        self.depth_coverage - self.level
    }

    pub fn uncertainty(&self, scenes: usize) -> f64 {
        if scenes == 0 {
            return f64::NAN;
        }
        (self.level * (1.0 - self.level) / scenes as f64).sqrt()
    }

    pub fn gap_in_sigmas(&self, scenes: usize) -> f64 {
        let uncertainty = self.uncertainty(scenes);
        if uncertainty <= 0.0 {
            return f64::NAN;
        }
        self.depth_gap() / uncertainty
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reliability {
    pub scenes: usize,
    pub points: Vec<ReliabilityPoint>,
    pub pit_mean: f64,
    pub pit_std_dev: f64,
}

impl Reliability {
    pub fn max_gap_in_sigmas(&self) -> f64 {
        self.points
            .iter()
            .map(|point| point.gap_in_sigmas(self.scenes).abs())
            .fold(0.0, f64::max)
    }

    pub fn max_gap(&self) -> f64 {
        self.points
            .iter()
            .map(|point| {
                (point.depth_coverage - point.level)
                    .abs()
                    .max((point.position_coverage - point.level).abs())
            })
            .fold(0.0, f64::max)
    }

    pub fn ratio(&self) -> String {
        let mut text = format!(
            "RELIABILITY CURVE — {} scenes\n\n\
             stated level | depth coverage | position coverage | gap | \
             uncertainty | gap in sigmas\n",
            self.scenes
        );
        for point in &self.points {
            text.push_str(&format!(
                "{:>13.0} % | {:>19.0} % | {:>17.0} % | {:>+3.0} pt | {:>9.1} pt | \
                 {:>+15.1}\n",
                point.level * 100.0,
                point.depth_coverage * 100.0,
                point.position_coverage * 100.0,
                point.depth_gap() * 100.0,
                point.uncertainty(self.scenes) * 100.0,
                point.gap_in_sigmas(self.scenes)
            ));
        }
        text.push_str(&format!(
            "\nMaximum gap to the diagonal: {:.0} percentage points, i.e. {:.1} sampling \
             standard deviations\n\
             PIT on the depth: mean {:.3} (0.500 expected), standard deviation {:.3} \
             (0.289 expected)\n",
            self.max_gap() * 100.0,
            self.max_gap_in_sigmas(),
            self.pit_mean,
            self.pit_std_dev
        ));
        text
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneTrial {
    pub index: usize,
    pub in_depth: Vec<bool>,
    pub in_position: Vec<bool>,
    pub pit: f64,
    pub reflection_share: f64,
    pub transmission_share: f64,
    pub acceptance: f64,
    #[serde(default)]
    pub depth_width_90_m: Option<f64>,
}

const CELLS: usize = 1024;

#[derive(Debug, Clone, PartialEq)]
struct Histogram {
    low: f64,
    high: f64,
    counts: Vec<usize>,
}

impl Histogram {
    fn new(low: f64, high: f64) -> Self {
        Histogram {
            low,
            high,
            counts: vec![0; CELLS],
        }
    }

    fn add(&mut self, value: f64) {
        if value.is_nan() {
            return;
        }
        let width = self.high - self.low;
        let cell = if width > 0.0 {
            ((value - self.low) / width * CELLS as f64).floor()
        } else {
            0.0
        };
        self.counts[cell.clamp(0.0, (CELLS - 1) as f64) as usize] += 1;
    }

    fn quantile(&self, fraction: f64) -> f64 {
        let total: usize = self.counts.iter().sum();
        if total == 0 {
            return f64::NAN;
        }
        let width = (self.high - self.low) / CELLS as f64;
        let target = total as f64 * fraction.clamp(0.0, 1.0);
        let mut cumul = 0.0;
        for (rank, counted) in self.counts.iter().enumerate() {
            let next = cumul + *counted as f64;
            if next >= target && *counted > 0 {
                let within = (target - cumul) / *counted as f64;
                return self.low + (rank as f64 + within) * width;
            }
            cumul = next;
        }
        self.high
    }

    fn median(&self) -> f64 {
        self.quantile(0.5)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Digest {
    truth: [f64; 2],
    under: [usize; 2],
    equal: [usize; 2],
    n_retained: usize,
    shares: [Histogram; 2],
    depth: Histogram,
    acceptances: usize,
    proposals: usize,
}

impl Digest {
    pub fn new(position_m: f64, depth_m: f64, bounds: &Bounds) -> Self {
        let (low, high) = (bounds.low.components(), bounds.high.components());
        Digest {
            truth: [position_m, depth_m],
            under: [0; 2],
            equal: [0; 2],
            n_retained: 0,
            shares: [
                Histogram::new(low[4], high[4]),
                Histogram::new(low[5], high[5]),
            ],
            depth: Histogram::new(low[1], high[1]),
            acceptances: 0,
            proposals: 0,
        }
    }

    pub fn observe(&mut self, point: &Parameters) {
        let values = point.components();
        for (rank, truth) in self.truth.iter().enumerate() {
            if values[rank] < *truth {
                self.under[rank] += 1;
            } else if values[rank] == *truth {
                self.equal[rank] += 1;
            }
        }
        self.shares[0].add(values[4]);
        self.shares[1].add(values[5]);
        self.depth.add(values[1]);
        self.n_retained += 1;
    }

    pub fn add_the_path(&mut self, range: &Range) {
        self.acceptances += range.acceptances;
        self.proposals += range.proposals;
    }

    pub fn n_retained(&self) -> usize {
        self.n_retained
    }

    pub fn trial(&self, index: usize, levels: &[f64]) -> SceneTrial {
        let n = self.n_retained as f64;
        let inside = |rank: usize| -> Vec<bool> {
            levels
                .iter()
                .map(|level| {
                    let remainder = (1.0 - level.clamp(0.0, 1.0)) / 2.0;
                    let under = self.under[rank] as f64;
                    let at_most = (self.under[rank] + self.equal[rank]) as f64;
                    self.n_retained > 0
                        && at_most >= remainder * n
                        && under <= (1.0 - remainder) * n
                })
                .collect()
        };
        SceneTrial {
            index,
            in_depth: inside(1),
            in_position: inside(0),
            pit: self.under[1] as f64 / n.max(1.0),
            reflection_share: finite_or_zero(self.shares[0].median()),
            transmission_share: finite_or_zero(self.shares[1].median()),
            acceptance: self.acceptances as f64 / self.proposals.max(1) as f64,
            depth_width_90_m: Some(self.depth.quantile(0.95) - self.depth.quantile(0.05))
                .filter(|width| width.is_finite()),
        }
    }
}

pub fn both_radars_measurements(case: &EvidenceCase) -> Option<Vec<&Measurement>> {
    case.carries_both_radars().then(|| {
        case.measurements
            .radar_reflection
            .iter()
            .chain(case.measurements.croque_monsieur.iter())
            .collect()
    })
}

pub fn test_a_scene(
    case: &EvidenceCase,
    model: &FastModel,
    bounds: &Bounds,
    settings: &McmcSettings,
    levels: &[f64],
) -> Result<Option<SceneTrial>, GprError> {
    let Some(measurements) = both_radars_measurements(case) else {
        return Ok(None);
    };
    let mut digest = Digest::new(case.truth.x_m, case.truth.depth_m, bounds);
    let range = explore_in_flux(
        model,
        bounds,
        &measurements,
        &McmcSettings {
            seed: settings.seed ^ case.seed,
            ..*settings
        },
        |point| digest.observe(point),
    )?;
    digest.add_the_path(&range);
    Ok(Some(digest.trial(case.index, levels)))
}

fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

pub fn trial_reliability(trials: &[SceneTrial], levels: &[f64]) -> Result<Reliability, GprError> {
    let retained = trials.len();
    if retained == 0 {
        return Err(GprError::MalformedFile(
            "no scene carries both radars: nothing to calibrate".to_string(),
        ));
    }
    let count_up = |rank: usize, depth: bool| {
        trials
            .iter()
            .filter(|trial| {
                if depth {
                    trial.in_depth[rank]
                } else {
                    trial.in_position[rank]
                }
            })
            .count() as f64
            / retained as f64
    };
    let average = trials.iter().map(|e| e.pit).sum::<f64>() / retained as f64;
    let variance = trials
        .iter()
        .map(|e| (e.pit - average).powi(2))
        .sum::<f64>()
        / retained as f64;
    Ok(Reliability {
        scenes: retained,
        points: levels
            .iter()
            .enumerate()
            .map(|(rank, level)| ReliabilityPoint {
                level: *level,
                depth_coverage: count_up(rank, true),
                position_coverage: count_up(rank, false),
            })
            .collect(),
        pit_mean: average,
        pit_std_dev: variance.sqrt(),
    })
}

pub fn measure_reliability(
    bench: &[EvidenceCase],
    model: &FastModel,
    bounds: &Bounds,
    settings: &McmcSettings,
    levels: &[f64],
) -> Result<Reliability, GprError> {
    let mut trials = Vec::new();
    for case in bench {
        if let Some(trial) = test_a_scene(case, model, bounds, settings, levels)? {
            trials.push(trial);
        }
    }
    trial_reliability(&trials, levels)
}

pub fn fixed_share_bounds(bounds: Bounds, reflection: f64, transmission: f64) -> Bounds {
    let (reflection, transmission) = (reflection.clamp(0.0, 1.0), transmission.clamp(0.0, 1.0));
    Bounds {
        low: bounds.low.with_common_shares(reflection, transmission),
        high: bounds.high.with_common_shares(reflection, transmission),
    }
}

pub fn gaussian_bench(bench: &[EvidenceCase]) -> Vec<EvidenceCase> {
    bench
        .iter()
        .map(|case| {
            let mut copy = case.clone();
            for measurement in [
                &mut copy.measurements.radar_reflection,
                &mut copy.measurements.croque_monsieur,
                &mut copy.measurements.radar_amplitude,
            ]
            .into_iter()
            .flatten()
            {
                if measurement.noise.law == NoiseModel::Mixture
                    || measurement.noise.law == NoiseModel::Student
                {
                    measurement.noise.law = NoiseModel::Gauss;
                    measurement.noise.degrees_of_freedom = 0.0;
                }
            }
            copy
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeasurementDigest {
    pub traces: usize,
    pub sum: f64,
    pub sum_of_squares: f64,
}

pub fn estimate_common_share(digests: &[MeasurementDigest]) -> f64 {
    let (points, squares) = digests.iter().fold((0usize, 0.0), |(n, s), r| {
        (n + r.traces, s + r.sum_of_squares)
    });
    let useful_ones: Vec<&MeasurementDigest> = digests.iter().filter(|r| r.traces >= 2).collect();
    if points == 0 || squares <= 0.0 || useful_ones.is_empty() {
        return f64::NAN;
    }
    let variance = squares / points as f64;
    let sum: f64 = useful_ones
        .iter()
        .map(|r| {
            let n = r.traces as f64;
            let average = r.sum / n;
            (average * average / variance - 1.0 / n) / (1.0 - 1.0 / n)
        })
        .sum();
    (sum / useful_ones.len() as f64).clamp(0.0, 1.0)
}

pub fn measure_common_share(
    bench: &[EvidenceCase],
    model: &FastModel,
    physics: SensorPhysics,
) -> f64 {
    estimate_common_share(&digest_measurements(bench, model, physics))
}

pub fn digest_measurements(
    bench: &[EvidenceCase],
    model: &FastModel,
    physics: SensorPhysics,
) -> Vec<MeasurementDigest> {
    let mut digests = Vec::new();
    for case in bench {
        for measurement in case.measurements.every() {
            if measurement.sensor.physics != physics {
                continue;
            }
            let Ok(prediction) = model.predict(&case.truth, measurement) else {
                continue;
            };
            let mut digest = MeasurementDigest {
                traces: 0,
                sum: 0.0,
                sum_of_squares: 0.0,
            };
            for (observed, predicted) in
                measurement.data.values.iter().zip(prediction.values.iter())
            {
                if let Some(residual) =
                    standardized_residual(measurement, *observed, *predicted, model.budget())
                {
                    digest.traces += 1;
                    digest.sum += residual;
                    digest.sum_of_squares += residual * residual;
                }
            }
            digests.push(digest);
        }
    }
    digests
}

pub fn residuals_per_measurement(
    bench: &[EvidenceCase],
    model: &FastModel,
    physics: SensorPhysics,
) -> Vec<Vec<f64>> {
    let mut measurements = Vec::new();
    for case in bench {
        for measurement in case.measurements.every() {
            if measurement.sensor.physics != physics {
                continue;
            }
            let Ok(prediction) = model.predict(&case.truth, measurement) else {
                continue;
            };
            measurements.push(
                measurement
                    .data
                    .values
                    .iter()
                    .zip(prediction.values.iter())
                    .filter_map(|(observed, predicted)| {
                        standardized_residual(measurement, *observed, *predicted, model.budget())
                    })
                    .collect(),
            );
        }
    }
    measurements
}

pub fn robust_factor(measurements: &[Vec<f64>]) -> f64 {
    let mut values: Vec<f64> = measurements.iter().flatten().map(|z| z.abs()).collect();
    if values.is_empty() {
        return f64::NAN;
    }
    values.sort_by(f64::total_cmp);
    let medium = values.len() / 2;
    let median = if values.len() % 2 == 0 {
        0.5 * (values[medium - 1] + values[medium])
    } else {
        values[medium]
    };
    1.482_6 * median
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedMixture {
    pub scale: f64,
    pub share: f64,
    pub factor: f64,
}

pub fn fit_the_mixture(measurements: &[Vec<f64>]) -> FittedMixture {
    let z: Vec<f64> = measurements.iter().flatten().copied().collect();
    let mut scale = robust_factor(measurements);
    if z.len() < 10 || scale.is_nan() || scale <= 0.0 {
        return FittedMixture {
            scale,
            share: f64::NAN,
            factor: f64::NAN,
        };
    }
    let (mut share, mut wide) = (0.05, 10.0 * scale);
    let density = |x: f64, s: f64| (-0.5 * x * x / (s * s)).exp() / s;
    for _ in 0..500 {
        let (mut r_total, mut core2, mut wide2) = (0.0, 0.0, 0.0);
        for x in &z {
            let a = share * density(*x, wide);
            let b = (1.0 - share) * density(*x, scale);
            let r = if a + b > 0.0 { a / (a + b) } else { 1.0 };
            r_total += r;
            wide2 += r * x * x;
            core2 += (1.0 - r) * x * x;
        }
        let n = z.len() as f64;
        let new_share = (r_total / n).clamp(1e-6, 0.5);
        let new_core = (core2 / (n - r_total).max(1.0)).sqrt();
        let new_wide = (wide2 / r_total.max(1e-12)).sqrt().max(new_core);
        let finished = (new_share - share).abs() < 1e-10 && (new_core - scale).abs() < 1e-12;
        share = new_share;
        scale = new_core;
        wide = new_wide;
        if finished {
            break;
        }
    }
    FittedMixture {
        scale,
        share,
        factor: wide / scale,
    }
}

pub fn core_common_share(measurements: &[Vec<f64>]) -> f64 {
    let scale = robust_factor(measurements);
    let digests: Vec<MeasurementDigest> = measurements
        .iter()
        .map(|residuals| {
            let mut sorted_items = residuals.clone();
            sorted_items.sort_by(f64::total_cmp);
            let median = sorted_items
                .get(sorted_items.len() / 2)
                .copied()
                .unwrap_or(0.0);
            residuals
                .iter()
                .filter(|z| (*z - median).abs() <= 5.0 * scale)
                .fold(
                    MeasurementDigest {
                        traces: 0,
                        sum: 0.0,
                        sum_of_squares: 0.0,
                    },
                    |mut digest, z| {
                        digest.traces += 1;
                        digest.sum += z;
                        digest.sum_of_squares += z * z;
                        digest
                    },
                )
        })
        .filter(|digest| {
            digest.traces == 0 || (digest.sum / digest.traces as f64).abs() <= 5.0 * scale
        })
        .collect();
    estimate_common_share(&digests)
}

pub fn robust_corrected_budget(budget: Budget, reflection: f64, transmission: f64) -> Budget {
    let multiply = |terms: inference::budget::Terms, factor: f64| {
        if factor.is_finite() && factor > 0.0 {
            terms.multiplied(factor)
        } else {
            terms
        }
    };
    Budget {
        reflection: multiply(budget.reflection, reflection),
        transmission: multiply(budget.transmission, transmission),
        ..budget
    }
}

pub fn measured_share_budget(budget: Budget, reflection: f64, transmission: f64) -> Budget {
    let replace = |mut terms: inference::budget::Terms, share: f64| {
        if share.is_finite() {
            terms.common_share = share;
        }
        terms
    };
    Budget {
        reflection: replace(budget.reflection, reflection),
        transmission: replace(budget.transmission, transmission),
        ..budget
    }
}

pub fn factor_of(dispersions: &[Dispersion], physics: SensorPhysics) -> f64 {
    dispersions
        .iter()
        .find(|dispersion| dispersion.sensor == physics.label())
        .map(|dispersion| dispersion.factor())
        .unwrap_or(f64::NAN)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CountingError {
    pub overdispersion: f64,
    pub log_bias: f64,
    pub points: usize,
    pub zero_predictions: usize,
}

impl CountingError {
    pub fn declarable(&self) -> bool {
        self.overdispersion.is_finite()
            && self.zero_predictions == 0
            && self.log_bias * self.log_bias < self.overdispersion / 16.0
    }
}

pub fn estimate_counting_error(pairs: &[(f64, f64)]) -> CountingError {
    let (mut excess, mut squares, mut logs, mut points, mut zero_predictions) =
        (0.0, 0.0, 0.0, 0, 0);
    for (observed, expected) in pairs {
        if *expected <= 0.0 {
            if *observed > 0.0 {
                zero_predictions += 1;
            }
            continue;
        }
        let gap = observed - expected;
        excess += gap * gap - expected;
        squares += expected * expected;
        logs += (observed.max(0.5) / expected).ln();
        points += 1;
    }
    let overdispersion = if squares > 0.0 && excess.is_finite() {
        (excess / squares).max(0.0)
    } else {
        f64::NAN
    };
    CountingError {
        overdispersion,
        log_bias: if points > 0 {
            logs / points as f64
        } else {
            f64::NAN
        },
        points,
        zero_predictions,
    }
}

pub fn measure_counting_error(
    bench: &[EvidenceCase],
    model: &FastModel,
    physics: SensorPhysics,
) -> CountingError {
    let mut pairs = Vec::new();
    for case in bench {
        for measurement in case.measurements.every() {
            if measurement.sensor.physics != physics || measurement.noise.law != NoiseModel::Poisson
            {
                continue;
            }
            let Ok(prediction) = model.predict(&case.truth, measurement) else {
                continue;
            };
            let duration = measurement.noise.counting_factor;
            for (observed, predicted) in
                measurement.data.values.iter().zip(prediction.values.iter())
            {
                pairs.push(((observed * duration).max(0.0).round(), predicted * duration));
            }
        }
    }
    estimate_counting_error(&pairs)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct XRayCount {
    pub hits: f64,
    pub hits_per_flux: f64,
    pub mass_g_per_cm2: f64,
    pub distance_m: f64,
}

pub fn xray_counts(bench: &[EvidenceCase], model: &FastModel) -> Vec<XRayCount> {
    let lines_spectral = model.xrays().lines_spectral();
    let mut points = Vec::new();
    for case in bench {
        for measurement in case.measurements.every() {
            if measurement.sensor.physics != SensorPhysics::XRays
                || measurement.noise.law != NoiseModel::Poisson
            {
                continue;
            }
            let (Ok(prediction), Ok(columns)) = (
                model.predict(&case.truth, measurement),
                model.xray_columns(&case.truth, measurement),
            ) else {
                continue;
            };
            let duration = measurement.noise.counting_factor;
            for ((observed, predicted), (mass, distance)) in measurement
                .data
                .values
                .iter()
                .zip(prediction.values.iter())
                .zip(columns)
            {
                let v = model.xrays().mass_heterogeneity.powi(2);
                let (flux, _) = line_flux(&lines_spectral, mass, distance, v);
                points.push(XRayCount {
                    hits: (observed * duration).max(0.0).round(),
                    hits_per_flux: if flux > 0.0 {
                        predicted * duration / flux
                    } else {
                        0.0
                    },
                    mass_g_per_cm2: mass,
                    distance_m: distance,
                });
            }
        }
    }
    points
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimatedHeterogeneity {
    pub relative_share: f64,
    pub relative_uncertainty: f64,
    pub constant_bias: f64,
    pub bias_uncertainty: f64,
    pub significant_bias: bool,
    pub applicable: bool,
    pub converges: bool,
    pub error_est: CountingError,
    pub without_correction: CountingError,
    pub out_of_domain_share: f64,
    pub at_limit: bool,
}

impl EstimatedHeterogeneity {
    pub fn applied(&self) -> f64 {
        if self.applicable {
            self.relative_share
        } else {
            0.0
        }
    }
}

const MAX_HETEROGENEITY: f64 = 0.5;

const TOLERATED_OUT_OF_DOMAIN_SHARE: f64 = 0.05;

#[derive(Clone, Copy)]
struct Fit {
    v: f64,
    b: f64,
    variance_v: f64,
    variance_b: f64,
    converges: bool,
}

fn fit_v_and_b(
    points: &[XRayCount],
    predict: &impl Fn(f64) -> Vec<(f64, f64)>,
    free_b: bool,
) -> Fit {
    let score = |v: f64, b: f64, phi: f64| {
        let (mut u_b, mut u_v, mut i_bb, mut i_bv, mut i_vv) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (p, (m0, dm0)) in points.iter().zip(predict(v)) {
            if m0 <= 0.0 {
                continue;
            }
            let m = b.exp() * m0;
            let g = dm0 / m0;
            let r = (p.hits - m) / (1.0 + phi * m);
            let w = m / (1.0 + phi * m);
            u_b += r;
            u_v += r * g;
            i_bb += w;
            i_bv += w * g;
            i_vv += w * g * g;
        }
        (u_b, u_v, i_bb, i_bv, i_vv)
    };
    let v_max = MAX_HETEROGENEITY.powi(2);
    let (mut v, mut b, mut phi) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut converges = points.is_empty();
    for _ in 0..20 {
        if points.is_empty() {
            break;
        }
        let mut stable_steps = false;
        for _ in 0..50 {
            let (u_b, u_v, i_bb, i_bv, i_vv) = score(v, b, phi);
            let determinant = i_bb * i_vv - i_bv * i_bv;
            let (step_b, step_v) = if !free_b {
                (0.0, if i_vv > 0.0 { u_v / i_vv } else { 0.0 })
            } else if determinant > 0.0 {
                (
                    (i_vv * u_b - i_bv * u_v) / determinant,
                    (i_bb * u_v - i_bv * u_b) / determinant,
                )
            } else if i_bb > 0.0 {
                (u_b / i_bb, 0.0)
            } else {
                (0.0, 0.0)
            };
            let new_v = (v + step_v).clamp(0.0, v_max);
            let step_b = if free_b && new_v != v + step_v && i_bb > 0.0 {
                u_b / i_bb
            } else {
                step_b
            };
            let new_b = (b + step_b).clamp(-3.0, 3.0);
            stable_steps = (new_v - v).abs() < 1e-12 && (new_b - b).abs() < 1e-10;
            (v, b) = (new_v, new_b);
            if stable_steps {
                break;
            }
        }
        let pairs: Vec<(f64, f64)> = points
            .iter()
            .zip(predict(v))
            .map(|(p, (m, _))| (p.hits, b.exp() * m))
            .collect();
        let error_est = estimate_counting_error(&pairs);
        let new_phi = if error_est.overdispersion.is_finite() {
            error_est.overdispersion
        } else {
            0.0
        };
        converges = stable_steps && (new_phi - phi).abs() <= 1e-6 * phi.max(1e-6);
        phi = new_phi;
        if converges {
            break;
        }
    }
    let (_, _, i_bb, i_bv, i_vv) = score(v, b, phi);
    let determinant = i_bb * i_vv - i_bv * i_bv;
    let (variance_b, variance_v) = if !free_b {
        (0.0, 1.0 / i_vv)
    } else if determinant > 0.0 {
        (i_vv / determinant, i_bb / determinant)
    } else {
        (f64::NAN, f64::NAN)
    };
    Fit {
        v,
        b,
        variance_v,
        variance_b,
        converges,
    }
}

pub fn estimate_heterogeneity(
    points: &[XRayCount],
    simulator: &XRaySimulator,
) -> EstimatedHeterogeneity {
    let lines_spectral = simulator.lines_spectral();
    let predict = |v: f64| -> Vec<(f64, f64)> {
        points
            .iter()
            .map(|p| {
                let (flux, derivative) =
                    line_flux(&lines_spectral, p.mass_g_per_cm2, p.distance_m, v);
                (flux * p.hits_per_flux, derivative * p.hits_per_flux)
            })
            .collect()
    };
    let error_a = |v: f64| {
        let pairs: Vec<(f64, f64)> = points
            .iter()
            .zip(predict(v))
            .map(|(p, (m, _))| (p.hits, m))
            .collect();
        estimate_counting_error(&pairs)
    };
    let joint = fit_v_and_b(points, &predict, true);
    let significant_bias = joint.b.abs() > 2.0 * joint.variance_b.sqrt();
    let selected = if significant_bias {
        joint
    } else {
        fit_v_and_b(points, &predict, false)
    };
    let v = selected.v;
    let s = v.sqrt();
    let out_of_domain_share = points
        .iter()
        .map(|p| {
            let (mut total, mut outside) = (0.0, 0.0);
            for (weight, mu) in &lines_spectral {
                let mu_x = mu * p.mass_g_per_cm2;
                let term = weight * (-mu_x + 0.5 * mu_x * mu_x * v).exp();
                total += term;
                if mu_x * s > 1.0 {
                    outside += term;
                }
            }
            if total > 0.0 {
                outside / total
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    let at_limit = v >= MAX_HETEROGENEITY.powi(2);
    let applicable = !at_limit && out_of_domain_share <= TOLERATED_OUT_OF_DOMAIN_SHARE;
    EstimatedHeterogeneity {
        relative_share: s,
        relative_uncertainty: if s > 0.0 {
            selected.variance_v.sqrt() / (2.0 * s)
        } else {
            f64::NAN
        },
        constant_bias: joint.b,
        bias_uncertainty: joint.variance_b.sqrt(),
        significant_bias,
        applicable,
        converges: joint.converges && selected.converges,
        error_est: error_a(if applicable { v } else { 0.0 }),
        without_correction: error_a(0.0),
        out_of_domain_share,
        at_limit,
    }
}

pub fn measure_xray_heterogeneity(
    bench: &[EvidenceCase],
    model: &FastModel,
) -> EstimatedHeterogeneity {
    estimate_heterogeneity(&xray_counts(bench, model), model.xrays())
}

pub fn overdispersed_budget(budget: Budget, muons: f64, xrays: f64) -> Budget {
    let keep = |measurement: f64, before: f64| {
        if measurement.is_finite() {
            measurement
        } else {
            before
        }
    };
    Budget {
        counting: inference::budget::Overdispersions {
            muons: keep(muons, budget.counting.muons),
            xrays: keep(xrays, budget.counting.xrays),
        },
        ..budget
    }
}

pub fn corrected_budget(budget: Budget, dispersions: &[Dispersion]) -> Budget {
    let factor = |physics: SensorPhysics| {
        let measurement = factor_of(dispersions, physics);
        if measurement.is_finite() && measurement > 0.0 {
            measurement
        } else {
            1.0
        }
    };
    Budget {
        reflection: budget
            .reflection
            .multiplied(factor(SensorPhysics::RadarReflection)),
        transmission: budget
            .transmission
            .multiplied(factor(SensorPhysics::RadarTransmission)),
        ..budget
    }
}

pub fn radar_factor(dispersions: &[Dispersion]) -> f64 {
    let radars: Vec<&Dispersion> = dispersions
        .iter()
        .filter(|dispersion| dispersion.sensor.contains("ground-penetrating radar"))
        .collect();
    if radars.is_empty() {
        return f64::NAN;
    }
    let points: usize = radars.iter().map(|dispersion| dispersion.points).sum();
    if points == 0 {
        return f64::NAN;
    }
    let sum: f64 = radars
        .iter()
        .map(|dispersion| dispersion.chi2_per_point * dispersion.points as f64)
        .sum();
    (sum / points as f64).sqrt()
}

pub fn worst_radar_factor(dispersions: &[Dispersion]) -> f64 {
    dispersions
        .iter()
        .filter(|dispersion| dispersion.sensor.contains("ground-penetrating radar"))
        .map(|dispersion| dispersion.factor())
        .fold(1.0, |worst, factor| {
            let gap = |value: f64| (value.max(1.0 / value.max(1e-9)) - 1.0).abs();
            if gap(factor) > gap(worst) {
                factor
            } else {
                worst
            }
        })
}

pub fn dispersion_report(dispersions: &[Dispersion]) -> String {
    let mut text = String::from(
        "DISPERSION OF RESIDUALS, AT THE TRUE POINT\n\n\
         sensor                                   | points | chi2 per point | factor\n",
    );
    for dispersion in dispersions {
        text.push_str(&format!(
            "{:<40} | {:>6} | {:>14.2} | {:>7.2}\n",
            dispersion.sensor,
            dispersion.points,
            dispersion.chi2_per_point,
            dispersion.factor()
        ));
    }
    text.push_str(&format!(
        "\nRadar factor: {:.2} (1.00 = declared standard deviation right)\n",
        radar_factor(dispersions)
    ));
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use base::materials::MaterialTable;
    use inference::bench::{generate_bench, BenchSettings};

    fn table() -> MaterialTable {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    #[test]
    fn rank_digest_matches_chain_quantiles() {
        let mut rng = base::rng::Generator::from_seed(11);
        let bounds = Bounds::de_reference();
        let points: Vec<Parameters> = (0..3_001)
            .map(|_| {
                let mut c = Parameters::new(10.0, 1.2, 0.3, 0.1)
                    .with_common_shares(0.5, 0.5)
                    .components();
                c[0] += rng.float() * 4.0;
                c[1] += rng.float() - 0.5;
                c[4] = rng.float();
                c[5] = rng.float() * rng.float();
                Parameters::from_components(c)
            })
            .collect();
        let chain = inference::mcmc::Chain {
            samples: points.clone(),
            acceptances: 0,
            proposals: 0,
            best: points[0],
            best_log_density: 0.0,
        };
        let levels = reference_levels();
        let (mut agreements, mut at_edge) = (0, 0);
        for k in 0..200 {
            let depth = 0.65 + 1.1 * k as f64 / 200.0;
            let mut digest = Digest::new(12.0, depth, &bounds);
            points.iter().for_each(|point| digest.observe(point));
            let trial = digest.trial(0, &levels);
            let under = points.iter().filter(|p| p.components()[1] < depth).count();
            for (rank, level) in levels.iter().enumerate() {
                let (low, high) = chain.interval(1, *level);
                let expected = depth >= low && depth <= high;
                if trial.in_depth[rank] == expected {
                    agreements += 1;
                } else {
                    let remainder = (1.0 - level) / 2.0 * 3_001.0;
                    let margin = (under as f64 - remainder)
                        .abs()
                        .min((under as f64 - (3_001.0 - remainder)).abs());
                    assert!(
                        margin <= 1.5,
                        "disagreement far from a bound: {depth} {level}"
                    );
                    at_edge += 1;
                }
            }
            assert_eq!(trial.pit, under as f64 / 3_001.0);
        }
        assert!(
            at_edge <= 4,
            "{at_edge} disagreements out of {}",
            agreements + at_edge
        );
        let digest = {
            let mut r = Digest::new(12.0, 1.0, &bounds);
            points.iter().for_each(|point| r.observe(point));
            r.trial(0, &levels)
        };
        let one_cell = 1.0 / CELLS as f64;
        assert!((digest.reflection_share - chain.quantile(4, 0.5)).abs() < one_cell);
        assert!((digest.transmission_share - chain.quantile(5, 0.5)).abs() < one_cell);
    }

    fn synthetic_digests(share: f64, measurements: usize, traces: usize) -> Vec<MeasurementDigest> {
        let mut rng = base::rng::Generator::from_seed(2077);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        (0..measurements)
            .map(|_| {
                let common = share.sqrt() * gauss();
                let mut digest = MeasurementDigest {
                    traces,
                    sum: 0.0,
                    sum_of_squares: 0.0,
                };
                for _ in 0..traces {
                    let residual = 3.0 * (common + (1.0 - share).sqrt() * gauss());
                    digest.sum += residual;
                    digest.sum_of_squares += residual * residual;
                }
                digest
            })
            .collect()
    }

    #[test]
    fn common_share_is_recovered_on_synthetic_residuals() {
        for share in [0.0, 0.2, 0.67, 0.9] {
            let estimated = estimate_common_share(&synthetic_digests(share, 4000, 24));
            assert!((estimated - share).abs() < 0.05, "{share} : {estimated:.3}");
        }
    }

    #[test]
    fn without_usable_trace_common_share_is_undefined() {
        assert!(estimate_common_share(&[]).is_nan());
        let alone_one = MeasurementDigest {
            traces: 1,
            sum: 1.0,
            sum_of_squares: 1.0,
        };
        assert!(estimate_common_share(&[alone_one]).is_nan());
    }

    #[test]
    fn measured_share_replaces_assumed_share_and_nothing_else() {
        let budget = measured_share_budget(Budget::de_reference(), 0.1, f64::NAN);
        assert_eq!(budget.reflection.common_share, 0.1);
        assert_eq!(
            budget.reflection.relative,
            Budget::de_reference().reflection.relative
        );
        assert_eq!(budget.transmission, Budget::de_reference().transmission);
    }

    #[test]
    fn overdispersion_is_recovered_on_synthetic_counts() {
        let mut rng = base::rng::Generator::from_seed(2077);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        for phi in [0.0, 1e-4, 4e-4, 1e-2] {
            let pairs: Vec<(f64, f64)> = (0..20_000)
                .map(|rank| {
                    let expected = 26_000.0;
                    let sign = if rank % 2 == 0 { 1.0 } else { -1.0 };
                    let average = expected * (1.0 + sign * f64::sqrt(phi));
                    (average + average.sqrt() * gauss(), expected)
                })
                .collect();
            let error_est = estimate_counting_error(&pairs);
            assert!(
                (error_est.overdispersion - phi).abs() < 0.05 * phi + 2e-6,
                "{phi} : {:.3e}",
                error_est.overdispersion
            );
            assert!(error_est.log_bias.abs() < 0.01 + f64::sqrt(phi) / 50.0);
        }
        assert!(estimate_counting_error(&[]).overdispersion.is_nan());
        assert!(estimate_counting_error(&[(f64::NAN, 100.0)])
            .overdispersion
            .is_nan());
    }

    fn drawn_counts(s: f64, bias: f64, how_many: usize) -> (Vec<XRayCount>, XRaySimulator) {
        use scenes::noise::{normal_law, poisson_law};
        let simulator = XRaySimulator::new(table(), 6.0, 3.0).unwrap();
        let lines_spectral = simulator.lines_spectral();
        let mut sampler = scenes::sampler::Sampler::from_seed(5);
        let points = (0..how_many)
            .map(|rank| {
                let mass = 300.0 + 200.0 * rank as f64 / how_many as f64;
                let mean_flux = (0..3)
                    .map(|_| {
                        let drawn = mass * (1.0 + s * normal_law(&mut sampler));
                        line_flux(&lines_spectral, drawn, 2.3, 0.0).0
                    })
                    .sum::<f64>()
                    / 3.0;
                let hits_per_flux = 2.0;
                XRayCount {
                    hits: poisson_law(&mut sampler, bias * mean_flux * hits_per_flux),
                    hits_per_flux,
                    mass_g_per_cm2: mass,
                    distance_m: 2.3,
                }
            })
            .collect();
        (points, simulator)
    }

    #[test]
    fn heterogeneity_is_recovered_and_bias_vanishes() {
        let (points, simulator) = drawn_counts(0.04, 1.0, 600);
        let estimated = estimate_heterogeneity(&points, &simulator);
        assert!(
            (estimated.relative_share - 0.04).abs() < 3.0 * estimated.relative_uncertainty,
            "{estimated:?}"
        );
        assert!(estimated.relative_uncertainty < 0.01, "{estimated:?}");
        assert!(!estimated.significant_bias, "{estimated:?}");
        let lines_spectral = simulator.lines_spectral();
        let ratio = |v: f64| {
            let expected_values: f64 = points
                .iter()
                .map(|p| p.hits_per_flux * line_flux(&lines_spectral, p.mass_g_per_cm2, 2.3, v).0)
                .sum();
            points.iter().map(|p| p.hits).sum::<f64>() / expected_values
        };
        assert!(ratio(0.0) > 1.05, "{}", ratio(0.0));
        let v = estimated.relative_share.powi(2);
        assert!((ratio(v) - 1.0).abs() < 0.01, "{} {estimated:?}", ratio(v));
        assert!(
            estimated.without_correction.log_bias > 0.05,
            "{estimated:?}"
        );
        assert!(estimated.error_est.declarable() && !estimated.without_correction.declarable());
        assert!(estimated.error_est.overdispersion < estimated.without_correction.overdispersion);
        assert!(
            !estimated.at_limit && estimated.applicable && estimated.converges,
            "{estimated:?}"
        );
        assert!(estimated.out_of_domain_share < 0.01, "{estimated:?}");
    }

    #[test]
    fn pure_bias_is_not_taken_for_heterogeneity() {
        let (points, simulator) = drawn_counts(0.0, 1.10, 400);
        let estimated = estimate_heterogeneity(&points, &simulator);
        assert!(estimated.significant_bias, "{estimated:?}");
        assert!(
            (estimated.constant_bias - 1.10_f64.ln()).abs() < 3.0 * estimated.bias_uncertainty,
            "{estimated:?}"
        );
        assert!(
            estimated.relative_share < 0.01
                || estimated.relative_share < 3.0 * estimated.relative_uncertainty,
            "{estimated:?}"
        );
        assert!(
            !estimated.error_est.declarable(),
            "the bias stays visible: {estimated:?}"
        );
    }

    #[test]
    fn out_of_domain_heterogeneity_is_not_applied() {
        let (points, simulator) = drawn_counts(0.15, 1.0, 200);
        let estimated = estimate_heterogeneity(&points, &simulator);
        assert!(estimated.out_of_domain_share > 0.05, "{estimated:?}");
        assert!(
            !estimated.applicable && estimated.applied() == 0.0,
            "{estimated:?}"
        );
        assert_eq!(estimated.error_est, estimated.without_correction);
    }

    #[test]
    fn uniform_mass_gives_zero_heterogeneity() {
        let (points, simulator) = drawn_counts(0.0, 1.0, 300);
        let estimated = estimate_heterogeneity(&points, &simulator);
        assert!(estimated.relative_share < 0.01, "{estimated:?}");
        assert!(estimate_heterogeneity(&[], &simulator).relative_share == 0.0);
    }

    #[test]
    fn bias_enters_phi_and_makes_it_undeclarable() {
        let pairs: Vec<(f64, f64)> = (0..1_000).map(|_| (1_280.0, 1_000.0)).collect();
        let error_est = estimate_counting_error(&pairs);
        assert!(
            error_est.overdispersion > 0.07,
            "{}",
            error_est.overdispersion
        );
        assert!((error_est.log_bias - 1.28_f64.ln()).abs() < 1e-12);
        assert!(!error_est.declarable());
    }

    #[test]
    fn zero_predicted_point_that_counts_makes_phi_undeclarable() {
        let mut pairs: Vec<(f64, f64)> = (0..100).map(|_| (1_000.0, 1_000.0)).collect();
        pairs.push((12.0, 0.0));
        let error_est = estimate_counting_error(&pairs);
        assert_eq!(error_est.zero_predictions, 1);
        assert!(!error_est.declarable());
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn overdispersion_estimated_on_one_bench_corrects_another() {
        let bench = |seed: u64| {
            let settings = BenchSettings::de_reference(20, seed, table());
            (generate_bench(&settings).unwrap(), settings)
        };
        let (learned, settings) = bench(2077);
        let (tested, _) = bench(2078);
        let model = settings.model().unwrap();
        let error_est = measure_counting_error(&learned, &model, SensorPhysics::Muons);
        let phi = error_est.overdispersion;
        assert!(error_est.declarable(), "{error_est:?}");
        let elsewhere = measure_counting_error(&tested, &model, SensorPhysics::Muons);
        assert!(
            (elsewhere.overdispersion / phi - 1.0).abs() < 0.4,
            "{phi:.3e} versus {:.3e}",
            elsewhere.overdispersion
        );
        let corrected = settings.model().unwrap().with_budget(overdispersed_budget(
            model.budget(),
            phi,
            f64::NAN,
        ));
        let before = measure_dispersion(&tested, &model);
        let after = measure_dispersion(&tested, &corrected);
        let muons = |d: &[Dispersion]| factor_of(d, SensorPhysics::Muons);
        assert!((muons(&after) - 1.0).abs() < 0.25, "{}", muons(&after));
        assert!(muons(&before) > 1.5);
        for physics in [
            SensorPhysics::RadarReflection,
            SensorPhysics::RadarTransmission,
        ] {
            assert_eq!(factor_of(&before, physics), factor_of(&after, physics));
        }
    }

    #[test]
    fn robust_factor_ignores_spikes_but_not_quadratic() {
        let mut rng = base::rng::Generator::from_seed(2077);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        let mut residuals: Vec<f64> = (0..1_000).map(|_| 0.3 * gauss()).collect();
        residuals.extend([12.0; 10]);
        let robust = robust_factor(&[residuals.clone()]);
        let quadratic =
            (residuals.iter().map(|z| z * z).sum::<f64>() / residuals.len() as f64).sqrt();
        assert!((robust - 0.3).abs() < 0.03, "{robust}");
        assert!(quadratic > 1.2, "{quadratic}");
    }

    #[test]
    fn fitted_mixture_recovers_core_share_and_width() {
        let mut rng = base::rng::Generator::from_seed(11);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        let residuals: Vec<f64> = (0..20_000)
            .map(|rank| {
                let s = if rank % 25 == 0 { 0.25 * 50.0 } else { 0.25 };
                s * gauss()
            })
            .collect();
        let fitted = fit_the_mixture(&[residuals]);
        assert!((fitted.scale - 0.25).abs() < 0.01, "{fitted:?}");
        assert!((fitted.share - 0.04).abs() < 0.005, "{fitted:?}");
        assert!((fitted.factor - 50.0).abs() < 4.0, "{fitted:?}");
    }

    #[test]
    fn core_share_rejects_spikes() {
        let mut rng = base::rng::Generator::from_seed(7);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        let measurements: Vec<Vec<f64>> = (0..300)
            .map(|rank| {
                let common = 0.9_f64.sqrt() * gauss();
                let mut residuals: Vec<f64> =
                    (0..24).map(|_| common + 0.1_f64.sqrt() * gauss()).collect();
                if rank % 10 == 0 {
                    residuals[5] = 12.0;
                }
                residuals
            })
            .collect();
        let core = core_common_share(&measurements);
        assert!((core - 0.9).abs() < 0.06, "{core}");
        let digests: Vec<MeasurementDigest> = measurements
            .iter()
            .map(|r| MeasurementDigest {
                traces: r.len(),
                sum: r.iter().sum(),
                sum_of_squares: r.iter().map(|z| z * z).sum(),
            })
            .collect();
        assert!(estimate_common_share(&digests) < 0.75);
    }

    #[test]
    fn fully_shifted_measurement_cannot_separate_the_share() {
        let mut rng = base::rng::Generator::from_seed(11);
        let mut gauss = move || {
            let (u, v) = (rng.float().max(1e-300), rng.float());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        let measurements: Vec<Vec<f64>> = (0..300)
            .map(|rank| {
                let offset = if rank % 100 == 0 { 40.0 } else { 0.0 };
                (0..24).map(|_| offset + gauss()).collect()
            })
            .collect();
        let core = core_common_share(&measurements);
        assert!(core < 0.05, "{core}");
    }

    #[test]
    fn dispersion_is_measured_without_chain() {
        let settings = BenchSettings::de_reference(4, 2077, table());
        let bench = generate_bench(&settings).unwrap();
        let dispersions = measure_dispersion(&bench, &settings.model().unwrap());
        assert!(!dispersions.is_empty());
        for dispersion in &dispersions {
            assert!(dispersion.points > 0);
            assert!(dispersion.chi2_per_point.is_finite());
            assert!(dispersion.factor() > 0.0);
        }
        let factor = radar_factor(&dispersions);
        assert!(factor > 0.1 && factor < 10.0, "{factor}");
        assert!(dispersion_report(&dispersions).contains("factor"));
    }

    #[test]
    fn each_sensor_is_corrected_by_its_own_factor() {
        let budget = Budget::de_reference();
        let dispersions = vec![
            Dispersion {
                sensor: SensorPhysics::RadarReflection.label().to_string(),
                points: 100,
                chi2_per_point: 4.0,
            },
            Dispersion {
                sensor: SensorPhysics::RadarTransmission.label().to_string(),
                points: 100,
                chi2_per_point: 0.25,
            },
        ];
        let corrected = corrected_budget(budget, &dispersions);
        assert!((corrected.reflection.relative - 2.0 * budget.reflection.relative).abs() < 1e-12);
        assert!(
            (corrected.transmission.relative - 0.5 * budget.transmission.relative).abs() < 1e-12
        );
        assert_eq!(corrected_budget(budget, &[]), budget);
    }

    #[test]
    fn reliability_curve_rises_with_level() {
        let settings = BenchSettings::de_reference(6, 2077, table());
        let bench = generate_bench(&settings).unwrap();
        let reliability = measure_reliability(
            &bench,
            &settings.model().unwrap(),
            &Bounds::de_reference(),
            &McmcSettings::fast_ones(3),
            &reference_levels(),
        )
        .unwrap();
        assert_eq!(reliability.points.len(), 9);
        assert!(reliability.scenes >= 1);
        for pair in reliability.points.windows(2) {
            assert!(pair[1].depth_coverage >= pair[0].depth_coverage);
            assert!(pair[1].position_coverage >= pair[0].position_coverage);
        }
        assert!(reliability.max_gap() >= 0.0 && reliability.max_gap() <= 1.0);
        assert!(reliability.pit_mean >= 0.0 && reliability.pit_mean <= 1.0);
        assert!(reliability.ratio().contains("Maximum gap"));
    }

    #[test]
    fn gaussian_bench_only_changes_the_law() {
        let settings = BenchSettings::de_reference(2, 2077, table());
        let bench = generate_bench(&settings).unwrap();
        let gaussian = gaussian_bench(&bench);
        assert_eq!(bench.len(), gaussian.len());
        for (before, after) in bench.iter().zip(gaussian.iter()) {
            assert_eq!(before.truth, after.truth);
            for (before, after) in before
                .measurements
                .every()
                .iter()
                .zip(after.measurements.every())
            {
                assert_eq!(before.data.values, after.data.values);
                assert_eq!(before.noise.std_dev, after.noise.std_dev);
                if matches!(before.noise.law, NoiseModel::Mixture | NoiseModel::Student) {
                    assert_eq!(after.noise.law, NoiseModel::Gauss);
                } else {
                    assert_eq!(before.noise.law, after.noise.law);
                }
            }
        }
    }

    #[test]
    fn point_uncertainty_decreases_with_scene_count() {
        let point = ReliabilityPoint {
            level: 0.9,
            depth_coverage: 0.85,
            position_coverage: 0.9,
        };
        assert!((point.uncertainty(27) - 0.0577).abs() < 1e-3);
        assert!((point.uncertainty(1000) - 0.0095).abs() < 1e-3);
        assert!(point.gap_in_sigmas(27).abs() < 1.0);
        assert!(point.gap_in_sigmas(1000).abs() > 3.0);
        assert!(point.uncertainty(0).is_nan());
    }

    #[test]
    fn bench_without_radar_cannot_be_calibrated() {
        let settings = BenchSettings::de_reference(2, 2077, table());
        let mut bench = generate_bench(&settings).unwrap();
        for case in &mut bench {
            case.measurements.radar_reflection = None;
        }
        let error_est = measure_reliability(
            &bench,
            &settings.model().unwrap(),
            &Bounds::de_reference(),
            &McmcSettings::fast_ones(3),
            &reference_levels(),
        )
        .unwrap_err();
        assert!(
            error_est.to_string().contains("nothing to calibrate"),
            "{error_est}"
        );
    }
}
