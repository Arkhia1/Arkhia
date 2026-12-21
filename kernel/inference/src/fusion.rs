use base::likelihood::{fuse, NoiseLikelihood};
use base::measurement::Measurement;
use base::scene::Scene;

use crate::direct::FastModel;
use crate::objects::{Prior, State};
use crate::parameters::{Bounds, Parameters};

pub fn scene_log_likelihood(model: &FastModel, scene: &Scene, measurement: &Measurement) -> f64 {
    log_likelihood_with_budget(model, &model.budget(), scene, measurement)
}

pub fn log_likelihood_with_budget(
    model: &FastModel,
    budget: &crate::budget::Budget,
    scene: &Scene,
    measurement: &Measurement,
) -> f64 {
    let prediction = match model.predict_on(scene, measurement) {
        Ok(prediction) => prediction,
        Err(_) => return f64::NEG_INFINITY,
    };
    let pairs: Vec<(f64, f64)> = measurement
        .data
        .values
        .iter()
        .zip(prediction.values.iter())
        .map(|(observed, predicted)| (*observed, *predicted))
        .collect();
    pairs_log_likelihood(
        budget,
        &measurement.noise,
        measurement.sensor.physics,
        &pairs,
    )
}

pub fn pairs_log_likelihood(
    budget: &crate::budget::Budget,
    noise: &base::measurement::Noise,
    physics: base::measurement::SensorPhysics,
    pairs: &[(f64, f64)],
) -> f64 {
    let traces: Vec<(f64, f64, f64, NoiseLikelihood)> = pairs
        .iter()
        .map(|(observed, predicted)| {
            let shared = budget
                .terms(physics)
                .map_or(0.0, |terms| terms.common_variance(*predicted));
            let noise = budget.inflate_independent(noise, physics, *predicted);
            (
                *observed,
                *predicted,
                shared.sqrt(),
                NoiseLikelihood { noise },
            )
        })
        .collect();
    let sum_a = |u: f64| -> f64 {
        traces
            .iter()
            .map(|(observed, predicted, g, law)| {
                law.point_log_likelihood(*observed, predicted + u * g)
            })
            .sum()
    };
    if traces.iter().all(|(_, _, g, _)| *g <= 0.0) {
        return sum_a(0.0);
    }
    let (center, width) = common_error_mode(&traces);
    integrate_common_error(center, width, sum_a)
}

const QUADRATURE_POINTS: usize = 57;

fn integrate_common_error(center: f64, width: f64, log_likelihood: impl Fn(f64) -> f64) -> f64 {
    let half = (QUADRATURE_POINTS / 2) as f64;
    let step = 7.0 * width / half;
    let terms: Vec<f64> = (0..QUADRATURE_POINTS)
        .map(|k| {
            let u = center + (k as f64 - half) * step;
            log_likelihood(u) - 0.5 * u * u - 0.5 * (2.0 * std::f64::consts::PI).ln()
        })
        .collect();
    let largest = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if largest == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    largest + terms.iter().map(|t| (t - largest).exp()).sum::<f64>().ln() + step.ln()
}

fn common_error_mode(traces: &[(f64, f64, f64, NoiseLikelihood)]) -> (f64, f64) {
    use base::measurement::NoiseModel;
    let weight_of = |residual: f64, law: &NoiseLikelihood, predicted: f64| -> f64 {
        let noise = &law.noise;
        let independent = noise.std_dev_at_point(predicted).powi(2);
        if independent <= 0.0 {
            return 0.0;
        }
        let z2 = residual * residual / independent;
        let w = match noise.law {
            NoiseModel::Student => {
                (noise.degrees_of_freedom + 1.0) / (noise.degrees_of_freedom + z2)
            }
            NoiseModel::Mixture => {
                let share = noise.outlier_share;
                let factor = noise.outlier_factor.max(1.0);
                let core = (1.0 - share) * (-0.5 * z2).exp();
                let wide = share / factor * (-0.5 * z2 / (factor * factor)).exp();
                let responsibility = if core + wide > 0.0 {
                    core / (core + wide)
                } else {
                    0.0
                };
                responsibility + (1.0 - responsibility) / (factor * factor)
            }
            _ => 1.0,
        };
        w / independent
    };
    let mut u = 0.0;
    let mut information = 1.0;
    for _ in 0..100 {
        let (mut sum, mut weight) = (0.0, 1.0);
        for (observed, predicted, g, law) in traces {
            let residual = observed - predicted;
            let w = weight_of(residual - u * g, law, *predicted);
            sum += w * g * residual;
            weight += w * g * g;
        }
        let new = sum / weight;
        information = weight;
        let finished = (new - u).abs() <= 1e-10 * (1.0 + u.abs());
        u = new;
        if finished {
            break;
        }
    }
    (u, 1.0 / information.sqrt())
}

pub fn log_posterior(
    model: &FastModel,
    bounds: &Bounds,
    parameters: &Parameters,
    measurements: &[&Measurement],
) -> f64 {
    if !bounds.contains(parameters) {
        return f64::NEG_INFINITY;
    }
    let scene = match model.scene(parameters) {
        Ok(scene) => scene,
        Err(_) => return f64::NEG_INFINITY,
    };
    let budget = model.budget().with_common_shares(
        parameters.reflection_common_share,
        parameters.transmission_common_share,
    );
    let shares: Vec<f64> = measurements
        .iter()
        .map(|measurement| log_likelihood_with_budget(model, &budget, &scene, measurement))
        .collect();
    let b = budget.prior_common_share;
    let prior = if b == 1.0 {
        0.0
    } else {
        (b - 1.0)
            * ((-parameters.reflection_common_share).ln_1p()
                + (-parameters.transmission_common_share).ln_1p())
    };
    prior + fuse(&shares)
}

pub fn state_log_posterior(
    model: &FastModel,
    prior: &Prior,
    state: &State,
    measurements: &[&Measurement],
) -> f64 {
    let log_prior = prior.log_density(state);
    if log_prior == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let scene = match model.state_scene(state) {
        Ok(scene) => scene,
        Err(_) => return f64::NEG_INFINITY,
    };
    let shares: Vec<f64> = measurements
        .iter()
        .map(|measurement| scene_log_likelihood(model, &scene, measurement))
        .collect();
    log_prior + fuse(&shares)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Template;
    use crate::experiments::{case_measurements, reference_model};

    fn synthetic_measurements(share: f64) -> Vec<Vec<(f64, f64)>> {
        let mut sampler = scenes::sampler::Sampler::from_seed(2077);
        (0..300)
            .map(|_| {
                let common = share.sqrt() * scenes::noise::normal_law(&mut sampler) * 1e-9;
                (0..20)
                    .map(|_| {
                        let own =
                            (1.0 - share).sqrt() * scenes::noise::normal_law(&mut sampler) * 1e-9;
                        (50e-9 + common + own, 50e-9)
                    })
                    .collect()
            })
            .collect()
    }

    fn most_likely_share(measurements: &[Vec<(f64, f64)>]) -> f64 {
        use crate::budget::{Budget, Terms};
        use base::measurement::{Noise, SensorPhysics};
        let spike = Noise::gaussian(1e-12).unwrap();
        (0..=99)
            .map(|rank| {
                let share = rank as f64 / 100.0;
                let budget = Budget {
                    reflection: Terms {
                        constant: 1e-9,
                        relative: 0.0,
                        common_share: share,
                    },
                    ..Budget::de_reference()
                };
                let total: f64 = measurements
                    .iter()
                    .map(|pairs| {
                        pairs_log_likelihood(&budget, &spike, SensorPhysics::RadarReflection, pairs)
                    })
                    .sum();
                (share, total)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn common_share_is_read_from_data_without_truth() {
        for share in [0.0, 0.13, 0.5, 0.8] {
            let estimated = most_likely_share(&synthetic_measurements(share));
            assert!((estimated - share).abs() <= 0.06, "{share} : {estimated}");
        }
    }

    #[test]
    fn trace_likelihood_is_a_density_for_any_law_and_share() {
        use crate::budget::{Budget, Terms};
        use base::measurement::{Noise, SensorPhysics};
        let laws = [
            Noise::gaussian(0.2e-9).unwrap(),
            Noise::robust(0.2e-9).unwrap(),
            Noise::mixture(0.2e-9, 0.02, 20.0).unwrap(),
        ];
        for noise in &laws {
            for share in [0.0, 0.3, 0.9] {
                let budget = Budget {
                    reflection: Terms {
                        constant: 1e-9,
                        relative: 0.0,
                        common_share: share,
                    },
                    ..Budget::de_reference()
                };
                let step = 0.01e-9;
                let total: f64 = (-6_000..=6_000)
                    .map(|k| {
                        let observed = 50e-9 + k as f64 * step;
                        pairs_log_likelihood(
                            &budget,
                            noise,
                            SensorPhysics::RadarReflection,
                            &[(observed, 50e-9)],
                        )
                        .exp()
                            * step
                    })
                    .sum();
                assert!(
                    (total - 1.0).abs() < 0.005,
                    "{:?}, share {share}: {total}",
                    noise.law
                );
            }
        }
    }

    #[test]
    fn common_error_costs_less_when_declared_common() {
        use crate::budget::{Budget, Terms};
        use base::measurement::{Noise, SensorPhysics};
        let pairs: Vec<(f64, f64)> = (0..20).map(|_| (52e-9, 50e-9)).collect();
        let spike = Noise::mixture(0.2e-9, 0.02, 20.0).unwrap();
        let with = |share: f64| {
            let budget = Budget {
                reflection: Terms {
                    constant: 1e-9,
                    relative: 0.0,
                    common_share: share,
                },
                ..Budget::de_reference()
            };
            pairs_log_likelihood(&budget, &spike, SensorPhysics::RadarReflection, &pairs)
        };
        assert!(with(0.9) > with(0.0) + 10.0, "{} {}", with(0.9), with(0.0));
    }

    #[test]
    fn model_error_budget_softens_likelihood() {
        use crate::budget::Budget;
        let (model, measurements, truth) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let every: Vec<&Measurement> = measurements.every();
        let with = log_posterior(&model, &bounds, &truth, &every);
        let without = log_posterior(
            &reference_model(Template::de_reference()).with_budget(Budget::zero()),
            &bounds,
            &truth,
            &every,
        );
        assert!(with > without, "with {with}, without {without}");
    }

    #[test]
    fn truth_is_more_likely_than_a_random_point() {
        let (model, measurements, truth) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let every: Vec<&Measurement> = measurements.every();
        let correct = log_posterior(&model, &bounds, &truth, &every);
        let wrong_count = log_posterior(
            &model,
            &bounds,
            &Parameters::new(truth.x_m + 6.0, 2.4, 0.20, 0.18),
            &every,
        );
        assert!(correct.is_finite());
        assert!(
            correct > wrong_count,
            "right {correct}, wrong {wrong_count}"
        );
    }

    #[test]
    fn outside_bounds_density_is_zero() {
        let (model, measurements, _) = case_measurements(11);
        let value = log_posterior(
            &model,
            &Bounds::de_reference(),
            &Parameters::new(-5.0, 1.0, 0.3, 0.12),
            &measurements.every(),
        );
        assert_eq!(value, f64::NEG_INFINITY);
    }

    #[test]
    fn fusion_is_sum_of_sensors() {
        let (model, measurements, truth) = case_measurements(11);
        let bounds = Bounds::de_reference();
        let radar = measurements.radar_reflection.as_ref().unwrap();
        let croque = measurements.croque_monsieur.as_ref().unwrap();
        let sum = log_posterior(&model, &bounds, &truth, &[radar])
            + log_posterior(&model, &bounds, &truth, &[croque]);
        let fusion = log_posterior(&model, &bounds, &truth, &[radar, croque]);
        assert!((fusion - sum).abs() < 1e-9);
    }

    #[test]
    fn missing_sensor_does_not_block_fusion() {
        let (model, measurements, truth) = case_measurements(11);
        let mut three: Vec<&Measurement> = measurements.every();
        assert!(three.len() >= 2);
        three.remove(0);
        let value = log_posterior(&model, &Bounds::de_reference(), &truth, &three);
        assert!(value.is_finite(), "{value}");
        assert_eq!(
            log_posterior(&model, &Bounds::de_reference(), &truth, &[]),
            0.0
        );
    }

    #[test]
    fn unrelated_model_is_penalized() {
        let (good, measurements, truth) = case_measurements(11);
        let bad = reference_model(Template {
            fill_material: "clay".to_string(),
            ..Template::de_reference()
        });
        let bounds = Bounds::de_reference();
        let every: Vec<&Measurement> = measurements.every();
        assert!(
            log_posterior(&good, &bounds, &truth, &every)
                > log_posterior(&bad, &bounds, &truth, &every)
        );
    }

    #[test]
    fn the_beta_prior_adds_b_minus_one_times_ln_of_one_minus_f() {
        let (model, measurements, truth) = case_measurements(11);
        let point = truth.with_common_shares(0.3, 0.2);
        let bounds = Bounds::de_reference();
        let radars: Vec<&Measurement> = measurements.every();
        let uniform = log_posterior(&model, &bounds, &point, &radars);
        let budget = crate::budget::Budget {
            prior_common_share: 10.0,
            ..model.budget()
        };
        let concentrated = case_measurements(11).0.with_budget(budget);
        let gap = log_posterior(&concentrated, &bounds, &point, &radars) - uniform;
        assert!(
            (gap - 9.0 * (0.7_f64.ln() + 0.8_f64.ln())).abs() < 1e-9,
            "{gap}"
        );
    }
}
