use crate::error::{check_strictly_positive, GprError};
use crate::measurement::{Measurement, Noise, NoiseModel};
use crate::simulator::Prediction;

pub fn log_gamma(x: f64) -> f64 {
    #[allow(clippy::excessive_precision)]
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    let z = x - 1.0;
    let mut sum = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        sum += coefficient / (z + index as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

pub trait Likelihood {
    fn law(&self) -> NoiseModel;

    fn log_likelihood(
        &self,
        measurement: &Measurement,
        prediction: &Prediction,
    ) -> Result<f64, GprError>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct NoiseLikelihood {
    pub noise: Noise,
}

impl NoiseLikelihood {
    pub fn from_noise(noise: Noise) -> Result<Self, GprError> {
        noise.check()?;
        Ok(NoiseLikelihood { noise })
    }

    pub fn residual_log_likelihood(&self, residual: f64) -> f64 {
        let sigma = self.noise.effective_std_dev();
        match self.noise.law {
            NoiseModel::Poisson => f64::NAN,
            NoiseModel::Gauss => {
                -0.5 * (2.0 * std::f64::consts::PI).ln()
                    - sigma.ln()
                    - residual * residual / (2.0 * sigma * sigma)
            }
            NoiseModel::Mixture => {
                let share = self.noise.outlier_share;
                let factor = self.noise.outlier_factor.max(1.0);
                let density = |width: f64| {
                    let reduced = residual / width;
                    (-0.5 * reduced * reduced).exp() / (width * (2.0 * std::f64::consts::PI).sqrt())
                };
                ((1.0 - share) * density(sigma) + share * density(factor * sigma)).ln()
            }
            NoiseModel::Student => {
                let nu = self.noise.degrees_of_freedom;
                log_gamma((nu + 1.0) / 2.0)
                    - log_gamma(nu / 2.0)
                    - 0.5 * (nu * std::f64::consts::PI).ln()
                    - sigma.ln()
                    - (nu + 1.0) / 2.0 * (1.0 + residual * residual / (nu * sigma * sigma)).ln()
            }
        }
    }

    pub fn point_log_likelihood(&self, observed: f64, predicted: f64) -> f64 {
        match self.noise.law {
            NoiseModel::Poisson => {
                let duration = self.noise.counting_factor;
                let counts = (observed * duration).max(0.0).round();
                let expectation = predicted * duration;
                if expectation <= 0.0 {
                    return if counts == 0.0 {
                        0.0
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                let phi = self.noise.overdispersion;
                if phi < 1e-8 {
                    return counts * expectation.ln() - expectation - log_gamma(counts + 1.0);
                }
                let size = 1.0 / phi;
                log_gamma(counts + size)
                    - log_gamma(size)
                    - log_gamma(counts + 1.0)
                    - size * (expectation / size).ln_1p()
                    + counts * (expectation.ln() - (size + expectation).ln())
            }
            _ => self.residual_log_likelihood(observed - predicted),
        }
    }
}

impl Likelihood for NoiseLikelihood {
    fn law(&self) -> NoiseModel {
        self.noise.law
    }

    fn log_likelihood(
        &self,
        measurement: &Measurement,
        prediction: &Prediction,
    ) -> Result<f64, GprError> {
        if measurement.data.shape != prediction.shape {
            return Err(GprError::InconsistentShape {
                shape: prediction.shape.clone(),
                values: measurement.data.values.len(),
            });
        }
        if measurement.data.unit != prediction.unit {
            return Err(GprError::MalformedFile(format!(
                "different units: measurement in \"{}\", prediction in \"{}\"",
                measurement.data.unit, prediction.unit
            )));
        }
        check_strictly_positive("std_dev", self.noise.std_dev)?;

        let mut total = 0.0;
        for (observed, predicted) in measurement.data.values.iter().zip(prediction.values.iter()) {
            total += self.point_log_likelihood(*observed, *predicted);
        }
        Ok(total)
    }
}

pub fn fuse(log_likelihoods: &[f64]) -> f64 {
    log_likelihoods.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{Exposure, Frame, Point3};
    use crate::measurement::{Axis, Data, Sensor};
    use crate::simulator::Fidelity;
    use crate::traceability::Origin;

    const TOLERANCE: f64 = 1e-9;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    fn measurement_and_prediction(
        observed: Vec<f64>,
        predicted: Vec<f64>,
    ) -> (Measurement, Prediction) {
        let count = observed.len();
        let measurement = Measurement::new(
            "test",
            Sensor::radar_reflection(400e6),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::origin())],
            vec![Exposure::from_position(Point3::new(0.2, 0.0, 0.0))],
            Axis::regular_time(count, 1e-10).unwrap(),
            Data::new(1, count, "V", observed, Origin::Simulation).unwrap(),
            Noise::gaussian(1.0).unwrap(),
        )
        .unwrap();
        let prediction =
            Prediction::new(vec![1, count], "V", predicted, Fidelity::Analytic).unwrap();
        (measurement, prediction)
    }

    #[test]
    fn log_gamma_on_known_values() {
        assert!(log_gamma(1.0).abs() < 1e-12);
        assert!(log_gamma(2.0).abs() < 1e-12);
        assert!(close(log_gamma(0.5), 0.572_364_942_924_700_1));
        assert!(close(log_gamma(5.0), 24.0_f64.ln()));
        assert!(close(log_gamma(10.0), 362_880.0_f64.ln()));
    }

    #[test]
    fn log_gamma_rejects_impossible_arguments() {
        assert!(log_gamma(0.0).is_nan());
        assert!(log_gamma(-1.0).is_nan());
    }

    #[test]
    fn gauss_with_zero_residual_equals_normalization_constant() {
        let likelihood = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        assert!(close(
            likelihood.residual_log_likelihood(0.0),
            -0.918_938_533_204_672_7
        ));
    }

    #[test]
    fn gauss_decays_as_squared_residual() {
        let likelihood = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        let a = likelihood.residual_log_likelihood(0.0);
        let b = likelihood.residual_log_likelihood(1.0);
        let c = likelihood.residual_log_likelihood(2.0);
        assert!(close(a - b, 0.5));
        assert!(close(a - c, 2.0));
    }

    #[test]
    fn student_with_zero_residual_equals_its_constant() {
        let likelihood = NoiseLikelihood::from_noise(Noise::robust(1.0).unwrap()).unwrap();
        assert!(close(
            likelihood.residual_log_likelihood(0.0),
            -0.980_829_253_011_726_3
        ));
    }

    #[test]
    fn student_resists_an_outlier_better_than_gauss() {
        let gauss = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        let student = NoiseLikelihood::from_noise(Noise::robust(1.0).unwrap()).unwrap();

        let gauss_penalty =
            gauss.residual_log_likelihood(0.0) - gauss.residual_log_likelihood(10.0);
        let student_penalty =
            student.residual_log_likelihood(0.0) - student.residual_log_likelihood(10.0);

        assert!(close(gauss_penalty, 50.0));
        assert!(student_penalty < 10.0, "{student_penalty}");
        assert!(student_penalty < gauss_penalty / 5.0);
    }

    #[test]
    fn perfect_prediction_gives_max_likelihood() {
        let (measurement, prediction) =
            measurement_and_prediction(vec![0.0, 1.0, -0.5], vec![0.0, 1.0, -0.5]);
        let likelihood = NoiseLikelihood::from_noise(measurement.noise.clone()).unwrap();
        let obtained = likelihood
            .log_likelihood(&measurement, &prediction)
            .unwrap();
        assert!(close(obtained, 3.0 * -0.918_938_533_204_672_7));
    }

    #[test]
    fn wrong_prediction_scores_less_than_right_one() {
        let (measurement, good_one) =
            measurement_and_prediction(vec![0.0, 1.0, -0.5], vec![0.0, 1.0, -0.5]);
        let bad_one =
            Prediction::new(vec![1, 3], "V", vec![2.0, -3.0, 4.0], Fidelity::Analytic).unwrap();
        let likelihood = NoiseLikelihood::from_noise(measurement.noise.clone()).unwrap();
        let with_good = likelihood.log_likelihood(&measurement, &good_one).unwrap();
        let with_bad = likelihood.log_likelihood(&measurement, &bad_one).unwrap();
        assert!(with_good > with_bad);
    }

    #[test]
    fn prediction_of_different_shape_is_rejected() {
        let (measurement, _) =
            measurement_and_prediction(vec![0.0, 1.0, -0.5], vec![0.0, 1.0, -0.5]);
        let prediction =
            Prediction::new(vec![1, 2], "V", vec![0.0, 1.0], Fidelity::Analytic).unwrap();
        let likelihood = NoiseLikelihood::from_noise(measurement.noise.clone()).unwrap();
        assert!(likelihood
            .log_likelihood(&measurement, &prediction)
            .is_err());
    }

    #[test]
    fn prediction_in_another_unit_is_rejected() {
        let (measurement, _) = measurement_and_prediction(vec![0.0, 1.0], vec![0.0, 1.0]);
        let prediction =
            Prediction::new(vec![1, 2], "counts", vec![0.0, 1.0], Fidelity::Analytic).unwrap();
        let likelihood = NoiseLikelihood::from_noise(measurement.noise.clone()).unwrap();
        assert!(likelihood
            .log_likelihood(&measurement, &prediction)
            .is_err());
    }

    #[test]
    fn law_is_stated() {
        let gauss = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        let student = NoiseLikelihood::from_noise(Noise::robust(1.0).unwrap()).unwrap();
        assert_eq!(gauss.law(), NoiseModel::Gauss);
        assert_eq!(student.law(), NoiseModel::Student);
    }

    #[test]
    fn without_systematic_nothing_changes() {
        let likelihood = NoiseLikelihood::from_noise(Noise::gaussian(2.0).unwrap()).unwrap();
        let expected = -0.5 * (2.0 * std::f64::consts::PI).ln() - 2.0_f64.ln() - 1.0 / 8.0;
        assert!(close(likelihood.residual_log_likelihood(1.0), expected));
    }

    #[test]
    fn declared_systematic_widens_likelihood() {
        let tight = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        let wide = NoiseLikelihood::from_noise(Noise {
            systematic_variance: 24.0,
            ..Noise::gaussian(1.0).unwrap()
        })
        .unwrap();
        let tight_penalty = tight.residual_log_likelihood(0.0) - tight.residual_log_likelihood(5.0);
        let wide_penalty = wide.residual_log_likelihood(0.0) - wide.residual_log_likelihood(5.0);
        assert!(wide_penalty < tight_penalty);
        assert!(close(wide_penalty, 0.5));
    }

    #[test]
    fn mixture_without_outlier_share_equals_gaussian() {
        let gauss = NoiseLikelihood::from_noise(Noise::gaussian(2.0).unwrap()).unwrap();
        let mixture = NoiseLikelihood::from_noise(Noise::mixture(2.0, 0.0, 20.0).unwrap()).unwrap();
        for residual in [0.0, 1.0, -3.0, 7.0] {
            assert!(close(
                mixture.residual_log_likelihood(residual),
                gauss.residual_log_likelihood(residual)
            ));
        }
    }

    #[test]
    fn mixture_tolerates_an_extreme_outlier() {
        let gauss = NoiseLikelihood::from_noise(Noise::gaussian(1.0).unwrap()).unwrap();
        let mixture =
            NoiseLikelihood::from_noise(Noise::mixture(1.0, 0.02, 20.0).unwrap()).unwrap();
        assert!(gauss.residual_log_likelihood(20.0) < -190.0);
        assert!(mixture.residual_log_likelihood(20.0) > -10.0);
        let gap = (mixture.residual_log_likelihood(0.0) - gauss.residual_log_likelihood(0.0)).abs();
        assert!(gap < 0.03, "{gap}");
    }

    #[test]
    fn absurd_mixture_is_rejected() {
        assert!(Noise::mixture(1.0, 0.02, 0.5).is_err());
        assert!(Noise::mixture(1.0, 1.5, 20.0).is_err());
    }

    #[test]
    fn poisson_equals_textbook_formula() {
        let likelihood = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        let expected = 3.0 * 2.5_f64.ln() - 2.5 - 6.0_f64.ln();
        assert!(close(likelihood.point_log_likelihood(3.0, 2.5), expected));
    }

    #[test]
    fn poisson_is_maximal_when_predicted_equals_observed() {
        let likelihood = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        let correct = likelihood.point_log_likelihood(10.0, 10.0);
        for wrong_count in [5.0, 8.0, 12.0, 20.0] {
            assert!(likelihood.point_log_likelihood(10.0, wrong_count) < correct);
        }
    }

    #[test]
    fn poisson_accounts_for_integration_time() {
        let short = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        let long = NoiseLikelihood::from_noise(Noise::poisson(10.0).unwrap()).unwrap();
        let short_penalty =
            short.point_log_likelihood(10.0, 10.0) - short.point_log_likelihood(10.0, 13.0);
        let long_penalty =
            long.point_log_likelihood(10.0, 10.0) - long.point_log_likelihood(10.0, 13.0);
        assert!(long_penalty > short_penalty);
    }

    fn negative_binomial(phi: f64) -> NoiseLikelihood {
        NoiseLikelihood::from_noise(Noise {
            overdispersion: phi,
            ..Noise::poisson(1.0).unwrap()
        })
        .unwrap()
    }

    #[test]
    fn negative_binomial_sums_to_one_with_stated_variance() {
        let (lambda, phi) = (40.0, 0.05);
        let law = negative_binomial(phi);
        let (mut total, mut average, mut squares) = (0.0, 0.0, 0.0);
        for k in 0..2_000 {
            let p = law.point_log_likelihood(k as f64, lambda).exp();
            total += p;
            average += p * k as f64;
            squares += p * (k * k) as f64;
        }
        assert!(close(total, 1.0));
        assert!((average - lambda).abs() < 1e-8);
        assert!((squares - average * average - 120.0).abs() < 1e-6);
    }

    #[test]
    fn tiny_overdispersion_gives_poisson() {
        let poisson = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        let phi = 1e-6;
        let almost = negative_binomial(phi);
        for k in [0.0, 3.0, 25.0, 40.0] {
            let gap = almost.point_log_likelihood(k, 20.0) - poisson.point_log_likelihood(k, 20.0);
            let first_order = phi / 2.0 * ((k - 20.0) * (k - 20.0) - k);
            assert!((gap - first_order).abs() < 1e-8, "k = {k}: {gap:e}");
        }
    }

    #[test]
    fn overdispersion_softens_large_gap_penalty() {
        let poisson = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        let wide = negative_binomial(0.01);
        let penalty = |law: &NoiseLikelihood| {
            law.point_log_likelihood(10_000.0, 10_000.0)
                - law.point_log_likelihood(10_500.0, 10_000.0)
        };
        assert!(penalty(&wide) < penalty(&poisson) / 10.0);
    }

    #[test]
    fn negative_overdispersion_is_rejected() {
        assert!(NoiseLikelihood::from_noise(Noise {
            overdispersion: -0.1,
            ..Noise::poisson(1.0).unwrap()
        })
        .is_err());
    }

    #[test]
    fn poisson_rejects_zero_prediction_when_something_was_counted() {
        let likelihood = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        assert_eq!(likelihood.point_log_likelihood(0.0, 0.0), 0.0);
        assert!(likelihood.point_log_likelihood(3.0, 0.0).is_infinite());
    }

    #[test]
    fn poisson_is_not_read_from_a_residual() {
        let likelihood = NoiseLikelihood::from_noise(Noise::poisson(1.0).unwrap()).unwrap();
        assert!(likelihood.residual_log_likelihood(1.0).is_nan());
    }

    #[test]
    fn fuse_adds_logarithms() {
        assert!(close(fuse(&[-1.0, -2.0, -3.0]), -6.0));
        assert!(close(fuse(&[]), 0.0));
    }

    #[test]
    fn fusing_two_sensors_constrains_more_than_one() {
        let radar = -10.0;
        let croque_monsieur_agreeing = -10.0;
        let croque_monsieur_disagreeing = -200.0;
        let agreement = fuse(&[radar, croque_monsieur_agreeing]);
        let disagreement = fuse(&[radar, croque_monsieur_disagreeing]);
        assert!(agreement > disagreement);
    }
}
