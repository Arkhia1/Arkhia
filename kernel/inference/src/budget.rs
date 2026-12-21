use base::measurement::{Noise, SensorPhysics};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Terms {
    pub constant: f64,
    pub relative: f64,
    pub common_share: f64,
}

impl Terms {
    pub fn zeros() -> Self {
        Terms {
            constant: 0.0,
            relative: 0.0,
            common_share: 0.0,
        }
    }

    pub fn multiplied(&self, factor: f64) -> Self {
        Terms {
            constant: self.constant * factor,
            relative: self.relative * factor,
            common_share: self.common_share,
        }
    }

    pub fn variance(&self, predicted: f64) -> f64 {
        let relative = self.relative * predicted.abs();
        self.constant * self.constant + relative * relative
    }

    pub fn independent_variance(&self, predicted: f64) -> f64 {
        self.variance(predicted) * (1.0 - self.common_share.clamp(0.0, 1.0))
    }

    pub fn common_variance(&self, predicted: f64) -> f64 {
        self.variance(predicted) * self.common_share.clamp(0.0, 1.0)
    }

    pub fn are_declared(&self) -> bool {
        self.constant > 0.0 || self.relative > 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Overdispersions {
    pub muons: f64,
    pub xrays: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outliers {
    pub share: f64,
    pub factor: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budget {
    pub reflection: Terms,
    pub transmission: Terms,
    pub counting: Overdispersions,
    pub xray_heterogeneity: f64,
    pub reflection_outliers: Option<Outliers>,
    pub transmission_outliers: Option<Outliers>,
    pub prior_common_share: f64,
}

impl Budget {
    pub fn de_reference() -> Self {
        let terms = Terms {
            constant: 0.2e-9,
            relative: 0.12,
            common_share: 0.67,
        };
        Budget {
            reflection: terms,
            transmission: terms,
            counting: Overdispersions::default(),
            xray_heterogeneity: 0.0,
            reflection_outliers: None,
            transmission_outliers: None,
            prior_common_share: 1.0,
        }
    }

    pub fn zero() -> Self {
        Budget {
            reflection: Terms::zeros(),
            transmission: Terms::zeros(),
            counting: Overdispersions::default(),
            xray_heterogeneity: 0.0,
            reflection_outliers: None,
            transmission_outliers: None,
            prior_common_share: 1.0,
        }
    }

    pub fn with_common_shares(self, reflection: f64, transmission: f64) -> Self {
        Budget {
            reflection: Terms {
                common_share: reflection,
                ..self.reflection
            },
            transmission: Terms {
                common_share: transmission,
                ..self.transmission
            },
            ..self
        }
    }

    pub fn is_declared(&self) -> bool {
        self.reflection.are_declared() || self.transmission.are_declared()
    }

    pub fn terms(&self, physics: SensorPhysics) -> Option<Terms> {
        match physics {
            SensorPhysics::RadarReflection => Some(self.reflection),
            SensorPhysics::RadarTransmission => Some(self.transmission),
            _ => None,
        }
    }

    pub fn inflate(&self, noise: &Noise, physics: SensorPhysics, predicted: f64) -> Noise {
        match self.terms(physics) {
            Some(terms) => self.with_outliers(
                Noise {
                    systematic_variance: noise.systematic_variance + terms.variance(predicted),
                    ..noise.clone()
                },
                physics,
            ),
            None => self.overdisperse(noise, physics),
        }
    }

    pub fn overdispersion(&self, physics: SensorPhysics) -> f64 {
        match physics {
            SensorPhysics::Muons => self.counting.muons,
            SensorPhysics::XRays => self.counting.xrays,
            _ => 0.0,
        }
    }

    fn overdisperse(&self, noise: &Noise, physics: SensorPhysics) -> Noise {
        if noise.law != base::measurement::NoiseModel::Poisson {
            return noise.clone();
        }
        Noise {
            overdispersion: noise.overdispersion + self.overdispersion(physics),
            ..noise.clone()
        }
    }

    pub fn inflate_independent(
        &self,
        noise: &Noise,
        physics: SensorPhysics,
        predicted: f64,
    ) -> Noise {
        match self.terms(physics) {
            Some(terms) => self.with_outliers(
                Noise {
                    systematic_variance: noise.systematic_variance
                        + terms.independent_variance(predicted),
                    ..noise.clone()
                },
                physics,
            ),
            None => self.overdisperse(noise, physics),
        }
    }

    fn with_outliers(&self, noise: Noise, physics: SensorPhysics) -> Noise {
        let outliers = match physics {
            SensorPhysics::RadarReflection => self.reflection_outliers,
            SensorPhysics::RadarTransmission => self.transmission_outliers,
            _ => None,
        };
        match outliers {
            Some(outliers) if noise.law == base::measurement::NoiseModel::Mixture => Noise {
                outlier_share: outliers.share,
                outlier_factor: outliers.factor,
                ..noise
            },
            _ => noise,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_physics_has_its_own_terms() {
        let spike = Noise::robust(0.2e-9).unwrap();
        let budget = Budget {
            reflection: Terms {
                constant: 0.2e-9,
                relative: 0.20,
                common_share: 0.0,
            },
            transmission: Terms {
                constant: 0.2e-9,
                relative: 0.02,
                common_share: 0.0,
            },
            ..Budget::zero()
        };
        let reflection = budget
            .inflate(&spike, SensorPhysics::RadarReflection, 50e-9)
            .effective_std_dev();
        let transmission = budget
            .inflate(&spike, SensorPhysics::RadarTransmission, 50e-9)
            .effective_std_dev();
        assert!(
            reflection > 5.0 * transmission,
            "{reflection} and {transmission}"
        );
        assert!(budget.terms(SensorPhysics::Muons).is_none());
    }

    #[test]
    fn measured_outliers_replace_mixture_ones_and_nothing_else() {
        let budget = Budget {
            reflection_outliers: Some(Outliers {
                share: 0.04,
                factor: 50.0,
            }),
            ..Budget::de_reference()
        };
        let mixture = Noise::mixture(0.2e-9, 0.02, 20.0).unwrap();
        let inflated = budget.inflate(&mixture, SensorPhysics::RadarReflection, 50e-9);
        assert_eq!(
            (inflated.outlier_share, inflated.outlier_factor),
            (0.04, 50.0)
        );
        let other = budget.inflate(&mixture, SensorPhysics::RadarTransmission, 50e-9);
        assert_eq!((other.outlier_share, other.outlier_factor), (0.02, 20.0));
        let gauss = Noise::gaussian(0.2e-9).unwrap();
        assert_eq!(
            budget
                .inflate_independent(&gauss, SensorPhysics::RadarReflection, 50e-9)
                .outlier_share,
            0.0
        );
    }

    #[test]
    fn overdispersion_only_affects_counting_sensor() {
        let budget = Budget {
            counting: Overdispersions {
                muons: 4e-4,
                xrays: 0.0,
            },
            ..Budget::de_reference()
        };
        let counting = Noise::poisson(432.0).unwrap();
        assert_eq!(
            budget
                .inflate_independent(&counting, SensorPhysics::Muons, 60.0)
                .overdispersion,
            4e-4
        );
        assert_eq!(
            budget
                .inflate(&counting, SensorPhysics::XRays, 60.0)
                .overdispersion,
            0.0
        );
        let spike = Noise::robust(0.2e-9).unwrap();
        assert_eq!(
            budget
                .inflate(&spike, SensorPhysics::RadarReflection, 50e-9)
                .overdispersion,
            0.0
        );
    }

    #[test]
    fn multiplied_terms_grow_on_both_sides() {
        let terms = Terms {
            constant: 1.0,
            relative: 0.1,
            common_share: 0.5,
        };
        let double = terms.multiplied(2.0);
        assert_eq!(double.constant, 2.0);
        assert!((double.relative - 0.2).abs() < 1e-12);
        assert_eq!(double.common_share, 0.5);
    }

    #[test]
    fn variance_splits_between_common_and_independent() {
        let terms = Terms {
            constant: 3.0,
            relative: 0.0,
            common_share: 0.25,
        };
        let total = terms.variance(0.0);
        assert_eq!(total, 9.0);
        assert!((terms.common_variance(0.0) - 2.25).abs() < 1e-12);
        assert!((terms.independent_variance(0.0) - 6.75).abs() < 1e-12);
        assert!(
            (terms.common_variance(0.0) + terms.independent_variance(0.0) - total).abs() < 1e-12
        );
    }

    #[test]
    fn deep_echo_gets_more_model_error_than_near_echo() {
        let spike = Noise::robust(0.2e-9).unwrap();
        let budget = Budget::de_reference();
        let close = budget.inflate(&spike, SensorPhysics::RadarReflection, 28e-9);
        let deep = budget.inflate(&spike, SensorPhysics::RadarReflection, 55e-9);
        assert!((close.effective_std_dev() - 3.38e-9).abs() < 0.05e-9);
        assert!((deep.effective_std_dev() - 6.61e-9).abs() < 0.05e-9);
        assert!(deep.effective_std_dev() > close.effective_std_dev());
    }

    #[test]
    fn zero_budget_changes_nothing() {
        let spike = Noise::robust(0.2e-9).unwrap();
        assert!(!Budget::zero().is_declared());
        assert_eq!(
            Budget::zero().inflate(&spike, SensorPhysics::RadarReflection, 30e-9),
            spike
        );
    }

    #[test]
    fn counting_sensors_are_untouched() {
        let counting = Noise::poisson(60.0).unwrap();
        for physics in [SensorPhysics::XRays, SensorPhysics::Muons] {
            assert_eq!(
                Budget::de_reference().inflate(&counting, physics, 1.0),
                counting
            );
        }
    }
}
