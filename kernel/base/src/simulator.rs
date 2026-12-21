use serde::{Deserialize, Serialize};

use crate::error::GprError;
use crate::measurement::{Measurement, SensorPhysics};
use crate::scene::Scene;
use crate::traceability::Origin;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Fidelity {
    Analytic,
    Emulator,
    Reference,
}

impl Fidelity {
    pub fn level(&self) -> u8 {
        match self {
            Fidelity::Analytic => 1,
            Fidelity::Emulator => 2,
            Fidelity::Reference => 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cost {
    pub seconds: f64,
    pub memory_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Domain {
    pub min_permittivity: f64,
    pub max_permittivity: f64,
    pub max_conductivity: f64,
    pub min_frequency_hz: f64,
    pub max_frequency_hz: f64,
    pub max_depth_m: f64,
}

impl Domain {
    pub fn wide() -> Self {
        Domain {
            min_permittivity: 1.0,
            max_permittivity: 100.0,
            max_conductivity: 1.0,
            min_frequency_hz: 1e6,
            max_frequency_hz: 5e9,
            max_depth_m: 10.0,
        }
    }

    pub fn accepts_permittivity(&self, permittivity: f64) -> bool {
        (self.min_permittivity..=self.max_permittivity).contains(&permittivity)
    }

    pub fn accepts_frequency(&self, frequency_hz: f64) -> bool {
        (self.min_frequency_hz..=self.max_frequency_hz).contains(&frequency_hz)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    pub values: Vec<f64>,
    pub shape: Vec<usize>,
    pub unit: String,
    pub origin: Origin,
    pub fidelity: Fidelity,
    #[serde(default)]
    pub out_of_domain_share: f64,
}

impl Prediction {
    pub fn new(
        shape: Vec<usize>,
        unit: &str,
        values: Vec<f64>,
        fidelity: Fidelity,
    ) -> Result<Self, GprError> {
        let expected: usize = shape.iter().product();
        if shape.is_empty() || expected != values.len() {
            return Err(GprError::InconsistentShape {
                shape,
                values: values.len(),
            });
        }
        Ok(Prediction {
            values,
            shape,
            unit: unit.to_string(),
            origin: Origin::Simulation,
            fidelity,
            out_of_domain_share: 0.0,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Jacobian {
    pub parameters: Vec<String>,
    pub values: Vec<f64>,
    pub shape: Vec<usize>,
}

pub trait Simulator {
    fn name(&self) -> &str;

    fn version(&self) -> &str;

    fn supported_physics(&self) -> Vec<SensorPhysics>;

    fn fidelity(&self) -> Fidelity;

    fn validity_domain(&self) -> Domain;

    fn estimated_cost(&self, measurement: &Measurement) -> Cost;

    fn predict(&self, scene: &Scene, measurement: &Measurement) -> Result<Prediction, GprError>;

    fn derivatives(
        &self,
        _scene: &Scene,
        _measurement: &Measurement,
    ) -> Result<Option<Jacobian>, GprError> {
        Ok(None)
    }

    fn can_handle(&self, measurement: &Measurement) -> bool {
        if !self
            .supported_physics()
            .contains(&measurement.sensor.physics)
        {
            return false;
        }
        if measurement.sensor.center_frequency_hz > 0.0 {
            return self
                .validity_domain()
                .accepts_frequency(measurement.sensor.center_frequency_hz);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{Exposure, Frame, Point3};
    use crate::measurement::{Axis, Data, Noise, Sensor};

    struct ZeroSimulator;

    impl Simulator for ZeroSimulator {
        fn name(&self) -> &str {
            "zero"
        }

        fn version(&self) -> &str {
            "0.1.0"
        }

        fn supported_physics(&self) -> Vec<SensorPhysics> {
            vec![
                SensorPhysics::RadarReflection,
                SensorPhysics::RadarTransmission,
            ]
        }

        fn fidelity(&self) -> Fidelity {
            Fidelity::Analytic
        }

        fn validity_domain(&self) -> Domain {
            Domain::wide()
        }

        fn estimated_cost(&self, measurement: &Measurement) -> Cost {
            Cost {
                seconds: 1e-6 * measurement.data.values.len() as f64,
                memory_bytes: 8 * measurement.data.values.len() as u64,
            }
        }

        fn predict(
            &self,
            _scene: &Scene,
            measurement: &Measurement,
        ) -> Result<Prediction, GprError> {
            if !self.can_handle(measurement) {
                return Err(GprError::MalformedFile(
                    "measurement outside the validity domain of the simulator".to_string(),
                ));
            }
            Prediction::new(
                measurement.data.shape.clone(),
                &measurement.data.unit,
                vec![0.0; measurement.data.values.len()],
                self.fidelity(),
            )
        }
    }

    fn measurement(frequency_hz: f64, physics: SensorPhysics) -> Measurement {
        let mut sensor = Sensor::radar_reflection(frequency_hz);
        sensor.physics = physics;
        Measurement::new(
            "test",
            sensor,
            Frame::france_example(),
            vec![Exposure::from_position(Point3::origin())],
            vec![Exposure::from_position(Point3::new(0.2, 0.0, 0.0))],
            Axis::regular_time(3, 1e-10).unwrap(),
            Data::new(1, 3, "V", vec![0.0, 1.0, 0.0], Origin::Simulation).unwrap(),
            Noise::robust(0.01).unwrap(),
        )
        .unwrap()
    }

    fn scene() -> Scene {
        use crate::frames::Extent;
        use crate::petrophysics::Latents;
        use crate::scene::{Background, InspectedSurface, Layer};
        Scene::new(
            "test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -2.0), Point3::new(5.0, 5.0, 0.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "fill",
                2.0,
                Latents::wet("urban_fill", 0.3, 0.5),
            )
            .unwrap()]),
        )
        .unwrap()
    }

    #[test]
    fn fidelity_levels_are_numbered_and_ordered() {
        assert_eq!(Fidelity::Analytic.level(), 1);
        assert_eq!(Fidelity::Emulator.level(), 2);
        assert_eq!(Fidelity::Reference.level(), 3);
        assert!(Fidelity::Analytic < Fidelity::Reference);
    }

    #[test]
    fn wide_domain_accepts_usual_soils() {
        let domain = Domain::wide();
        assert!(domain.accepts_permittivity(3.0));
        assert!(domain.accepts_permittivity(80.1));
        assert!(!domain.accepts_permittivity(0.5));
        assert!(!domain.accepts_permittivity(1000.0));
    }

    #[test]
    fn wide_domain_accepts_commercial_antennas() {
        let domain = Domain::wide();
        assert!(domain.accepts_frequency(100e6));
        assert!(domain.accepts_frequency(400e6));
        assert!(domain.accepts_frequency(2.6e9));
        assert!(!domain.accepts_frequency(100.0));
    }

    #[test]
    fn prediction_is_always_marked_simulation() {
        let prediction = Prediction::new(
            vec![2, 2],
            "V",
            vec![0.0, 1.0, 2.0, 3.0],
            Fidelity::Analytic,
        )
        .unwrap();
        assert_eq!(prediction.origin, Origin::Simulation);
        assert!(!prediction.origin.is_a_measurement());
    }

    #[test]
    fn prediction_of_inconsistent_shape_is_rejected() {
        assert!(Prediction::new(vec![2, 3], "V", vec![0.0; 5], Fidelity::Analytic).is_err());
        assert!(Prediction::new(Vec::new(), "V", Vec::new(), Fidelity::Analytic).is_err());
    }

    #[test]
    fn simulator_interface_holds_up() {
        let simulator = ZeroSimulator;
        let measurement = measurement(400e6, SensorPhysics::RadarReflection);
        let prediction = simulator.predict(&scene(), &measurement).unwrap();
        assert_eq!(prediction.values.len(), 3);
        assert_eq!(prediction.fidelity, Fidelity::Analytic);
        assert_eq!(simulator.name(), "zero");
        assert!(simulator.estimated_cost(&measurement).seconds > 0.0);
    }

    #[test]
    fn simulator_rejects_unknown_physics() {
        let simulator = ZeroSimulator;
        let muon_measurement = measurement(0.0, SensorPhysics::Muons);
        assert!(!simulator.can_handle(&muon_measurement));
        assert!(simulator.predict(&scene(), &muon_measurement).is_err());
    }

    #[test]
    fn simulator_rejects_frequency_outside_its_domain() {
        let simulator = ZeroSimulator;
        let measurement_too_low = measurement(1000.0, SensorPhysics::RadarReflection);
        assert!(!simulator.can_handle(&measurement_too_low));
        assert!(simulator.predict(&scene(), &measurement_too_low).is_err());
    }

    #[test]
    fn derivatives_are_optional() {
        let simulator = ZeroSimulator;
        let outcome = simulator
            .derivatives(
                &scene(),
                &measurement(400e6, SensorPhysics::RadarReflection),
            )
            .unwrap();
        assert!(outcome.is_none());
    }
}
