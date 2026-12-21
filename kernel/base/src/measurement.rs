use serde::{Deserialize, Serialize};

use crate::error::{check_positive, check_strictly_positive, GprError};
use crate::frames::{Exposure, Frame};
use crate::traceability::{Origin, Traceability};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SensorPhysics {
    RadarReflection,
    RadarTransmission,
    Muons,
    XRays,
    Electric,
}

impl SensorPhysics {
    pub fn label(&self) -> &'static str {
        match self {
            SensorPhysics::RadarReflection => "reflection ground-penetrating radar",
            SensorPhysics::RadarTransmission => {
                "transmission ground-penetrating radar (croque-monsieur)"
            }
            SensorPhysics::Muons => "muons en transmission",
            SensorPhysics::XRays => "X-rays in transmission",
            SensorPhysics::Electric => "electrical method",
        }
    }

    pub fn is_transmission(&self) -> bool {
        matches!(
            self,
            SensorPhysics::RadarTransmission | SensorPhysics::Muons | SensorPhysics::XRays
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sensor {
    pub physics: SensorPhysics,
    #[serde(default)]
    pub brand: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub center_frequency_hz: f64,
    #[serde(default)]
    pub characteristic_energy_j: f64,
}

impl Sensor {
    pub fn radar_reflection(center_frequency_hz: f64) -> Self {
        Sensor {
            physics: SensorPhysics::RadarReflection,
            brand: String::new(),
            model: String::new(),
            center_frequency_hz,
            characteristic_energy_j: 0.0,
        }
    }

    pub fn radar_transmission(center_frequency_hz: f64) -> Self {
        Sensor {
            physics: SensorPhysics::RadarTransmission,
            brand: String::new(),
            model: String::new(),
            center_frequency_hz,
            characteristic_energy_j: 0.0,
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_positive("center_frequency_hz", self.center_frequency_hz)?;
        check_positive("characteristic_energy_j", self.characteristic_energy_j)?;
        let radar = matches!(
            self.physics,
            SensorPhysics::RadarReflection | SensorPhysics::RadarTransmission
        );
        if radar && self.center_frequency_hz <= 0.0 {
            return Err(GprError::out_of_domain(
                "center_frequency_hz of a radar",
                self.center_frequency_hz,
                "> 0",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AxisQuantity {
    Time,
    Energy,
    Angle,
    Frequency,
}

impl AxisQuantity {
    pub fn si_unit(&self) -> &'static str {
        match self {
            AxisQuantity::Time => "s",
            AxisQuantity::Energy => "J",
            AxisQuantity::Angle => "rad",
            AxisQuantity::Frequency => "Hz",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub quantity: AxisQuantity,
    pub values: Vec<f64>,
}

impl Axis {
    pub fn regular_time(count: usize, step_s: f64) -> Result<Self, GprError> {
        check_strictly_positive("step_s", step_s)?;
        if count == 0 {
            return Err(GprError::MalformedFile("axis without sample".to_string()));
        }
        let values = (0..count).map(|i| i as f64 * step_s).collect();
        Ok(Axis {
            quantity: AxisQuantity::Time,
            values,
        })
    }

    pub fn count(&self) -> usize {
        self.values.len()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.values.is_empty() {
            return Err(GprError::MalformedFile("axis without sample".to_string()));
        }
        for value in &self.values {
            if !value.is_finite() {
                return Err(GprError::out_of_domain("axis value", *value, "finite"));
            }
        }
        for pair in self.values.windows(2) {
            let increasing = pair[0] < pair[1];
            if !increasing {
                return Err(GprError::MalformedFile(
                    "the axis must be strictly increasing".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Data {
    pub shape: Vec<usize>,
    pub unit: String,
    pub values: Vec<f64>,
    pub origin: Origin,
}

impl Data {
    pub fn new(
        n_traces: usize,
        n_samples: usize,
        unit: &str,
        values: Vec<f64>,
        origin: Origin,
    ) -> Result<Self, GprError> {
        let data = Data {
            shape: vec![n_traces, n_samples],
            unit: unit.to_string(),
            values,
            origin,
        };
        data.check()?;
        Ok(data)
    }

    pub fn trace_count(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    pub fn sample_count(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(0)
    }

    pub fn trace(&self, index: usize) -> Option<&[f64]> {
        let width = self.sample_count();
        if index >= self.trace_count() || width == 0 {
            return None;
        }
        Some(&self.values[index * width..(index + 1) * width])
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.shape.len() != 2 {
            return Err(GprError::InconsistentShape {
                shape: self.shape.clone(),
                values: self.values.len(),
            });
        }
        let expected = self.shape[0] * self.shape[1];
        if expected != self.values.len() {
            return Err(GprError::InconsistentShape {
                shape: self.shape.clone(),
                values: self.values.len(),
            });
        }
        if self.unit.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "data without a unit cannot be used".to_string(),
            ));
        }
        for value in &self.values {
            if !value.is_finite() {
                return Err(GprError::out_of_domain("data value", *value, "finite"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NoiseModel {
    Gauss,
    Student,
    Poisson,
    Mixture,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Noise {
    pub law: NoiseModel,
    pub std_dev: f64,
    pub degrees_of_freedom: f64,
    #[serde(default)]
    pub systematic_variance: f64,
    #[serde(default)]
    pub correlation_length_m: f64,
    #[serde(default)]
    pub outlier_share: f64,
    #[serde(default)]
    pub outlier_factor: f64,
    #[serde(default)]
    pub counting_factor: f64,
    #[serde(default)]
    pub overdispersion: f64,
}

impl Noise {
    pub fn robust(std_dev: f64) -> Result<Self, GprError> {
        let noise = Noise {
            law: NoiseModel::Student,
            std_dev,
            degrees_of_freedom: 4.0,
            systematic_variance: 0.0,
            correlation_length_m: 0.0,
            outlier_share: 0.0,
            outlier_factor: 0.0,
            counting_factor: 0.0,
            overdispersion: 0.0,
        };
        noise.check()?;
        Ok(noise)
    }

    pub fn gaussian(std_dev: f64) -> Result<Self, GprError> {
        let noise = Noise {
            law: NoiseModel::Gauss,
            std_dev,
            degrees_of_freedom: 0.0,
            systematic_variance: 0.0,
            correlation_length_m: 0.0,
            outlier_share: 0.0,
            outlier_factor: 0.0,
            counting_factor: 0.0,
            overdispersion: 0.0,
        };
        noise.check()?;
        Ok(noise)
    }

    pub fn poisson(counting_factor: f64) -> Result<Self, GprError> {
        let noise = Noise {
            law: NoiseModel::Poisson,
            std_dev: 1.0,
            degrees_of_freedom: 0.0,
            systematic_variance: 0.0,
            correlation_length_m: 0.0,
            outlier_share: 0.0,
            outlier_factor: 0.0,
            counting_factor,
            overdispersion: 0.0,
        };
        noise.check()?;
        Ok(noise)
    }

    pub fn effective_std_dev(&self) -> f64 {
        (self.std_dev * self.std_dev + self.systematic_variance).sqrt()
    }

    pub fn std_dev_at_point(&self, predicted: f64) -> f64 {
        if self.law != NoiseModel::Poisson {
            return self.effective_std_dev();
        }
        let factor = self.counting_factor;
        let expected = (predicted * factor).max(0.0);
        (expected * (1.0 + self.overdispersion * expected)).sqrt() / factor
    }

    pub fn mixture(
        std_dev: f64,
        outlier_share: f64,
        outlier_factor: f64,
    ) -> Result<Self, GprError> {
        let noise = Noise {
            law: NoiseModel::Mixture,
            std_dev,
            degrees_of_freedom: 0.0,
            systematic_variance: 0.0,
            correlation_length_m: 0.0,
            outlier_share,
            outlier_factor,
            counting_factor: 0.0,
            overdispersion: 0.0,
        };
        noise.check()?;
        Ok(noise)
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.law == NoiseModel::Mixture {
            crate::error::check_fraction("outlier_share", self.outlier_share)?;
            if self.outlier_factor <= 1.0 {
                return Err(GprError::out_of_domain(
                    "outlier_factor",
                    self.outlier_factor,
                    "a factor above 1: a wrong measurement exceeds the standard deviation",
                ));
            }
        }
        check_strictly_positive("std_dev", self.std_dev)?;
        if self.law == NoiseModel::Poisson {
            check_strictly_positive("counting_factor", self.counting_factor)?;
        }
        check_positive("systematic_variance", self.systematic_variance)?;
        check_positive("overdispersion", self.overdispersion)?;
        if self.overdispersion > 0.0 && self.law != NoiseModel::Poisson {
            return Err(GprError::out_of_domain(
                "overdispersion",
                self.overdispersion,
                "0 outside a Poisson law: it would have no effect",
            ));
        }
        check_positive("correlation_length_m", self.correlation_length_m)?;
        let enough_degrees = self.degrees_of_freedom > 2.0;
        if self.law == NoiseModel::Student && !enough_degrees {
            return Err(GprError::out_of_domain(
                "degrees_of_freedom",
                self.degrees_of_freedom,
                "> 2 for a Student law",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    pub gain: f64,
    pub t0_s: f64,
    pub antenna_spacing_m: f64,
    #[serde(default)]
    pub source_wavelet: String,
}

impl Calibration {
    pub fn neutral() -> Self {
        Calibration {
            gain: 1.0,
            t0_s: 0.0,
            antenna_spacing_m: 0.0,
            source_wavelet: String::new(),
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_strictly_positive("gain", self.gain)?;
        if !self.t0_s.is_finite() {
            return Err(GprError::out_of_domain("t0_s", self.t0_s, "finite"));
        }
        check_positive("antenna_spacing_m", self.antenna_spacing_m)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    pub id: String,
    pub contract_version: String,
    pub sensor: Sensor,
    pub frame: Frame,
    pub transmitter_poses: Vec<Exposure>,
    pub receiver_poses: Vec<Exposure>,
    pub axis: Axis,
    pub data: Data,
    pub noise: Noise,
    pub calibration: Calibration,
    pub traceability: Traceability,
}

impl Measurement {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: &str,
        sensor: Sensor,
        frame: Frame,
        transmitter_poses: Vec<Exposure>,
        receiver_poses: Vec<Exposure>,
        axis: Axis,
        data: Data,
        noise: Noise,
    ) -> Result<Self, GprError> {
        let data_origin = data.origin;
        let traceability = match data_origin {
            Origin::Measurement => Traceability::from_measurement("measurement read as is"),
            _ => Traceability::manual_entry("measurement built in the kernel"),
        };
        let measurement = Measurement {
            id: id.to_string(),
            contract_version: crate::CONTRACT_VERSION.to_string(),
            sensor,
            frame,
            transmitter_poses,
            receiver_poses,
            axis,
            data,
            noise,
            calibration: Calibration::neutral(),
            traceability,
        };
        measurement.check()?;
        Ok(measurement)
    }

    pub fn is_transmission(&self) -> bool {
        self.sensor.physics.is_transmission()
    }

    pub fn transmitter_receiver_offset_m(&self) -> Option<f64> {
        let transmitter = self.transmitter_poses.first()?;
        let receiver = self.receiver_poses.first()?;
        Some(transmitter.position.distance(&receiver.position))
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.id.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "a measurement without an identifier is not traceable".to_string(),
            ));
        }
        if self.contract_version != crate::CONTRACT_VERSION {
            return Err(GprError::ContractVersion {
                read_back: self.contract_version.clone(),
                expected_value: crate::CONTRACT_VERSION.to_string(),
            });
        }
        self.sensor.check()?;
        self.frame.check()?;
        if self.transmitter_poses.is_empty() {
            return Err(GprError::MalformedFile(
                "no transmitter pose: it is not known where the wave starts".to_string(),
            ));
        }
        if self.receiver_poses.is_empty() {
            return Err(GprError::MalformedFile(
                "no receiver pose: it is not known where the wave arrives".to_string(),
            ));
        }
        for pose in self
            .transmitter_poses
            .iter()
            .chain(self.receiver_poses.iter())
        {
            pose.check()?;
        }
        self.axis.check()?;
        self.data.check()?;
        if self.data.sample_count() != self.axis.count() {
            return Err(GprError::InconsistentShape {
                shape: self.data.shape.clone(),
                values: self.axis.count(),
            });
        }
        self.noise.check()?;
        self.calibration.check()?;
        self.traceability.check()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::Point3;

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    fn radar_measurement() -> Measurement {
        let axis = Axis::regular_time(5, 1e-10).unwrap();
        let data = Data::new(
            4,
            5,
            "V",
            vec![
                0.0, 0.1, -0.2, 0.05, 0.0, 0.0, 0.2, -0.3, 0.07, 0.0, 0.0, 0.15, -0.25, 0.06, 0.0,
                0.0, 0.05, -0.1, 0.02, 0.0,
            ],
            Origin::Simulation,
        )
        .unwrap();
        Measurement::new(
            "test-profile",
            Sensor::radar_reflection(400e6),
            Frame::france_example(),
            (0..4)
                .map(|i| Exposure::from_position(Point3::new(f64::from(i) * 0.5, 0.0, 0.0)))
                .collect(),
            (0..4)
                .map(|i| Exposure::from_position(Point3::new(f64::from(i) * 0.5 + 0.2, 0.0, 0.0)))
                .collect(),
            axis,
            data,
            Noise::robust(0.01).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn radar_profile_is_valid() {
        let measurement = radar_measurement();
        assert!(measurement.check().is_ok());
        assert_eq!(measurement.data.trace_count(), 4);
        assert_eq!(measurement.data.sample_count(), 5);
    }

    #[test]
    fn transmission_is_recognized_by_sensor() {
        assert!(SensorPhysics::RadarTransmission.is_transmission());
        assert!(SensorPhysics::Muons.is_transmission());
        assert!(SensorPhysics::XRays.is_transmission());
        assert!(!SensorPhysics::RadarReflection.is_transmission());
    }

    #[test]
    fn croque_monsieur_mode_has_antennas_on_both_sides() {
        let axis = Axis::regular_time(3, 1e-9).unwrap();
        let data = Data::new(1, 3, "V", vec![0.0, 0.5, 0.0], Origin::Simulation).unwrap();
        let measurement = Measurement::new(
            "croque-monsieur-test",
            Sensor::radar_transmission(400e6),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(5.0, 2.0, 0.0))],
            vec![Exposure::from_position(Point3::new(5.0, 2.0, -3.0))],
            axis,
            data,
            Noise::robust(0.02).unwrap(),
        )
        .unwrap();
        assert!(measurement.is_transmission());
        assert!(close(
            measurement.transmitter_receiver_offset_m().unwrap(),
            3.0
        ));
    }

    #[test]
    fn radar_without_frequency_is_rejected() {
        let mut sensor = Sensor::radar_reflection(400e6);
        sensor.center_frequency_hz = 0.0;
        assert!(sensor.check().is_err());
    }

    #[test]
    fn regular_time_axis_has_right_step() {
        let axis = Axis::regular_time(101, 1e-10).unwrap();
        assert_eq!(axis.count(), 101);
        assert!(close(axis.values[100], 1e-8));
        assert!(axis.check().is_ok());
    }

    #[test]
    fn decreasing_axis_is_rejected() {
        let axis = Axis {
            quantity: AxisQuantity::Time,
            values: vec![0.0, 2.0, 1.0],
        };
        assert!(axis.check().is_err());
    }

    #[test]
    fn empty_axis_is_rejected() {
        assert!(Axis::regular_time(0, 1e-9).is_err());
        let axis = Axis {
            quantity: AxisQuantity::Energy,
            values: Vec::new(),
        };
        assert!(axis.check().is_err());
    }

    #[test]
    fn each_axis_quantity_states_its_si_unit() {
        assert_eq!(AxisQuantity::Time.si_unit(), "s");
        assert_eq!(AxisQuantity::Energy.si_unit(), "J");
        assert_eq!(AxisQuantity::Angle.si_unit(), "rad");
        assert_eq!(AxisQuantity::Frequency.si_unit(), "Hz");
    }

    #[test]
    fn shape_not_matching_values_is_rejected() {
        assert!(Data::new(2, 3, "V", vec![0.0; 5], Origin::Measurement).is_err());
    }

    #[test]
    fn data_without_unit_is_rejected() {
        assert!(Data::new(1, 2, "  ", vec![0.0, 1.0], Origin::Measurement).is_err());
    }

    #[test]
    fn non_finite_value_in_data_is_rejected() {
        assert!(Data::new(1, 2, "V", vec![0.0, f64::NAN], Origin::Measurement).is_err());
    }

    #[test]
    fn trace_is_read_back_by_index() {
        let measurement = radar_measurement();
        let trace = measurement.data.trace(1).unwrap();
        assert_eq!(trace.len(), 5);
        assert!(close(trace[1], 0.2));
        assert!(measurement.data.trace(99).is_none());
    }

    #[test]
    fn data_carry_their_origin() {
        let measurement = radar_measurement();
        assert_eq!(measurement.data.origin, Origin::Simulation);
        assert!(!measurement.data.origin.is_a_measurement());
    }

    #[test]
    fn counting_noise_requires_integration_time() {
        let noise = Noise::poisson(60.0).unwrap();
        assert_eq!(noise.law, NoiseModel::Poisson);
        assert_eq!(noise.counting_factor, 60.0);
        assert!(Noise::poisson(0.0).is_err());
    }

    #[test]
    fn effective_std_dev_adds_variances() {
        let without = Noise::gaussian(3.0).unwrap();
        assert_eq!(without.effective_std_dev(), 3.0);
        let with = Noise {
            systematic_variance: 16.0,
            ..without
        };
        assert_eq!(with.effective_std_dev(), 5.0);
    }

    #[test]
    fn count_std_dev_follows_prediction_and_overdispersion() {
        let poisson = Noise::poisson(432.0).unwrap();
        assert!((poisson.std_dev_at_point(60.0) - 25_920_f64.sqrt() / 432.0).abs() < 1e-12);
        let overdispersed = Noise {
            overdispersion: 1e-4,
            ..poisson.clone()
        };
        let expected = (25_920.0 * (1.0 + 1e-4 * 25_920.0_f64)).sqrt() / 432.0;
        assert!((overdispersed.std_dev_at_point(60.0) - expected).abs() < 1e-12);
        assert_eq!(Noise::gaussian(3.0).unwrap().std_dev_at_point(60.0), 3.0);
    }

    #[test]
    fn overdispersion_outside_counting_is_rejected() {
        let noise = Noise {
            overdispersion: 1e-4,
            ..Noise::gaussian(3.0).unwrap()
        };
        assert!(noise.check().is_err());
    }

    #[test]
    fn default_noise_is_robust() {
        let noise = Noise::robust(0.01).unwrap();
        assert_eq!(noise.law, NoiseModel::Student);
        assert_eq!(noise.degrees_of_freedom, 4.0);
    }

    #[test]
    fn student_with_less_than_two_degrees_is_rejected() {
        let mut noise = Noise::robust(0.01).unwrap();
        noise.degrees_of_freedom = 1.5;
        assert!(noise.check().is_err());
    }

    #[test]
    fn zero_std_dev_is_rejected() {
        assert!(Noise::robust(0.0).is_err());
        assert!(Noise::gaussian(-1.0).is_err());
    }

    #[test]
    fn neutral_calibration_is_valid() {
        assert!(Calibration::neutral().check().is_ok());
    }

    #[test]
    fn zero_gain_is_rejected() {
        let mut calibration = Calibration::neutral();
        calibration.gain = 0.0;
        assert!(calibration.check().is_err());
    }

    #[test]
    fn measurement_without_transmitter_is_rejected() {
        let mut measurement = radar_measurement();
        measurement.transmitter_poses.clear();
        assert!(measurement.check().is_err());
    }

    #[test]
    fn measurement_without_receiver_is_rejected() {
        let mut measurement = radar_measurement();
        measurement.receiver_poses.clear();
        assert!(measurement.check().is_err());
    }

    #[test]
    fn axis_not_matching_data_is_rejected() {
        let mut measurement = radar_measurement();
        measurement.axis = Axis::regular_time(7, 1e-10).unwrap();
        assert!(measurement.check().is_err());
    }
}
