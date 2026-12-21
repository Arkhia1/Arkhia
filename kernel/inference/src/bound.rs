use base::measurement::{Measurement, NoiseModel, SensorPhysics};

use crate::direct::FastModel;
use crate::parameters::{Bounds, Parameters};

pub const SMOOTH: usize = 3;

const RANKS: [usize; SMOOTH] = [1, 2, 3];

const STEP: [f64; SMOOTH] = [0.01, 0.005, 0.002];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fisher {
    pub matrix: [[f64; SMOOTH]; SMOOTH],
}

impl Fisher {
    pub fn bound(&self) -> Option<[f64; SMOOTH]> {
        let inverse = invert(self.matrix)?;
        let mut bounds = [0.0; SMOOTH];
        for (rank, bound) in bounds.iter_mut().enumerate() {
            if inverse[rank][rank] <= 0.0 {
                return None;
            }
            *bound = inverse[rank][rank].sqrt();
        }
        Some(bounds)
    }

    pub fn depth_bound_m(&self) -> Option<f64> {
        self.bound().map(|bounds| bounds[0])
    }

    pub fn with_prior(&self, bounds: &Bounds) -> Fisher {
        let span = bounds.span();
        let mut matrix = self.matrix;
        for (smooth, rank) in RANKS.iter().enumerate() {
            let width = span[*rank];
            if width > 0.0 {
                matrix[smooth][smooth] += 12.0 / (width * width);
            }
        }
        Fisher { matrix }
    }

    pub fn van_trees_depth_bound_m(&self, bounds: &Bounds) -> Option<f64> {
        self.with_prior(bounds).depth_bound_m()
    }

    pub fn is_degenerate(&self, bounds: &Bounds) -> bool {
        let prior_width = bounds.span()[1];
        match self.depth_bound_m() {
            None => true,
            Some(bound) => bound > prior_width / 3.4641,
        }
    }
}

pub fn information(model: &FastModel, measurements: &[&Measurement], point: &Parameters) -> Fisher {
    let mut matrix = [[0.0; SMOOTH]; SMOOTH];
    for measurement in measurements {
        if measurement.noise.law == NoiseModel::Poisson {
            continue;
        }
        let model_factor = match measurement.noise.law {
            NoiseModel::Student => {
                let nu = measurement.noise.degrees_of_freedom;
                (nu + 1.0) / (nu + 3.0)
            }
            NoiseModel::Mixture => 1.0 - measurement.noise.outlier_share,
            _ => 1.0,
        };
        let Some(predicted) = predict(model, point, measurement) else {
            continue;
        };
        let mut derivatives = [Vec::new(), Vec::new(), Vec::new()];
        let mut complete = true;
        for (smooth, rank) in RANKS.iter().enumerate() {
            match derivative(model, point, measurement, *rank, STEP[smooth]) {
                Some(values) => derivatives[smooth] = values,
                None => complete = false,
            }
        }
        if !complete {
            continue;
        }
        for (index, predicted_value) in predicted.iter().enumerate() {
            let sigma = model
                .budget()
                .inflate(
                    &measurement.noise,
                    measurement.sensor.physics,
                    *predicted_value,
                )
                .std_dev_at_point(*predicted_value);
            if sigma <= 0.0 {
                continue;
            }
            let weight = model_factor / (sigma * sigma);
            for line in 0..SMOOTH {
                for column in 0..SMOOTH {
                    matrix[line][column] +=
                        weight * derivatives[line][index] * derivatives[column][index];
                }
            }
        }
    }
    Fisher { matrix }
}

pub fn counted_physics() -> [SensorPhysics; 2] {
    [
        SensorPhysics::RadarReflection,
        SensorPhysics::RadarTransmission,
    ]
}

fn predict(model: &FastModel, point: &Parameters, measurement: &Measurement) -> Option<Vec<f64>> {
    model
        .predict(point, measurement)
        .ok()
        .map(|prediction| prediction.values)
}

fn derivative(
    model: &FastModel,
    point: &Parameters,
    measurement: &Measurement,
    rank: usize,
    step: f64,
) -> Option<Vec<f64>> {
    let mut before = point.components();
    let mut after = point.components();
    before[rank] -= step;
    after[rank] += step;
    let before = predict(model, &Parameters::from_components(before), measurement)?;
    let after = predict(model, &Parameters::from_components(after), measurement)?;
    Some(
        before
            .iter()
            .zip(after.iter())
            .map(|(low, high)| (high - low) / (2.0 * step))
            .collect(),
    )
}

fn invert(matrix: [[f64; SMOOTH]; SMOOTH]) -> Option<[[f64; SMOOTH]; SMOOTH]> {
    let mut left = matrix;
    let mut right = [[0.0; SMOOTH]; SMOOTH];
    for (rank, line) in right.iter_mut().enumerate() {
        line[rank] = 1.0;
    }
    for column in 0..SMOOTH {
        let mut pivot = column;
        for line in column + 1..SMOOTH {
            if left[line][column].abs() > left[pivot][column].abs() {
                pivot = line;
            }
        }
        if left[pivot][column].abs() < 1e-30 {
            return None;
        }
        left.swap(column, pivot);
        right.swap(column, pivot);
        let divisor = left[column][column];
        for rank in 0..SMOOTH {
            left[column][rank] /= divisor;
            right[column][rank] /= divisor;
        }
        for line in 0..SMOOTH {
            if line == column {
                continue;
            }
            let factor = left[line][column];
            if factor == 0.0 {
                continue;
            }
            for rank in 0..SMOOTH {
                left[line][rank] -= factor * left[column][rank];
                right[line][rank] -= factor * right[column][rank];
            }
        }
    }
    Some(right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::case_measurements;
    use base::measurement::Measurement;

    #[test]
    fn inverse_of_known_matrix_is_correct() {
        let matrix = [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]];
        let inverse = invert(matrix).unwrap();
        assert!((inverse[0][0] - 0.5).abs() < 1e-12);
        assert!((inverse[1][1] - 0.25).abs() < 1e-12);
        assert!((inverse[2][2] - 0.125).abs() < 1e-12);
    }

    #[test]
    fn singular_matrix_has_no_bound() {
        let singular = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(invert(singular).is_none());
        assert!(Fisher { matrix: singular }.bound().is_none());
    }

    #[test]
    fn information_grows_as_noise_drops() {
        let (model, measurements, truth) = case_measurements(11);
        let radar = measurements.radar_reflection.as_ref().unwrap().clone();
        let mut net = radar.clone();
        net.noise.std_dev = radar.noise.std_dev / 10.0;
        let wide: Vec<&Measurement> = vec![&radar];
        let tight: Vec<&Measurement> = vec![&net];
        let wide_info = information(&model, &wide, &truth).matrix[0][0];
        let tight_info = information(&model, &tight, &truth).matrix[0][0];
        assert!(tight_info >= wide_info, "{tight_info} then {wide_info}");
    }

    #[test]
    fn the_prior_brings_most_of_the_sharpness() {
        let (model, measurements, truth) = case_measurements(11);
        let every: Vec<&Measurement> = measurements.every();
        let fisher = information(&model, &every, &truth);
        let bounds = Bounds::de_reference();
        let with = fisher
            .van_trees_depth_bound_m(&bounds)
            .expect("the prior makes the information invertible");
        if let Some(without) = fisher.depth_bound_m() {
            assert!(without > 2.0 * with, "{without} versus {with}");
        }
    }

    #[test]
    fn mixture_law_costs_less_information_than_student() {
        use base::measurement::NoiseModel;
        let (model, measurements, truth) = case_measurements(11);
        let radar = measurements.radar_reflection.as_ref().unwrap().clone();
        assert_eq!(radar.noise.law, NoiseModel::Mixture);
        let mut as_student = radar.clone();
        as_student.noise.law = NoiseModel::Student;
        as_student.noise.degrees_of_freedom = 4.0;
        let mixture: Vec<&Measurement> = vec![&radar];
        let student: Vec<&Measurement> = vec![&as_student];
        let mixture_info = information(&model, &mixture, &truth).matrix[0][0];
        let info_student = information(&model, &student, &truth).matrix[0][0];
        assert!(
            mixture_info > info_student,
            "{mixture_info} and {info_student}"
        );
    }

    #[test]
    fn van_trees_bound_is_about_a_decimeter() {
        let (model, measurements, truth) = case_measurements(11);
        let every: Vec<&Measurement> = measurements.every();
        let bound = information(&model, &every, &truth)
            .van_trees_depth_bound_m(&Bounds::de_reference())
            .expect("the prior makes the information invertible");
        assert!(bound > 0.005 && bound < 1.0, "{bound} m");
    }

    #[test]
    fn the_prior_can_only_tighten_the_bound() {
        let (model, measurements, truth) = case_measurements(11);
        let every: Vec<&Measurement> = measurements.every();
        let fisher = information(&model, &every, &truth);
        let bounds = Bounds::de_reference();
        let with = fisher.van_trees_depth_bound_m(&bounds).unwrap();
        if let Some(without) = fisher.depth_bound_m() {
            assert!(with <= without, "{with} versus {without}");
        }
        assert!(with <= bounds.span()[1] / 3.4641 + 1e-9);
    }

    #[test]
    fn counting_sensors_bring_no_information_here() {
        let (model, measurements, truth) = case_measurements(11);
        let counting: Vec<&Measurement> = measurements
            .xrays
            .iter()
            .chain(measurements.muons.iter())
            .collect();
        let fisher = information(&model, &counting, &truth);
        assert_eq!(fisher.matrix, [[0.0; SMOOTH]; SMOOTH]);
        assert!(counted_physics().contains(&SensorPhysics::RadarReflection));
    }
}
