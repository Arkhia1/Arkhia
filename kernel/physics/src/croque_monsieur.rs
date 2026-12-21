use base::error::{check_strictly_positive, GprError};
use base::frames::Point3;
use base::materials::MaterialTable;
use base::measurement::{Measurement, SensorPhysics};
use base::numbers::{Dual, Number};
use base::petrophysics::generic_properties;
use base::scene::Scene;
use base::simulator::{Cost, Domain, Fidelity, Prediction, Simulator};
use base::units::{VACUUM_PERMITTIVITY, VACUUM_SPEED};

use crate::rays::{split_path, Crossing};

pub const NEPERS_TO_DECIBELS: f64 = 8.685_889_638_065_035;

pub const DEFAULT_BUDGET_DB: f64 = 100.0;

pub const DEFAULT_REFERENCE_DISTANCE_M: f64 = 0.30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackedVariable {
    Porosity,
    WaterSaturation,
    Salinity,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RayPath {
    pub length_m: f64,
    pub time_s: f64,
    pub attenuation_db: f64,
    pub material_attenuation_db: f64,
    pub spreading_attenuation_db: f64,
    pub within_budget: bool,
    pub crossings: Vec<Crossing>,
}

impl RayPath {
    pub fn time_ns(&self) -> f64 {
        self.time_s * 1e9
    }

    pub fn mean_speed_m_per_s(&self) -> f64 {
        self.length_m / self.time_s
    }
}

#[derive(Debug, Clone)]
pub struct CroqueMonsieurSimulator {
    pub table: MaterialTable,
    pub frequency_hz: f64,
    pub budget_db: f64,
    pub distance_reference_m: f64,
}

impl CroqueMonsieurSimulator {
    pub fn new(table: MaterialTable, frequency_hz: f64) -> Result<Self, GprError> {
        check_strictly_positive("frequency_hz", frequency_hz)?;
        let simulator = CroqueMonsieurSimulator {
            table,
            frequency_hz,
            budget_db: DEFAULT_BUDGET_DB,
            distance_reference_m: DEFAULT_REFERENCE_DISTANCE_M,
        };
        if !simulator.validity_domain().accepts_frequency(frequency_hz) {
            return Err(GprError::out_of_domain(
                "frequency_hz",
                frequency_hz,
                "within the validity domain of the simulator",
            ));
        }
        Ok(simulator)
    }

    fn spreading_db(&self, length_m: f64) -> f64 {
        20.0 * (length_m / self.distance_reference_m).log10()
    }

    pub fn predict_path(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
    ) -> Result<RayPath, GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let length_m = departure.distance(arrival);

        let (time_s, material_attenuation_db) =
            self.accumulate::<f64, _>(&crossings, |crossing| {
                (
                    crossing.latents.porosity,
                    crossing.latents.water_saturation,
                    crossing.latents.salinity_g_per_liter,
                )
            })?;

        let spreading_attenuation_db = self.spreading_db(length_m);
        let attenuation_db = material_attenuation_db + spreading_attenuation_db;

        Ok(RayPath {
            length_m,
            time_s,
            attenuation_db,
            material_attenuation_db,
            spreading_attenuation_db,
            within_budget: attenuation_db <= self.budget_db,
            crossings,
        })
    }

    pub fn predict_with_derivative(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
        tracked_material: &str,
        variable: TrackedVariable,
    ) -> Result<(Dual, Dual), GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        self.accumulate::<Dual, _>(&crossings, |crossing| {
            let tracked = crossing.latents.material == tracked_material;
            let make = |value: f64, this_variable: TrackedVariable| {
                if tracked && this_variable == variable {
                    Dual::variable(value)
                } else {
                    Dual::fixed(value)
                }
            };
            (
                make(crossing.latents.porosity, TrackedVariable::Porosity),
                make(
                    crossing.latents.water_saturation,
                    TrackedVariable::WaterSaturation,
                ),
                make(
                    crossing.latents.salinity_g_per_liter,
                    TrackedVariable::Salinity,
                ),
            )
        })
    }

    fn accumulate<N, F>(&self, crossings: &[Crossing], count_latents: F) -> Result<(N, N), GprError>
    where
        N: Number,
        F: Fn(&Crossing) -> (N, N, N),
    {
        let angular_frequency = std::f64::consts::TAU * self.frequency_hz;
        let domain = self.validity_domain();
        let mut time = N::constant(0.0);
        let mut attenuation_db = N::constant(0.0);
        let mut traveled_distance_m = 0.0;

        for crossing in crossings {
            crossing.latents.check()?;
            let material = self.table.material(&crossing.latents.material)?;

            if material.conductor {
                return Err(GprError::ConductorOnPath {
                    matter: crossing.matter.clone(),
                    distance_m: traveled_distance_m,
                });
            }
            traveled_distance_m += crossing.length_m;

            let exponents = self.table.archie_exponents(material);
            let (porosity, saturation, salinity) = count_latents(crossing);

            let properties =
                generic_properties(porosity, saturation, salinity, material, exponents);

            let permittivity = properties.permittivity.value();
            if !domain.accepts_permittivity(permittivity) {
                return Err(GprError::out_of_domain(
                    &format!("permittivity of \"{}\"", crossing.matter),
                    permittivity,
                    &format!(
                        "between {} and {}",
                        domain.min_permittivity, domain.max_permittivity
                    ),
                ));
            }
            let conductivity = properties.conductivity.value();
            if conductivity > domain.max_conductivity {
                return Err(GprError::out_of_domain(
                    &format!("conductivity of \"{}\"", crossing.matter),
                    conductivity,
                    &format!("at most {} S/m", domain.max_conductivity),
                ));
            }

            let (alpha_nepers_per_m, beta_rad_per_m) = alpha_and_beta(
                properties.permittivity,
                properties.conductivity,
                angular_frequency,
            );

            let length = N::constant(crossing.length_m);
            time += length * beta_rad_per_m / N::constant(angular_frequency);
            attenuation_db += length * alpha_nepers_per_m * N::constant(NEPERS_TO_DECIBELS);
        }

        Ok((time, attenuation_db))
    }
}

pub fn alpha_and_beta<N: Number>(
    permittivity: N,
    conductivity: N,
    angular_frequency: f64,
) -> (N, N) {
    let one = N::constant(1.0);
    let loss_tangent =
        conductivity / (N::constant(angular_frequency * VACUUM_PERMITTIVITY) * permittivity);
    let r = (one + loss_tangent * loss_tangent).root();
    let factor = (r + one).root();
    let common =
        N::constant(angular_frequency / VACUUM_SPEED) * (permittivity / N::constant(2.0)).root();
    let beta = common * factor;
    let alpha = common * loss_tangent / factor;
    (alpha, beta)
}

pub fn low_loss_attenuation_db_per_m(permittivity: f64, conductivity: f64) -> f64 {
    let vacuum_impedance = 1.0 / (VACUUM_SPEED * VACUUM_PERMITTIVITY);
    NEPERS_TO_DECIBELS * conductivity * vacuum_impedance / (2.0 * permittivity.sqrt())
}

impl Simulator for CroqueMonsieurSimulator {
    fn name(&self) -> &str {
        "analytic croque-monsieur"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn supported_physics(&self) -> Vec<SensorPhysics> {
        vec![SensorPhysics::RadarTransmission]
    }

    fn fidelity(&self) -> Fidelity {
        Fidelity::Analytic
    }

    fn validity_domain(&self) -> Domain {
        Domain {
            min_permittivity: 1.0,
            max_permittivity: 100.0,
            max_conductivity: 1.0,
            min_frequency_hz: 10e6,
            max_frequency_hz: 2e9,
            max_depth_m: 10.0,
        }
    }

    fn estimated_cost(&self, measurement: &Measurement) -> Cost {
        let traces = measurement.data.trace_count().max(1);
        Cost {
            seconds: 5e-6 * traces as f64,
            memory_bytes: 4_096 * traces as u64,
        }
    }

    fn predict(&self, scene: &Scene, measurement: &Measurement) -> Result<Prediction, GprError> {
        measurement.check()?;
        if !self
            .supported_physics()
            .contains(&measurement.sensor.physics)
        {
            return Err(GprError::MalformedFile(format!(
                "this simulator only handles radar transmission, not \"{}\"",
                measurement.sensor.physics.label()
            )));
        }
        if !self
            .validity_domain()
            .accepts_frequency(measurement.sensor.center_frequency_hz)
        {
            return Err(GprError::out_of_domain(
                "center_frequency_hz",
                measurement.sensor.center_frequency_hz,
                "between 10 MHz and 2 GHz",
            ));
        }
        if measurement.data.sample_count() != 1 {
            return Err(GprError::InconsistentShape {
                shape: measurement.data.shape.clone(),
                values: 1,
            });
        }
        let requested_time = match measurement.data.unit.as_str() {
            "s" => true,
            "dB" => false,
            other => {
                return Err(GprError::MalformedFile(format!(
                    "unit \"{other}\": this simulator predicts \"s\" (first arrival \
                     time) or \"dB\" (attenuation)"
                )));
            }
        };

        let simulator_at_frequency = CroqueMonsieurSimulator {
            table: self.table.clone(),
            frequency_hz: measurement.sensor.center_frequency_hz,
            budget_db: self.budget_db,
            distance_reference_m: self.distance_reference_m,
        };

        let trace_count = measurement.data.trace_count();
        let mut values = Vec::with_capacity(trace_count);
        for index in 0..trace_count {
            let transmitter =
                &measurement.transmitter_poses[index.min(measurement.transmitter_poses.len() - 1)];
            let receiver =
                &measurement.receiver_poses[index.min(measurement.receiver_poses.len() - 1)];
            let ray_path = simulator_at_frequency.predict_path(
                scene,
                &transmitter.position,
                &receiver.position,
            )?;
            if !ray_path.within_budget {
                return Err(GprError::OutOfRange {
                    attenuation_db: ray_path.attenuation_db,
                    budget_db: self.budget_db,
                    distance_m: ray_path.length_m,
                });
            }
            values.push(if requested_time {
                ray_path.time_s
            } else {
                ray_path.attenuation_db
            });
        }

        Prediction::new(
            measurement.data.shape.clone(),
            &measurement.data.unit,
            values,
            self.fidelity(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base::frames::{Exposure, Extent, Frame, Vector3};
    use base::materials::{Material, Setting};
    use base::measurement::{Axis, Data, Noise, Sensor};
    use base::numbers::finite_difference_derivative;
    use base::petrophysics::Latents;
    use base::scene::{Background, Geometry, InspectedSurface, Layer, Object, ObjectType};
    use base::traceability::Origin;
    use std::collections::BTreeMap;

    const FREQUENCY_HZ: f64 = 400e6;

    fn close(a: f64, b: f64, relative_tolerance: f64) -> bool {
        (a - b).abs() <= relative_tolerance * b.abs().max(1e-30)
    }

    fn test_table() -> MaterialTable {
        let mut materials = BTreeMap::new();
        let mut add = |key: &str, eps: f64, sigma: f64| {
            materials.insert(
                key.to_string(),
                Material {
                    label: key.to_string(),
                    solid_permittivity: eps,
                    solid_density: 2000.0,
                    solid_conductivity: sigma,
                    typical_porosity: 0.0,
                    archie_a: None,
                    archie_m: None,
                    archie_n: None,
                    conductor: false,
                    source: "test material, not a measurement".to_string(),
                },
            );
        };
        add("empty", 1.0, 0.0);
        add("soil_9", 9.0, 0.0);
        add("soil_20", 20.0, 0.0);
        add("pit_9", 12.0, 0.0);
        add("pit_20", 23.0, 0.0);
        add("wet_sand", 20.0, 5.057e-3);
        add("fill_silt", 12.0, 2.0115e-2);
        add("wet_clay", 20.0, 4.9203e-2);
        add("saline_clay", 25.0, 1.48222e-1);
        MaterialTable {
            setting: Setting {
                version: "test".to_string(),
                archie_with_defaults: 1.0,
                archie_m_default: 2.0,
                archie_n_default: 2.0,
            },
            materials,
        }
    }

    fn simulator() -> CroqueMonsieurSimulator {
        CroqueMonsieurSimulator::new(test_table(), FREQUENCY_HZ).unwrap()
    }

    fn homogeneous_scene(material: &str) -> Scene {
        Scene::new(
            "homogeneous-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -13.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                material,
                12.0,
                Latents::dry(material, 0.0),
            )
            .unwrap()]),
        )
        .unwrap()
    }

    fn vertical_path(scene: &Scene, length_m: f64) -> RayPath {
        simulator()
            .predict_path(
                scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -length_m),
            )
            .unwrap()
    }

    #[test]
    fn in_vacuum_the_signal_travels_at_light_speed() {
        let ray_path = vertical_path(&homogeneous_scene("empty"), 3.0);
        assert!(close(ray_path.time_s, 3.0 / VACUUM_SPEED, 1e-15));
        assert!(close(ray_path.mean_speed_m_per_s(), VACUUM_SPEED, 1e-12));
        assert!(ray_path.material_attenuation_db.abs() < 1e-12);
    }

    #[test]
    fn lossless_speed_is_c_over_root_permittivity() {
        for (material, permittivity) in [("soil_9", 9.0_f64), ("soil_20", 20.0_f64)] {
            let ray_path = vertical_path(&homogeneous_scene(material), 3.0);
            let expected = 3.0 * permittivity.sqrt() / VACUUM_SPEED;
            assert!(
                close(ray_path.time_s, expected, 1e-12),
                "{material}: {} versus {expected}",
                ray_path.time_s
            );
        }
    }

    #[test]
    fn geometric_spreading_follows_twenty_log_ten() {
        for length in [1.0, 3.0, 4.0, 10.0] {
            let ray_path = vertical_path(&homogeneous_scene("empty"), length);
            let expected = 20.0 * (length / 0.30).log10();
            assert!(close(ray_path.attenuation_db, expected, 1e-12));
        }
        assert!(close(
            vertical_path(&homogeneous_scene("empty"), 3.0).attenuation_db,
            20.0,
            1e-3
        ));
        assert!(close(
            vertical_path(&homogeneous_scene("empty"), 4.0).attenuation_db,
            22.5,
            1e-3
        ));
    }

    #[test]
    fn exact_form_matches_textbook_formula_at_low_loss() {
        let angular_frequency = std::f64::consts::TAU * FREQUENCY_HZ;
        for (permittivity, conductivity) in [(9.0, 1e-4), (20.0, 1e-3), (12.0, 5e-3)] {
            let (alpha, _) = alpha_and_beta(permittivity, conductivity, angular_frequency);
            let exact_db = alpha * NEPERS_TO_DECIBELS;
            let textbook_db = low_loss_attenuation_db_per_m(permittivity, conductivity);
            assert!(
                close(exact_db, textbook_db, 1e-3),
                "eps {permittivity}, sigma {conductivity}: {exact_db} versus {textbook_db}"
            );
        }
    }

    #[test]
    fn at_zero_conductivity_attenuation_is_zero_and_its_derivative_finite() {
        let angular_frequency = std::f64::consts::TAU * FREQUENCY_HZ;
        let (alpha, beta) =
            alpha_and_beta(Dual::fixed(9.0), Dual::variable(0.0), angular_frequency);
        assert_eq!(alpha.value, 0.0);
        assert!(
            alpha.derivative.is_finite(),
            "derivative {}",
            alpha.derivative
        );
        assert!(alpha.derivative > 0.0);
        assert!(beta.derivative.is_finite());
        assert!(close(
            beta.value,
            angular_frequency * 3.0 / VACUUM_SPEED,
            1e-12
        ));
    }

    #[test]
    fn four_soil_attenuations_match_the_note() {
        let angular_frequency = std::f64::consts::TAU * FREQUENCY_HZ;
        let table = test_table();
        for (material, expected_db_per_m) in [
            ("wet_sand", 1.85),
            ("fill_silt", 9.5),
            ("wet_clay", 18.0),
            ("saline_clay", 48.5),
        ] {
            let m = table.material(material).unwrap();
            let (alpha, _) = alpha_and_beta(
                m.solid_permittivity,
                m.solid_conductivity,
                angular_frequency,
            );
            let obtained = alpha * NEPERS_TO_DECIBELS;
            assert!(
                close(obtained, expected_db_per_m, 0.02),
                "{material}: {obtained:.2} dB/m versus {expected_db_per_m} expected"
            );
        }
    }

    #[test]
    fn hundred_decibel_budget_gives_same_verdicts_as_note() {
        for (material, length, note_total_db, within_budget) in [
            ("wet_sand", 3.0, 26.0, true),
            ("wet_sand", 4.0, 30.0, true),
            ("fill_silt", 3.0, 48.0, true),
            ("fill_silt", 4.0, 60.0, true),
            ("wet_clay", 3.0, 74.0, true),
            ("wet_clay", 4.0, 94.0, true),
            ("saline_clay", 3.0, 166.0, false),
            ("saline_clay", 4.0, 216.0, false),
        ] {
            let ray_path = vertical_path(&homogeneous_scene(material), length);
            assert!(
                (ray_path.attenuation_db - note_total_db).abs() < 2.5,
                "{material} at {length} m: {:.1} dB versus {note_total_db} in the note",
                ray_path.attenuation_db
            );
            assert_eq!(
                ray_path.within_budget, within_budget,
                "{material} at {length} m: budget verdict differs from the note"
            );
        }
    }

    #[test]
    fn saline_clay_answers_out_of_range() {
        let scene = homogeneous_scene("saline_clay");
        let measurement = transmission_measurement(3.0, "s");
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("out of range"), "{text}");
        assert!(text.contains("100"), "{text}");
        let ray_path = vertical_path(&scene, 3.0);
        assert!(!ray_path.within_budget);
        assert!(ray_path.attenuation_db > 150.0);
    }

    fn anomaly_ns(soil: &str, object_material: &str, thickness_m: f64) -> f64 {
        let scene_without = homogeneous_scene(soil);
        let mut scene_with = homogeneous_scene(soil);
        scene_with
            .add_object(
                Object::new(
                    "target",
                    ObjectType::Unknown,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 1.0,
                        half_z_m: thickness_m / 2.0,
                    },
                    Point3::new(5.0, 5.0, -1.5),
                    Latents::dry(object_material, 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        vertical_path(&scene_with, 3.0).time_ns() - vertical_path(&scene_without, 3.0).time_ns()
    }

    #[test]
    fn filled_pit_delays_signal_by_half_to_eight_tenths_nanosecond() {
        let in_soil_20 = anomaly_ns("soil_20", "pit_20", 0.5);
        let in_soil_9 = anomaly_ns("soil_9", "pit_9", 0.5);
        for (name, value) in [("soil eps=20", in_soil_20), ("soil eps=9", in_soil_9)] {
            assert!(
                (0.5..=0.8).contains(&value),
                "{name}: {value:.3} ns outside the +0.5 to +0.8 interval of the note"
            );
        }
        assert!(in_soil_9 > 0.0 && in_soil_20 > 0.0);
    }

    #[test]
    fn intact_coffin_advances_signal_by_two_to_five_nanoseconds() {
        for (soil, expected) in [("soil_9", -2.7), ("soil_20", -4.6)] {
            let obtained = anomaly_ns(soil, "empty", 0.4);
            assert!(
                close(obtained, expected, 0.02),
                "{soil}: {obtained:.3} ns versus {expected} in the note"
            );
        }
    }

    #[test]
    fn vault_advances_signal_by_seven_to_twelve_nanoseconds() {
        for (soil, expected) in [("soil_9", -6.7), ("soil_20", -11.6)] {
            let obtained = anomaly_ns(soil, "empty", 1.0);
            assert!(
                close(obtained, expected, 0.02),
                "{soil}: {obtained:.3} ns versus {expected} in the note"
            );
        }
    }

    #[test]
    fn the_three_targets_stand_far_above_spike_precision() {
        let pit = anomaly_ns("soil_20", "pit_20", 0.5);
        let coffin = anomaly_ns("soil_20", "empty", 0.4);
        let vault = anomaly_ns("soil_20", "empty", 1.0);
        assert!(pit > 0.5);
        assert!(coffin < -4.0);
        assert!(vault < -11.0);
        assert!((coffin - vault).abs() > 5.0);
        assert!((pit - coffin).abs() > 5.0);
    }

    #[test]
    fn time_derivative_wrt_porosity_matches_finite_difference() {
        let simulator = simulator();
        let departure = Point3::new(5.0, 5.0, 0.0);
        let arrival = Point3::new(5.0, 5.0, -3.0);

        let build = |porosity: f64, saturation: f64| {
            Scene::new(
                "derivative-test",
                Frame::france_example(),
                InspectedSurface::soil(),
                Extent::new(Point3::new(-5.0, -5.0, -6.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
                Background::from_layers(vec![Layer::new(
                    "soil_9",
                    12.0,
                    Latents {
                        porosity,
                        water_saturation: saturation,
                        salinity_g_per_liter: 1.0,
                        material: "soil_9".to_string(),
                        temperature_c: None,
                    },
                )
                .unwrap()]),
            )
            .unwrap()
        };

        for (variable, porosity, saturation) in [
            (TrackedVariable::Porosity, 0.30, 0.50),
            (TrackedVariable::Porosity, 0.45, 0.80),
            (TrackedVariable::WaterSaturation, 0.35, 0.40),
            (TrackedVariable::WaterSaturation, 0.35, 0.90),
            (TrackedVariable::Salinity, 0.35, 0.60),
        ] {
            let scene = build(porosity, saturation);
            let (time, attenuation) = simulator
                .predict_with_derivative(&scene, &departure, &arrival, "soil_9", variable)
                .unwrap();

            let initial_value = match variable {
                TrackedVariable::Porosity => porosity,
                TrackedVariable::WaterSaturation => saturation,
                TrackedVariable::Salinity => 1.0,
            };
            let time_of = |x: f64| {
                let scene = match variable {
                    TrackedVariable::Porosity => build(x, saturation),
                    TrackedVariable::WaterSaturation => build(porosity, x),
                    TrackedVariable::Salinity => {
                        let mut scene = build(porosity, saturation);
                        scene.background.layers[0].latents.salinity_g_per_liter = x;
                        scene
                    }
                };
                simulator
                    .predict_path(&scene, &departure, &arrival)
                    .unwrap()
            };

            let finite_time_derivative =
                finite_difference_derivative(|x| time_of(x).time_s, initial_value);
            let finite_attenuation_derivative =
                finite_difference_derivative(|x| time_of(x).material_attenuation_db, initial_value);

            assert!(
                close(time.derivative, finite_time_derivative, 1e-5),
                "{variable:?}: time derivative {} versus {finite_time_derivative}",
                time.derivative
            );
            assert!(
                close(attenuation.derivative, finite_attenuation_derivative, 1e-5),
                "{variable:?}: attenuation derivative {} versus {finite_attenuation_derivative}",
                attenuation.derivative
            );
            let ray_path = time_of(initial_value);
            assert!(close(time.value, ray_path.time_s, 1e-15));
        }
    }

    #[test]
    fn differentiating_wrt_material_absent_from_path_gives_zero_derivative() {
        let simulator = simulator();
        let scene = homogeneous_scene("soil_9");
        let (time, attenuation) = simulator
            .predict_with_derivative(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0),
                "saline_clay",
                TrackedVariable::Porosity,
            )
            .unwrap();
        assert_eq!(time.derivative, 0.0);
        assert_eq!(attenuation.derivative, 0.0);
    }

    #[test]
    fn more_wet_porosity_slows_the_signal() {
        let simulator = simulator();
        let scene = Scene::new(
            "sign-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -6.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "soil_9",
                5.0,
                Latents::wet("soil_9", 0.3, 0.8),
            )
            .unwrap()]),
        )
        .unwrap();
        let (time, _) = simulator
            .predict_with_derivative(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0),
                "soil_9",
                TrackedVariable::WaterSaturation,
            )
            .unwrap();
        assert!(time.derivative > 0.0, "derivative {}", time.derivative);
    }

    #[test]
    fn wall_gives_exactly_same_result_as_soil() {
        let simulator = simulator();

        let mut soil = homogeneous_scene("wet_clay");
        soil.add_object(
            Object::new(
                "walled-void",
                ObjectType::WalledVoid,
                Geometry::Box {
                    half_x_m: 0.5,
                    half_y_m: 0.5,
                    half_z_m: 0.25,
                },
                Point3::new(5.0, 5.0, -1.5),
                Latents::dry("empty", 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        let soil_path = simulator
            .predict_path(
                &soil,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0),
            )
            .unwrap();

        let mut wall = Scene::new(
            "wall-test",
            Frame::france_example(),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(-1.0, -5.0, -1.0), Point3::new(6.0, 5.0, 4.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "wet_clay",
                5.0,
                Latents::dry("wet_clay", 0.0),
            )
            .unwrap()]),
        )
        .unwrap();
        wall.add_object(
            Object::new(
                "walled-void",
                ObjectType::WalledVoid,
                Geometry::Box {
                    half_x_m: 0.25,
                    half_y_m: 0.5,
                    half_z_m: 0.5,
                },
                Point3::new(1.5, 0.0, 2.0),
                Latents::dry("empty", 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        let wall_path = simulator
            .predict_path(
                &wall,
                &Point3::new(0.0, 0.0, 2.0),
                &Point3::new(3.0, 0.0, 2.0),
            )
            .unwrap();

        assert!(close(wall_path.time_s, soil_path.time_s, 1e-12));
        assert!(close(
            wall_path.attenuation_db,
            soil_path.attenuation_db,
            1e-12
        ));
    }

    fn transmission_measurement(length_m: f64, unit: &str) -> Measurement {
        Measurement::new(
            "croque-monsieur-test",
            Sensor::radar_transmission(FREQUENCY_HZ),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(5.0, 5.0, 0.0))],
            vec![Exposure::from_position(Point3::new(5.0, 5.0, -length_m))],
            Axis::regular_time(1, 1e-10).unwrap(),
            Data::new(1, 1, unit, vec![0.0], Origin::Simulation).unwrap(),
            Noise::robust(1e-10).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn simulator_announces_itself_correctly() {
        let simulator = simulator();
        assert_eq!(simulator.fidelity(), Fidelity::Analytic);
        assert_eq!(
            simulator.supported_physics(),
            vec![SensorPhysics::RadarTransmission]
        );
        assert!(simulator.name().contains("croque-monsieur"));
        assert!(!simulator.version().is_empty());
    }

    #[test]
    fn prediction_returns_first_arrival_time() {
        let scene = homogeneous_scene("soil_20");
        let measurement = transmission_measurement(3.0, "s");
        let prediction = simulator().predict(&scene, &measurement).unwrap();
        assert_eq!(prediction.origin, Origin::Simulation);
        assert_eq!(prediction.values.len(), 1);
        let expected = 3.0 * 20.0_f64.sqrt() / VACUUM_SPEED;
        assert!(close(prediction.values[0], expected, 1e-12));
    }

    #[test]
    fn prediction_also_returns_attenuation_in_decibels_on_request() {
        let scene = homogeneous_scene("wet_clay");
        let measurement = transmission_measurement(3.0, "dB");
        let prediction = simulator().predict(&scene, &measurement).unwrap();
        assert!(close(prediction.values[0], 74.0, 0.05));
    }

    #[test]
    fn reflection_measurement_is_rejected() {
        let scene = homogeneous_scene("soil_9");
        let mut measurement = transmission_measurement(3.0, "s");
        measurement.sensor = Sensor::radar_reflection(FREQUENCY_HZ);
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(
            error_est.to_string().contains("transmission"),
            "{}",
            error_est.to_string()
        );
    }

    #[test]
    fn unknown_unit_is_rejected() {
        let scene = homogeneous_scene("soil_9");
        let measurement = transmission_measurement(3.0, "V");
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("unit"), "{text}");
    }

    #[test]
    fn out_of_domain_frequency_is_rejected() {
        assert!(CroqueMonsieurSimulator::new(test_table(), 5e9).is_err());
        let scene = homogeneous_scene("soil_9");
        let mut measurement = transmission_measurement(3.0, "s");
        measurement.sensor = Sensor::radar_transmission(5e9);
        assert!(simulator().predict(&scene, &measurement).is_err());
    }

    #[test]
    fn trace_with_several_samples_is_rejected() {
        let scene = homogeneous_scene("soil_9");
        let mut measurement = transmission_measurement(3.0, "s");
        measurement.axis = Axis::regular_time(4, 1e-10).unwrap();
        measurement.data = Data::new(1, 4, "s", vec![0.0; 4], Origin::Simulation).unwrap();
        assert!(simulator().predict(&scene, &measurement).is_err());
    }

    #[test]
    fn metal_pipe_blocks_the_path() {
        let mut table = test_table();
        table.materials.insert(
            "cast-iron".to_string(),
            base::materials::Material {
                label: "cast-iron".to_string(),
                solid_permittivity: 1.0,
                solid_density: 7200.0,
                solid_conductivity: 1.0e7,
                typical_porosity: 0.0,
                archie_a: None,
                archie_m: None,
                archie_n: None,
                conductor: true,
                source: "test material".to_string(),
            },
        );
        let simulator = CroqueMonsieurSimulator::new(table, FREQUENCY_HZ).unwrap();

        let mut scene = homogeneous_scene("soil_9");
        scene
            .add_object(
                Object::new(
                    "pipe",
                    ObjectType::Utility,
                    Geometry::Cylinder {
                        radius_m: 0.1,
                        length_m: 20.0,
                    },
                    Point3::new(5.0, 5.0, -1.0),
                    Latents::dry("cast-iron", 0.0),
                )
                .unwrap(),
            )
            .unwrap();

        let error_est = simulator
            .predict_path(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0),
            )
            .unwrap_err();
        let message = error_est.to_string();
        assert!(message.contains("conductor blocks the path"), "{message}");
        assert!(message.contains("pipe"), "{message}");

        assert!(simulator
            .predict_path(
                &scene,
                &Point3::new(5.0, 7.0, 0.0),
                &Point3::new(5.0, 7.0, -3.0),
            )
            .is_ok());
    }

    #[test]
    fn material_missing_from_table_is_rejected() {
        let scene = homogeneous_scene("adamantium");
        assert!(simulator()
            .predict_path(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0)
            )
            .is_err());
    }

    #[test]
    fn cost_is_stated_for_each_measurement() {
        let measurement = transmission_measurement(3.0, "s");
        let cost = simulator().estimated_cost(&measurement);
        assert!(cost.seconds > 0.0);
        assert!(cost.memory_bytes > 0);
    }

    #[test]
    fn fixed_receiver_serves_all_traces() {
        let scene = homogeneous_scene("soil_9");
        let measurement = Measurement::new(
            "carts",
            Sensor::radar_transmission(FREQUENCY_HZ),
            Frame::france_example(),
            (0..3)
                .map(|i| Exposure::from_position(Point3::new(5.0 + f64::from(i), 5.0, 0.0)))
                .collect(),
            vec![Exposure::from_position(Point3::new(5.0, 5.0, -3.0))],
            Axis::regular_time(1, 1e-10).unwrap(),
            Data::new(3, 1, "s", vec![0.0; 3], Origin::Simulation).unwrap(),
            Noise::robust(1e-10).unwrap(),
        )
        .unwrap();
        let prediction = simulator().predict(&scene, &measurement).unwrap();
        assert_eq!(prediction.values.len(), 3);
        assert!(prediction.values[0] < prediction.values[1]);
        assert!(prediction.values[1] < prediction.values[2]);
    }
}
