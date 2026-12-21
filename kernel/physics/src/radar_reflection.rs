use base::error::{check_strictly_positive, GprError};
use base::frames::Point3;
use base::materials::MaterialTable;
use base::measurement::{Measurement, SensorPhysics};
use base::numbers::{Dual, Number};
use base::petrophysics::generic_properties;
use base::scene::Scene;
use base::simulator::{Cost, Domain, Fidelity, Prediction, Simulator};

use crate::croque_monsieur::{
    alpha_and_beta, TrackedVariable, DEFAULT_BUDGET_DB, DEFAULT_REFERENCE_DISTANCE_M,
    NEPERS_TO_DECIBELS,
};
use crate::rays::{split_path, Crossing};

pub fn reflection_coefficient<N: Number>(permittivity_above: N, permittivity_below: N) -> N {
    let root_above = permittivity_above.root();
    let root_below = permittivity_below.root();
    (root_above - root_below) / (root_above + root_below)
}

pub fn reflection_loss_db(coefficient: f64) -> f64 {
    let amplitude = coefficient.abs();
    if amplitude <= 0.0 {
        f64::INFINITY
    } else {
        -20.0 * amplitude.log10()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Reflection {
    pub interface_index: usize,
    pub depth_m: f64,
    pub forward_distance_m: f64,
    pub round_trip_time_s: f64,
    pub reflection_coefficient: f64,
    pub attenuation_db: f64,
    pub within_budget: bool,
    pub matter_above: String,
    pub matter_below: String,
}

impl Reflection {
    pub fn time_ns(&self) -> f64 {
        self.round_trip_time_s * 1e9
    }
}

#[derive(Debug, Clone)]
pub struct RadarReflectionSimulator {
    pub table: MaterialTable,
    pub frequency_hz: f64,
    pub budget_db: f64,
    pub distance_reference_m: f64,
    pub min_depth_m: f64,
}

struct ComputedLayer<N: Number> {
    length_m: f64,
    permittivity: N,
    attenuation_db_per_m: N,
    beta_rad_per_m: N,
    conductor: bool,
}

impl RadarReflectionSimulator {
    pub fn new(table: MaterialTable, frequency_hz: f64) -> Result<Self, GprError> {
        check_strictly_positive("frequency_hz", frequency_hz)?;
        let simulator = RadarReflectionSimulator {
            table,
            frequency_hz,
            budget_db: DEFAULT_BUDGET_DB,
            distance_reference_m: DEFAULT_REFERENCE_DISTANCE_M,
            min_depth_m: 0.0,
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

    pub fn under_roadway(self, min_depth_m: f64) -> Self {
        RadarReflectionSimulator {
            min_depth_m,
            ..self
        }
    }

    fn prepare<N, F>(
        &self,
        crossings: &[Crossing],
        count_latents: F,
    ) -> Result<Vec<ComputedLayer<N>>, GprError>
    where
        N: Number,
        F: Fn(&Crossing) -> (N, N, N),
    {
        let angular_frequency = std::f64::consts::TAU * self.frequency_hz;
        let domain = self.validity_domain();
        let mut layers = Vec::with_capacity(crossings.len());
        for crossing in crossings {
            crossing.latents.check()?;
            let material = self.table.material(&crossing.latents.material)?;
            let exponents = self.table.archie_exponents(material);
            let (porosity, saturation, salinity) = count_latents(crossing);
            let properties =
                generic_properties(porosity, saturation, salinity, material, exponents);

            if material.conductor {
                layers.push(ComputedLayer {
                    length_m: crossing.length_m,
                    permittivity: properties.permittivity,
                    attenuation_db_per_m: N::constant(0.0),
                    beta_rad_per_m: N::constant(0.0),
                    conductor: true,
                });
                continue;
            }

            let permittivity = properties.permittivity.value();
            if !domain.accepts_permittivity(permittivity) {
                return Err(GprError::out_of_domain(
                    &format!("permittivity of \"{}\"", crossing.matter),
                    permittivity,
                    "within the validity domain of the simulator",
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

            let (alpha, beta) = alpha_and_beta(
                properties.permittivity,
                properties.conductivity,
                angular_frequency,
            );
            layers.push(ComputedLayer {
                length_m: crossing.length_m,
                permittivity: properties.permittivity,
                attenuation_db_per_m: alpha * N::constant(NEPERS_TO_DECIBELS),
                beta_rad_per_m: beta,
                conductor: false,
            });
        }
        Ok(layers)
    }

    fn echo<N: Number>(
        &self,
        layers: &[ComputedLayer<N>],
        index: usize,
    ) -> Result<(N, N, N), GprError> {
        if index == 0 || index >= layers.len() {
            return Err(GprError::out_of_domain(
                "interface index",
                index as f64,
                &format!("between 1 and {}", layers.len().saturating_sub(1)),
            ));
        }
        let angular_frequency = std::f64::consts::TAU * self.frequency_hz;
        let two = N::constant(2.0);

        let mut forward_time = N::constant(0.0);
        let mut attenuation = N::constant(0.0);
        let mut forward_distance_m = 0.0;

        for (rank, layer) in layers.iter().enumerate().take(index) {
            let length = N::constant(layer.length_m);
            forward_time += length * layer.beta_rad_per_m / N::constant(angular_frequency);
            attenuation += two * length * layer.attenuation_db_per_m;
            forward_distance_m += layer.length_m;

            if rank > 0 {
                if layers[rank].conductor {
                    return Err(GprError::ConductorOnPath {
                        matter: format!("layer {rank}"),
                        distance_m: forward_distance_m,
                    });
                }
                let r = reflection_coefficient(
                    layers[rank - 1].permittivity,
                    layers[rank].permittivity,
                );
                let transmission = N::constant(1.0) - r * r;
                attenuation = attenuation
                    - N::constant(20.0) / N::constant(std::f64::consts::LN_10)
                        * transmission.logarithm();
            }
        }

        let r = if layers[index].conductor {
            N::constant(-1.0)
        } else {
            reflection_coefficient(layers[index - 1].permittivity, layers[index].permittivity)
        };
        let amplitude = if r.value() < 0.0 { -r } else { r };
        attenuation = attenuation
            - N::constant(20.0) / N::constant(std::f64::consts::LN_10) * amplitude.logarithm();

        let spreading_db = 20.0 * (2.0 * forward_distance_m / self.distance_reference_m).log10();
        attenuation += N::constant(spreading_db);

        Ok((two * forward_time, attenuation, r))
    }

    pub fn reflections(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
    ) -> Result<Vec<Reflection>, GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let layers = self.prepare::<f64, _>(&crossings, simple_latents)?;

        let total_length = departure.distance(arrival);
        let mut echoes = Vec::new();
        let mut forward_distance_m = 0.0;
        for index in 1..layers.len() {
            forward_distance_m += layers[index - 1].length_m;
            let (round_trip_time_s, attenuation_db, coefficient) = self.echo(&layers, index)?;
            let conductor_reached = layers[index].conductor;

            let fraction = forward_distance_m / total_length;
            let point = Point3::new(
                departure.x + fraction * (arrival.x - departure.x),
                departure.y + fraction * (arrival.y - departure.y),
                departure.z + fraction * (arrival.z - departure.z),
            );
            let depth_m = scene.inspected_surface.depth(&point)?;

            echoes.push(Reflection {
                interface_index: index,
                depth_m,
                forward_distance_m,
                round_trip_time_s,
                reflection_coefficient: coefficient,
                attenuation_db,
                within_budget: attenuation_db <= self.budget_db,
                matter_above: crossings[index - 1].matter.clone(),
                matter_below: crossings[index].matter.clone(),
            });
            if conductor_reached {
                break;
            }
        }
        Ok(echoes)
    }

    pub fn strongest_echo(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
    ) -> Result<Reflection, GprError> {
        let echoes = self.reflections(scene, departure, arrival)?;
        let window = self.min_depth_m;
        echoes
            .into_iter()
            .filter(|echo| echo.attenuation_db.is_finite())
            .filter(|echo| echo.depth_m >= window - 1e-3)
            .min_by(|a, b| a.attenuation_db.total_cmp(&b.attenuation_db))
            .ok_or_else(|| {
                GprError::MalformedFile(if window > 0.0 {
                    format!("no echo below {window:.2} m: nothing to reflect")
                } else {
                    "no boundary on this ray: nothing to reflect".to_string()
                })
            })
    }

    pub fn echo_with_derivative(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
        interface_index: usize,
        tracked_material: &str,
        variable: TrackedVariable,
    ) -> Result<(Dual, Dual), GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let layers = self.prepare::<Dual, _>(&crossings, |crossing| {
            dual_latents(crossing, tracked_material, variable)
        })?;
        let (time, attenuation, _) = self.echo(&layers, interface_index)?;
        Ok((time, attenuation))
    }
}

fn simple_latents(crossing: &Crossing) -> (f64, f64, f64) {
    (
        crossing.latents.porosity,
        crossing.latents.water_saturation,
        crossing.latents.salinity_g_per_liter,
    )
}

fn dual_latents(
    crossing: &Crossing,
    tracked_material: &str,
    variable: TrackedVariable,
) -> (Dual, Dual, Dual) {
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
}

impl Simulator for RadarReflectionSimulator {
    fn name(&self) -> &str {
        "analytic reflection radar"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn supported_physics(&self) -> Vec<SensorPhysics> {
        vec![SensorPhysics::RadarReflection]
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
            seconds: 1e-5 * traces as f64,
            memory_bytes: 8_192 * traces as u64,
        }
    }

    fn predict(&self, scene: &Scene, measurement: &Measurement) -> Result<Prediction, GprError> {
        measurement.check()?;
        if !self
            .supported_physics()
            .contains(&measurement.sensor.physics)
        {
            return Err(GprError::MalformedFile(format!(
                "this simulator only handles radar reflection, not \"{}\"",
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
                    "unit \"{other}\": this simulator predicts \"s\" (round-trip time of \
                     the strongest echo) or \"dB\" (its attenuation)"
                )));
            }
        };

        let simulator_at_frequency = RadarReflectionSimulator {
            table: self.table.clone(),
            frequency_hz: measurement.sensor.center_frequency_hz,
            budget_db: self.budget_db,
            distance_reference_m: self.distance_reference_m,
            min_depth_m: self.min_depth_m,
        };

        let background_m = scene.background.total_thickness_m();
        let trace_count = measurement.data.trace_count();
        let mut values = Vec::with_capacity(trace_count);
        for index in 0..trace_count {
            let transmitter =
                &measurement.transmitter_poses[index.min(measurement.transmitter_poses.len() - 1)];
            let normal = scene.inspected_surface.normal.normalize()?;
            let departure = transmitter.position;
            let arrival = Point3::new(
                departure.x + background_m * normal.x,
                departure.y + background_m * normal.y,
                departure.z + background_m * normal.z,
            );
            let echo = simulator_at_frequency.strongest_echo(scene, &departure, &arrival)?;
            if !echo.within_budget {
                return Err(GprError::OutOfRange {
                    attenuation_db: echo.attenuation_db,
                    budget_db: self.budget_db,
                    distance_m: 2.0 * echo.forward_distance_m,
                });
            }
            values.push(if requested_time {
                echo.round_trip_time_s
            } else {
                echo.attenuation_db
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
    use base::petrophysics::{Latents, WATER_PERMITTIVITY};
    use base::scene::{Background, Geometry, InspectedSurface, Layer, Object, ObjectType};
    use base::traceability::Origin;
    use base::units::VACUUM_SPEED;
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
        add("pit_9", 12.0, 0.0);
        add("concrete_6", 6.0, 0.0);
        add("pure_water", WATER_PERMITTIVITY, 0.0);
        add("wet_sand", 20.0, 5.057e-3);
        add("fill_silt", 12.0, 2.0115e-2);
        add("wet_clay", 20.0, 4.9203e-2);
        add("saline_clay", 25.0, 1.48222e-1);
        add("sand_pit", 26.474, 5.057e-3);
        add("fill_pit", 15.884, 2.0115e-2);
        add("clay_pit", 26.474, 4.9203e-2);
        add("saline_pit", 33.093, 1.48222e-1);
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

    fn simulator() -> RadarReflectionSimulator {
        RadarReflectionSimulator::new(test_table(), FREQUENCY_HZ).unwrap()
    }

    fn scene_with_target(soil: &str, target: Option<(&str, f64, f64)>) -> Scene {
        let mut scene = Scene::new(
            "reflection-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -13.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new(soil, 12.0, Latents::dry(soil, 0.0)).unwrap()
            ]),
        )
        .unwrap();
        if let Some((material, depth, thickness)) = target {
            scene
                .add_object(
                    Object::new(
                        "target",
                        ObjectType::Pit,
                        Geometry::Box {
                            half_x_m: 1.0,
                            half_y_m: 0.3,
                            half_z_m: thickness / 2.0,
                        },
                        Point3::new(5.0, 5.0, -depth),
                        Latents::dry(material, 0.0),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        scene
    }

    fn vertical_ray() -> (Point3, Point3) {
        (Point3::new(5.0, 5.0, 0.0), Point3::new(5.0, 5.0, -12.0))
    }

    fn scene_with_roadway() -> Scene {
        let mut scene = Scene::new(
            "roadway-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -13.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("concrete_6", 0.12, Latents::dry("concrete_6", 0.0)).unwrap(),
                Layer::new("soil_9", 0.25, Latents::dry("soil_9", 0.0)).unwrap(),
                Layer::new("pit_9", 11.63, Latents::dry("pit_9", 0.0)).unwrap(),
            ]),
        )
        .unwrap();
        scene
            .add_object(
                Object::new(
                    "target",
                    ObjectType::Coffin,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 0.3,
                        half_z_m: 0.25,
                    },
                    Point3::new(5.0, 5.0, -1.2),
                    Latents::dry("empty", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        scene
    }

    #[test]
    fn without_window_roadway_echo_masks_target() {
        let simulator = RadarReflectionSimulator::new(test_table(), FREQUENCY_HZ).unwrap();
        let scene = scene_with_roadway();
        let (departure, arrival) = vertical_ray();
        let echo = simulator
            .strongest_echo(&scene, &departure, &arrival)
            .unwrap();
        assert!(close(echo.depth_m, 0.12, 1e-9), "{}", echo.depth_m);
    }

    #[test]
    fn with_the_window_the_target_comes_out() {
        let simulator = RadarReflectionSimulator::new(test_table(), FREQUENCY_HZ)
            .unwrap()
            .under_roadway(0.40);
        let scene = scene_with_roadway();
        let (departure, arrival) = vertical_ray();
        let echo = simulator
            .strongest_echo(&scene, &departure, &arrival)
            .unwrap();
        assert!(close(echo.depth_m, 0.95, 1e-9), "{}", echo.depth_m);
        assert!(echo.round_trip_time_s > 0.0);
    }

    #[test]
    fn window_deeper_than_everything_is_explicit_refusal() {
        let simulator = RadarReflectionSimulator::new(test_table(), FREQUENCY_HZ)
            .unwrap()
            .under_roadway(50.0);
        let (departure, arrival) = vertical_ray();
        let error_est = simulator
            .strongest_echo(&scene_with_roadway(), &departure, &arrival)
            .unwrap_err();
        assert!(
            error_est.to_string().contains("no echo below 50.00 m"),
            "{error_est}"
        );
    }

    #[test]
    fn window_is_zero_by_default() {
        let simulator = RadarReflectionSimulator::new(test_table(), FREQUENCY_HZ).unwrap();
        assert_eq!(simulator.min_depth_m, 0.0);
    }

    #[test]
    fn air_water_reflection_coefficient_is_minus_zero_point_eight() {
        let r = reflection_coefficient(1.0, WATER_PERMITTIVITY);
        assert!(close(r, -0.799, 1e-3), "{r}");
    }

    #[test]
    fn air_concrete_reflection_coefficient_is_minus_zero_point_forty_two() {
        let r = reflection_coefficient(1.0, 6.0);
        assert!(close(r, -0.420, 1e-2), "{r}");
    }

    #[test]
    fn filled_pit_reflects_seven_percent_minus_twenty_three_decibels() {
        let r = reflection_coefficient(9.0, 12.0);
        assert!(close(r.abs(), 0.07, 0.05), "{r}");
        let loss = reflection_loss_db(r);
        assert!(close(loss, 23.0, 0.02), "{loss} dB");
    }

    #[test]
    fn two_identical_media_reflect_nothing() {
        assert_eq!(reflection_coefficient(9.0, 9.0), 0.0);
        assert!(reflection_loss_db(0.0).is_infinite());
    }

    #[test]
    fn reflection_coefficient_flips_sign_when_interface_is_reversed() {
        let forward = reflection_coefficient(9.0, 1.0);
        let reverse = reflection_coefficient(1.0, 9.0);
        assert!(close(forward, -reverse, 1e-15));
        assert!(forward > 0.0);
    }

    #[test]
    fn reflection_coefficient_stays_between_minus_one_and_one() {
        for (above, below) in [(1.0, 100.0), (100.0, 1.0), (9.0, 9.1), (80.1, 1.0)] {
            let r = reflection_coefficient(above, below);
            assert!(r.abs() <= 1.0, "R = {r}");
        }
    }

    #[test]
    fn reflector_at_two_meters_returns_echo_at_forty_nanoseconds() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let (departure, arrival) = vertical_ray();
        let echoes = simulator()
            .reflections(&scene, &departure, &arrival)
            .unwrap();
        let first_item = &echoes[0];
        assert!(close(first_item.depth_m, 1.75, 1e-9));
        let expected_ns = 2.0 * 1.75 * 3.0 / VACUUM_SPEED * 1e9;
        assert!(close(first_item.time_ns(), expected_ns, 1e-9));
        assert!(close(2.0 * 2.0 * 3.0 / VACUUM_SPEED * 1e9, 40.03, 1e-3));
    }

    #[test]
    fn echoes_arrive_in_depth_order() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let (departure, arrival) = vertical_ray();
        let echoes = simulator()
            .reflections(&scene, &departure, &arrival)
            .unwrap();
        assert_eq!(echoes.len(), 2, "top and bottom of the target");
        assert!(echoes[0].round_trip_time_s < echoes[1].round_trip_time_s);
        assert!(echoes[0].depth_m < echoes[1].depth_m);
        assert!(echoes[0].reflection_coefficient > 0.0);
        assert!(echoes[1].reflection_coefficient < 0.0);
    }

    #[test]
    fn ray_without_any_boundary_gives_no_echo() {
        let scene = scene_with_target("soil_9", None);
        let (departure, arrival) = vertical_ray();
        assert!(simulator()
            .reflections(&scene, &departure, &arrival)
            .unwrap()
            .is_empty());
        assert!(simulator()
            .strongest_echo(&scene, &departure, &arrival)
            .is_err());
    }

    #[test]
    fn two_meter_pit_budget_is_the_note_one() {
        for (soil, pit, note_total_db, pass) in [
            ("wet_sand", "sand_pit", 53.0, true),
            ("fill_silt", "fill_pit", 83.0, true),
            ("wet_clay", "clay_pit", 117.0, false),
            ("saline_clay", "saline_pit", 239.0, false),
        ] {
            let scene = scene_with_target(soil, Some((pit, 2.25, 0.5)));
            let (departure, arrival) = vertical_ray();
            let echoes = simulator()
                .reflections(&scene, &departure, &arrival)
                .unwrap();
            let echo = &echoes[0];
            assert!(close(echo.depth_m, 2.0, 1e-9));
            assert!(
                (echo.attenuation_db - note_total_db).abs() < 3.0,
                "{soil}: {:.1} dB versus {note_total_db} in the note",
                echo.attenuation_db
            );
            assert_eq!(
                echo.within_budget, pass,
                "{soil}: budget verdict differs from the note"
            );
        }
    }

    #[test]
    fn saline_clay_answers_out_of_range_in_reflection_too() {
        let scene = scene_with_target("saline_clay", Some(("saline_pit", 2.25, 0.5)));
        let measurement = reflection_measurement("s");
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(
            error_est.to_string().contains("out of range"),
            "{}",
            error_est.to_string()
        );
    }

    #[test]
    fn interface_above_costs_amplitude() {
        let (departure, arrival) = vertical_ray();

        let without = scene_with_target("soil_9", Some(("empty", 3.0, 0.5)));
        let echo_without = simulator()
            .strongest_echo(&without, &departure, &arrival)
            .unwrap();

        let mut with = Scene::new(
            "layers-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -13.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("concrete_6", 0.5, Latents::dry("concrete_6", 0.0)).unwrap(),
                Layer::new("soil_9", 11.5, Latents::dry("soil_9", 0.0)).unwrap(),
            ]),
        )
        .unwrap();
        with.add_object(
            Object::new(
                "target",
                ObjectType::Vault,
                Geometry::Box {
                    half_x_m: 1.0,
                    half_y_m: 0.3,
                    half_z_m: 0.25,
                },
                Point3::new(5.0, 5.0, -3.0),
                Latents::dry("empty", 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        let echoes = simulator()
            .reflections(&with, &departure, &arrival)
            .unwrap();
        let target_echo = echoes
            .iter()
            .find(|echo| echo.matter_below == "target")
            .unwrap();
        assert!(
            target_echo.attenuation_db > echo_without.attenuation_db,
            "{} versus {}",
            target_echo.attenuation_db,
            echo_without.attenuation_db
        );
    }

    #[test]
    fn metal_pipe_is_brightest_target() {
        let mut table = test_table();
        table.materials.insert(
            "cast-iron".to_string(),
            Material {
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
        let simulator = RadarReflectionSimulator::new(table, FREQUENCY_HZ).unwrap();

        let mut scene = scene_with_target("soil_9", Some(("empty", 2.5, 0.5)));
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

        let (departure, arrival) = vertical_ray();
        let echoes = simulator.reflections(&scene, &departure, &arrival).unwrap();

        let latest = echoes.last().unwrap();
        assert_eq!(latest.matter_below, "pipe");
        assert!(close(latest.reflection_coefficient, -1.0, 1e-12));
        assert!(close(
            reflection_loss_db(latest.reflection_coefficient),
            0.0,
            1e-9
        ));
        assert!(
            echoes.iter().all(|echo| echo.depth_m < 1.5),
            "an echo comes back from below the metal"
        );

        let strongest = simulator
            .strongest_echo(&scene, &departure, &arrival)
            .unwrap();
        assert_eq!(strongest.matter_below, "pipe");
    }

    #[test]
    fn echo_derivative_matches_finite_difference() {
        let simulator = simulator();
        let (departure, arrival) = vertical_ray();

        let build = |porosity: f64, saturation: f64| {
            let mut scene = Scene::new(
                "reflection-derivative-test",
                Frame::france_example(),
                InspectedSurface::soil(),
                Extent::new(Point3::new(-5.0, -5.0, -13.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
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
            .unwrap();
            scene
                .add_object(
                    Object::new(
                        "target",
                        ObjectType::Vault,
                        Geometry::Box {
                            half_x_m: 1.0,
                            half_y_m: 0.3,
                            half_z_m: 0.25,
                        },
                        Point3::new(5.0, 5.0, -2.0),
                        Latents::dry("empty", 0.0),
                    )
                    .unwrap(),
                )
                .unwrap();
            scene
        };

        for (variable, porosity, saturation) in [
            (TrackedVariable::Porosity, 0.30, 0.50),
            (TrackedVariable::WaterSaturation, 0.35, 0.60),
        ] {
            let scene = build(porosity, saturation);
            let (time, attenuation) = simulator
                .echo_with_derivative(&scene, &departure, &arrival, 1, "soil_9", variable)
                .unwrap();

            let initial_value = match variable {
                TrackedVariable::Porosity => porosity,
                _ => saturation,
            };
            let echo_de = |x: f64| {
                let scene = match variable {
                    TrackedVariable::Porosity => build(x, saturation),
                    _ => build(porosity, x),
                };
                let echoes = simulator.reflections(&scene, &departure, &arrival).unwrap();
                echoes[0].clone()
            };

            let finite_time =
                finite_difference_derivative(|x| echo_de(x).round_trip_time_s, initial_value);
            let finite_attenuation =
                finite_difference_derivative(|x| echo_de(x).attenuation_db, initial_value);

            assert!(
                close(time.derivative, finite_time, 1e-5),
                "{variable:?}: time {} versus {finite_time}",
                time.derivative
            );
            assert!(
                close(attenuation.derivative, finite_attenuation, 1e-5),
                "{variable:?}: attenuation {} versus {finite_attenuation}",
                attenuation.derivative
            );
        }
    }

    #[test]
    fn absurd_interface_index_is_rejected() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let (departure, arrival) = vertical_ray();
        for index in [0_usize, 99] {
            assert!(simulator()
                .echo_with_derivative(
                    &scene,
                    &departure,
                    &arrival,
                    index,
                    "soil_9",
                    TrackedVariable::Porosity
                )
                .is_err());
        }
    }

    #[test]
    fn wall_gives_same_echo_as_soil() {
        let simulator = simulator();

        let soil = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let (soil_start, soil_arrival) = vertical_ray();
        let soil_echo = simulator
            .strongest_echo(&soil, &soil_start, &soil_arrival)
            .unwrap();

        let mut wall = Scene::new(
            "wall-reflection-test",
            Frame::france_example(),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(-1.0, -5.0, -1.0), Point3::new(14.0, 5.0, 5.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "soil_9",
                12.0,
                Latents::dry("soil_9", 0.0),
            )
            .unwrap()]),
        )
        .unwrap();
        wall.add_object(
            Object::new(
                "target",
                ObjectType::WalledVoid,
                Geometry::Box {
                    half_x_m: 0.25,
                    half_y_m: 0.3,
                    half_z_m: 1.0,
                },
                Point3::new(2.0, 0.0, 2.0),
                Latents::dry("empty", 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        let wall_echo = simulator
            .strongest_echo(
                &wall,
                &Point3::new(0.0, 0.0, 2.0),
                &Point3::new(12.0, 0.0, 2.0),
            )
            .unwrap();

        assert!(close(
            wall_echo.round_trip_time_s,
            soil_echo.round_trip_time_s,
            1e-12
        ));
        assert!(close(
            wall_echo.attenuation_db,
            soil_echo.attenuation_db,
            1e-12
        ));
    }

    fn reflection_measurement(unit: &str) -> Measurement {
        Measurement::new(
            "reflection-test-profile",
            Sensor::radar_reflection(FREQUENCY_HZ),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(5.0, 5.0, 0.0))],
            vec![Exposure::from_position(Point3::new(5.2, 5.0, 0.0))],
            Axis::regular_time(1, 1e-10).unwrap(),
            Data::new(1, 1, unit, vec![0.0], Origin::Simulation).unwrap(),
            Noise::robust(1e-3).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn simulator_announces_itself_correctly() {
        let simulator = simulator();
        assert_eq!(simulator.fidelity(), Fidelity::Analytic);
        assert_eq!(
            simulator.supported_physics(),
            vec![SensorPhysics::RadarReflection]
        );
        assert!(simulator.name().contains("reflection"));
        assert!(
            simulator
                .estimated_cost(&reflection_measurement("s"))
                .seconds
                > 0.0
        );
    }

    #[test]
    fn prediction_returns_round_trip_time_of_strongest_echo() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let prediction = simulator()
            .predict(&scene, &reflection_measurement("s"))
            .unwrap();
        assert_eq!(prediction.origin, Origin::Simulation);
        let expected = 2.0 * 1.75 * 3.0 / VACUUM_SPEED;
        assert!(close(prediction.values[0], expected, 1e-9));
    }

    #[test]
    fn prediction_also_returns_attenuation_in_decibels() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let prediction = simulator()
            .predict(&scene, &reflection_measurement("dB"))
            .unwrap();
        let spreading = 20.0 * (3.5_f64 / 0.30).log10();
        let reflection = reflection_loss_db(reflection_coefficient(9.0, 1.0));
        assert!(close(prediction.values[0], spreading + reflection, 1e-9));
    }

    #[test]
    fn transmission_measurement_is_rejected() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let mut measurement = reflection_measurement("s");
        measurement.sensor = Sensor::radar_transmission(FREQUENCY_HZ);
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(error_est.to_string().contains("reflection"), "{error_est}");
    }

    #[test]
    fn unknown_unit_is_rejected() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let error_est = simulator()
            .predict(&scene, &reflection_measurement("V"))
            .unwrap_err();
        assert!(error_est.to_string().contains("unit"), "{error_est}");
    }

    #[test]
    fn out_of_domain_frequency_is_rejected() {
        assert!(RadarReflectionSimulator::new(test_table(), 5e9).is_err());
    }

    #[test]
    fn multi_trace_profile_is_predicted_trace_by_trace() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let measurement = Measurement::new(
            "profile",
            Sensor::radar_reflection(FREQUENCY_HZ),
            Frame::france_example(),
            (0..3)
                .map(|i| Exposure::from_position(Point3::new(5.0 + f64::from(i) * 0.1, 5.0, 0.0)))
                .collect(),
            vec![Exposure::from_position(Point3::new(5.2, 5.0, 0.0))],
            Axis::regular_time(1, 1e-10).unwrap(),
            Data::new(3, 1, "s", vec![0.0; 3], Origin::Simulation).unwrap(),
            Noise::robust(1e-3).unwrap(),
        )
        .unwrap();
        let prediction = simulator().predict(&scene, &measurement).unwrap();
        assert_eq!(prediction.values.len(), 3);
        for value in &prediction.values {
            assert!(close(*value, prediction.values[0], 1e-12));
            assert!(*value > 0.0);
        }
    }

    #[test]
    fn trace_seeing_no_boundary_is_flagged() {
        let scene = scene_with_target("soil_9", Some(("empty", 2.0, 0.5)));
        let measurement = Measurement::new(
            "off-target",
            Sensor::radar_reflection(FREQUENCY_HZ),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(9.0, 9.0, 0.0))],
            vec![Exposure::from_position(Point3::new(9.2, 9.0, 0.0))],
            Axis::regular_time(1, 1e-10).unwrap(),
            Data::new(1, 1, "s", vec![0.0], Origin::Simulation).unwrap(),
            Noise::robust(1e-3).unwrap(),
        )
        .unwrap();
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(
            error_est.to_string().contains("nothing to reflect"),
            "{error_est}"
        );
    }
}
