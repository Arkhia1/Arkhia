use base::error::{check_positive, check_strictly_positive, GprError};
use base::frames::Point3;
use base::materials::MaterialTable;
use base::measurement::{Measurement, SensorPhysics};
use base::numbers::{Dual, Number};
use base::petrophysics::generic_properties;
use base::scene::Scene;
use base::simulator::{Cost, Domain, Fidelity, Prediction, Simulator};

use crate::croque_monsieur::TrackedVariable;
use crate::rays::{split_path, Crossing};

pub const MUON_MASS_GEV: f64 = 0.105_66;

pub const MAX_ENERGY_GEV: f64 = 1e4;

pub const MIN_VALIDATED_MOMENTUM_GEV: f64 = 0.576;

const STANDARD_ROCK_RANGE: [(f64, f64); 39] = [
    (0.010, 0.8400),
    (0.020, 2.854),
    (0.030, 5.687),
    (0.050, 13.05),
    (0.070, 21.92),
    (0.100, 36.95),
    (0.140, 58.78),
    (0.200, 93.31),
    (0.300, 152.3),
    (0.400, 211.4),
    (0.500, 270.0),
    (0.700, 385.2),
    (1.0, 553.4),
    (1.4, 771.2),
    (2.0, 1088.0),
    (3.0, 1599.0),
    (5.0, 2581.0),
    (7.0, 3531.0),
    (10.0, 4920.0),
    (14.0, 6724.0),
    (20.0, 9360.0),
    (30.0, 13620.0),
    (50.0, 21800.0),
    (70.0, 29630.0),
    (100.0, 40840.0),
    (140.0, 54950.0),
    (200.0, 74590.0),
    (300.0, 104100.0),
    (400.0, 130200.0),
    (500.0, 153800.0),
    (700.0, 194800.0),
    (1000.0, 245300.0),
    (1400.0, 299100.0),
    (2000.0, 361700.0),
    (3000.0, 438500.0),
    (4000.0, 495900.0),
    (5000.0, 541600.0),
    (7000.0, 612000.0),
    (10000.0, 688100.0),
];

pub fn vertical_energy_spectrum(energy_gev: f64) -> f64 {
    let e = energy_gev;
    0.14 * (e * (1.0 + 3.64 / e)).powf(-2.7)
        * (1.0 / (1.0 + 1.1 * e / 115.0) + 0.054 / (1.0 + 1.1 * e / 850.0))
}

pub fn vertical_differential_flux(momentum_gev: f64) -> f64 {
    let energy = momentum_energy(momentum_gev);
    vertical_energy_spectrum(energy) * momentum_gev / energy
}

pub fn reyna_vertical_differential_flux(momentum_gev: f64) -> f64 {
    const C: [f64; 5] = [0.002_53, 0.245_5, 1.288, -0.255_5, 0.020_9];
    let l = momentum_gev.log10();
    C[0] * momentum_gev.powf(-(C[1] + C[2] * l + C[3] * l * l + C[4] * l * l * l))
}

fn momentum_energy(momentum_gev: f64) -> f64 {
    (momentum_gev * momentum_gev + MUON_MASS_GEV * MUON_MASS_GEV).sqrt()
}

fn kinetic_energy_and_stopping_power(mass_g_per_cm2: f64) -> Option<(f64, f64)> {
    let (t0, r0) = STANDARD_ROCK_RANGE[0];
    if mass_g_per_cm2 <= r0 {
        return Some((t0 * mass_g_per_cm2 / r0, t0 / r0));
    }
    STANDARD_ROCK_RANGE
        .windows(2)
        .find(|segment| mass_g_per_cm2 <= segment[1].1)
        .map(|segment| {
            let ((t0, r0), (t1, r1)) = (segment[0], segment[1]);
            let slope = (r1 / r0).ln() / (t1 / t0).ln();
            let kinetic = t0 * (mass_g_per_cm2 / r0).powf(1.0 / slope);
            (kinetic, kinetic / (slope * mass_g_per_cm2))
        })
}

pub fn min_kinetic_energy_gev(areal_mass_g_per_cm2: f64) -> f64 {
    kinetic_energy_and_stopping_power(areal_mass_g_per_cm2)
        .map_or(f64::INFINITY, |(kinetic, _)| kinetic)
}

pub fn min_momentum_gev(areal_mass_g_per_cm2: f64) -> f64 {
    let kinetic = min_kinetic_energy_gev(areal_mass_g_per_cm2);
    (kinetic * (kinetic + 2.0 * MUON_MASS_GEV)).sqrt()
}

fn integrate_spectrum(departure: f64, arrival: f64, points: usize) -> f64 {
    if departure >= arrival {
        return 0.0;
    }
    let count = points.max(3);
    let (ln_start, ln_arrival) = (departure.ln(), arrival.ln());
    let step = (ln_arrival - ln_start) / (count as f64 - 1.0);
    let total: f64 = (0..count)
        .map(|index| {
            let energy = (ln_start + index as f64 * step).exp();
            let weight = if index == 0 || index == count - 1 {
                0.5
            } else {
                1.0
            };
            weight * vertical_energy_spectrum(energy) * energy
        })
        .sum();
    total * step * 1e4
}

pub fn flux_beyond(areal_mass_g_per_cm2: f64, points: usize) -> Result<f64, GprError> {
    check_positive("areal_mass_g_per_cm2", areal_mass_g_per_cm2)?;
    let departure = MUON_MASS_GEV + min_kinetic_energy_gev(areal_mass_g_per_cm2);
    Ok(integrate_spectrum(departure, MAX_ENERGY_GEV, points))
}

pub fn out_of_domain_share(areal_mass_g_per_cm2: f64, points: usize) -> Result<f64, GprError> {
    let total = flux_beyond(areal_mass_g_per_cm2, points)?;
    let departure = MUON_MASS_GEV + min_kinetic_energy_gev(areal_mass_g_per_cm2);
    let floor = momentum_energy(MIN_VALIDATED_MOMENTUM_GEV);
    if total <= 0.0 || departure >= floor {
        return Ok(0.0);
    }
    Ok(integrate_spectrum(departure, floor, points) / total)
}

pub fn flux_derivative_wrt_mass(areal_mass_g_per_cm2: f64) -> Result<f64, GprError> {
    check_positive("areal_mass_g_per_cm2", areal_mass_g_per_cm2)?;
    let derivative = match kinetic_energy_and_stopping_power(areal_mass_g_per_cm2) {
        Some((kinetic, stopping_power)) if MUON_MASS_GEV + kinetic < MAX_ENERGY_GEV => {
            -vertical_energy_spectrum(MUON_MASS_GEV + kinetic) * stopping_power * 1e4
        }
        _ => 0.0,
    };
    Ok(derivative)
}

#[derive(Debug, Clone, PartialEq)]
pub struct MuonTransmission {
    pub length_m: f64,
    pub areal_mass_g_per_cm2: f64,
    pub min_momentum_gev: f64,
    pub flux_per_m2_s_sr: f64,
    pub ratio_to_surface: f64,
    pub out_of_domain_share: f64,
    pub muons_per_second: f64,
    pub exposure_time_s: f64,
    pub crossings: Vec<Crossing>,
}

impl MuonTransmission {
    pub fn exposure_time_h(&self) -> f64 {
        self.exposure_time_s / 3600.0
    }
}

#[derive(Debug, Clone)]
pub struct MuonSimulator {
    pub table: MaterialTable,
    pub detector_area_m2: f64,
    pub solid_angle_sr: f64,
    pub targeted_muons: f64,
    pub max_duration_s: f64,
    pub points_integration: usize,
}

impl MuonSimulator {
    pub fn new(table: MaterialTable) -> Self {
        MuonSimulator {
            table,
            detector_area_m2: 1.0,
            solid_angle_sr: 0.03,
            targeted_muons: 1e4,
            max_duration_s: 30.0 * 24.0 * 3600.0,
            points_integration: 6000,
        }
    }

    pub fn flux_de_surface(&self) -> Result<f64, GprError> {
        flux_beyond(0.0, self.points_integration)
    }

    fn areal_mass<N, F>(&self, crossings: &[Crossing], count_latents: F) -> Result<N, GprError>
    where
        N: Number,
        F: Fn(&Crossing) -> (N, N, N),
    {
        let mut mass = N::constant(0.0);
        for crossing in crossings {
            crossing.latents.check()?;
            let material = self.table.material(&crossing.latents.material)?;
            let exponents = self.table.archie_exponents(material);
            let (porosity, saturation, salinity) = count_latents(crossing);
            let properties =
                generic_properties(porosity, saturation, salinity, material, exponents);
            mass += properties.density * N::constant(crossing.length_m * 0.1);
        }
        Ok(mass)
    }

    pub fn exposure_time_s(&self, flux_per_m2_s_sr: f64) -> Result<f64, GprError> {
        check_strictly_positive("detector_area_m2", self.detector_area_m2)?;
        check_strictly_positive("solid_angle_sr", self.solid_angle_sr)?;
        check_strictly_positive("targeted_muons", self.targeted_muons)?;
        let per_second = flux_per_m2_s_sr * self.detector_area_m2 * self.solid_angle_sr;
        if per_second <= 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(self.targeted_muons / per_second)
    }

    pub fn transmit(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
    ) -> Result<MuonTransmission, GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let areal_mass_g_per_cm2 = self.areal_mass::<f64, _>(&crossings, simple_latents)?;
        let flux_per_m2_s_sr = flux_beyond(areal_mass_g_per_cm2, self.points_integration)?;
        let flux_surface = self.flux_de_surface()?;
        Ok(MuonTransmission {
            length_m: departure.distance(arrival),
            areal_mass_g_per_cm2,
            min_momentum_gev: min_momentum_gev(areal_mass_g_per_cm2),
            flux_per_m2_s_sr,
            ratio_to_surface: flux_per_m2_s_sr / flux_surface,
            out_of_domain_share: out_of_domain_share(
                areal_mass_g_per_cm2,
                self.points_integration,
            )?,
            muons_per_second: flux_per_m2_s_sr * self.detector_area_m2 * self.solid_angle_sr,
            exposure_time_s: self.exposure_time_s(flux_per_m2_s_sr)?,
            crossings,
        })
    }

    pub fn transmit_with_derivative(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
        tracked_material: &str,
        variable: TrackedVariable,
    ) -> Result<(Dual, Dual), GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let mass = self.areal_mass::<Dual, _>(&crossings, |crossing| {
            dual_latents(crossing, tracked_material, variable)
        })?;
        let flux = Dual {
            value: flux_beyond(mass.value, self.points_integration)?,
            derivative: flux_derivative_wrt_mass(mass.value)? * mass.derivative,
        };
        Ok((mass, flux))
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

impl Simulator for MuonSimulator {
    fn name(&self) -> &str {
        "muons in transmission, analytic"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn supported_physics(&self) -> Vec<SensorPhysics> {
        vec![SensorPhysics::Muons]
    }

    fn fidelity(&self) -> Fidelity {
        Fidelity::Analytic
    }

    fn validity_domain(&self) -> Domain {
        Domain {
            min_permittivity: 1.0,
            max_permittivity: 100.0,
            max_conductivity: f64::INFINITY,
            min_frequency_hz: 0.0,
            max_frequency_hz: 0.0,
            max_depth_m: 1000.0,
        }
    }

    fn estimated_cost(&self, measurement: &Measurement) -> Cost {
        let traces = measurement.data.trace_count().max(1);
        Cost {
            seconds: 4e-4 * traces as f64,
            memory_bytes: 96_000 * traces as u64,
        }
    }

    fn predict(&self, scene: &Scene, measurement: &Measurement) -> Result<Prediction, GprError> {
        measurement.check()?;
        if !self
            .supported_physics()
            .contains(&measurement.sensor.physics)
        {
            return Err(GprError::MalformedFile(format!(
                "this simulator only handles muons, not \"{}\"",
                measurement.sensor.physics.label()
            )));
        }
        if measurement.data.sample_count() != 1 {
            return Err(GprError::InconsistentShape {
                shape: measurement.data.shape.clone(),
                values: 1,
            });
        }

        let trace_count = measurement.data.trace_count();
        let mut values = Vec::with_capacity(trace_count);
        let mut out_of_domain_share = 0.0_f64;
        for index in 0..trace_count {
            let transmitter =
                &measurement.transmitter_poses[index.min(measurement.transmitter_poses.len() - 1)];
            let receiver =
                &measurement.receiver_poses[index.min(measurement.receiver_poses.len() - 1)];
            let transmission = self.transmit(scene, &transmitter.position, &receiver.position)?;
            if transmission.exposure_time_s > self.max_duration_s {
                return Err(GprError::ExposureTooLong {
                    days: transmission.exposure_time_s / 86_400.0,
                    max_days: self.max_duration_s / 86_400.0,
                });
            }
            let value = match measurement.data.unit.as_str() {
                "1/m2/s/sr" => transmission.flux_per_m2_s_sr,
                "s" => transmission.exposure_time_s,
                "kg/m2" => transmission.areal_mass_g_per_cm2 * 10.0,
                other => {
                    return Err(GprError::MalformedFile(format!(
                        "unit \"{other}\": this simulator predicts \"1/m2/s/sr\" (flux), \
                         \"s\" (exposure time) or \"kg/m2\" (crossed mass)"
                    )));
                }
            };
            if measurement.data.unit != "kg/m2" {
                out_of_domain_share = out_of_domain_share.max(transmission.out_of_domain_share);
            }
            values.push(value);
        }

        let mut prediction = Prediction::new(
            measurement.data.shape.clone(),
            &measurement.data.unit,
            values,
            self.fidelity(),
        )?;
        prediction.out_of_domain_share = out_of_domain_share;
        Ok(prediction)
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

    fn close(a: f64, b: f64, relative_tolerance: f64) -> bool {
        (a - b).abs() <= relative_tolerance * b.abs().max(1e-300)
    }

    fn test_table() -> MaterialTable {
        let mut materials = BTreeMap::new();
        let mut add = |key: &str, density: f64| {
            materials.insert(
                key.to_string(),
                Material {
                    label: key.to_string(),
                    solid_permittivity: 6.0,
                    solid_density: density,
                    solid_conductivity: 0.0,
                    typical_porosity: 0.0,
                    archie_a: None,
                    archie_m: None,
                    archie_n: None,
                    conductor: false,
                    source: "test material, not a measurement".to_string(),
                },
            );
        };
        add("earth_180", 1800.0);
        add("rock_230", 2300.0);
        add("rock_250", 2500.0);
        add("empty", 1.2);
        add("porous_earth", 2650.0);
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

    fn simulator() -> MuonSimulator {
        MuonSimulator::new(test_table())
    }

    fn scene(material: &str, thickness_m: f64) -> Scene {
        Scene::new(
            "muon-test",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(
                Point3::new(-5.0, -5.0, -(thickness_m + 1.0)),
                Point3::new(15.0, 15.0, 1.0),
            )
            .unwrap(),
            Background::from_layers(vec![Layer::new(
                material,
                thickness_m,
                Latents::dry(material, 0.0),
            )
            .unwrap()]),
        )
        .unwrap()
    }

    fn transmission(material: &str, depth_m: f64) -> MuonTransmission {
        simulator()
            .transmit(
                &scene(material, depth_m + 1.0),
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -depth_m),
            )
            .unwrap()
    }

    const BESS_TEV: [(f64, f64); 9] = [
        (0.599, 25.9),
        (1.01, 21.6),
        (1.46, 17.39),
        (1.97, 13.69),
        (2.46, 10.93),
        (3.08, 8.31),
        (3.85, 6.07),
        (4.47, 4.85),
        (5.18, 3.77),
    ];

    fn gap_to_bess(spectrum: fn(f64) -> f64, momentum: f64, measurement: f64) -> f64 {
        spectrum(momentum) * 1e4 / measurement - 1.0
    }

    #[test]
    fn spectrum_matches_bess_tev_measurement() {
        for (momentum, measurement) in BESS_TEV {
            let gap = gap_to_bess(vertical_differential_flux, momentum, measurement);
            let tolerance = if momentum >= 1.0 { 0.07 } else { 0.15 };
            assert!(gap.abs() < tolerance, "at {momentum} GeV/c: {gap:+.3}");
        }
    }

    #[test]
    fn new_spectrum_is_closer_to_bess_than_reyna() {
        for (momentum, measurement) in BESS_TEV.into_iter().filter(|(p, _)| *p >= 1.0) {
            let new = gap_to_bess(vertical_differential_flux, momentum, measurement);
            let old = gap_to_bess(reyna_vertical_differential_flux, momentum, measurement);
            assert!(new.abs() < old.abs(), "at {momentum} GeV/c");
            assert!(old > 0.15, "at {momentum} GeV/c: {old:+.3}");
        }
    }

    #[test]
    fn reyna_spectrum_equals_its_first_coefficient_at_one_gev() {
        assert!(close(reyna_vertical_differential_flux(1.0), 2.53e-3, 1e-12));
    }

    #[test]
    fn spectrum_matches_lab_oracle() {
        assert!(close(vertical_differential_flux(1.0), 2.299_221_9e-3, 1e-7));
        assert!(close(vertical_energy_spectrum(1.0), 2.319_634_1e-3, 1e-7));
    }

    #[test]
    fn spectrum_decreases_with_momentum_beyond_measured_domain() {
        let mut previous = f64::INFINITY;
        for momentum in [0.6, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0] {
            let value = vertical_differential_flux(momentum);
            assert!(value < previous && value > 0.0, "at {momentum} GeV/c");
            previous = value;
        }
    }

    #[test]
    fn surface_flux_is_shukla_and_sankrith() {
        let flux = simulator().flux_de_surface().unwrap();
        assert!(close(flux, 88.420_5, 1e-4), "{flux}");
        assert!((flux - 88.0).abs() < 2.0 * 2.4);
    }

    #[test]
    fn range_recovers_pdg_table_nodes() {
        for (kinetic, range) in STANDARD_ROCK_RANGE {
            assert!(close(min_kinetic_energy_gev(range), kinetic, 1e-12));
        }
    }

    #[test]
    fn one_gev_per_c_needs_498_g_per_cm2_not_409() {
        assert!(close(min_momentum_gev(497.9), 1.0, 2e-3));
    }

    #[test]
    fn nothing_to_cross_needs_no_energy() {
        assert_eq!(min_kinetic_energy_gev(0.0), 0.0);
        assert_eq!(min_momentum_gev(0.0), 0.0);
    }

    #[test]
    fn beyond_the_table_no_muon_gets_through() {
        assert_eq!(min_kinetic_energy_gev(1e6), f64::INFINITY);
        assert_eq!(flux_beyond(1e6, 600).unwrap(), 0.0);
        assert_eq!(flux_derivative_wrt_mass(1e6).unwrap(), 0.0);
    }

    #[test]
    fn flux_decreases_with_depth_between_zero_and_five_meters_of_soil() {
        let mut previous = f64::INFINITY;
        for centimeters in (0..=500).step_by(10) {
            let mass = centimeters as f64 * 0.2;
            let flux = flux_beyond(mass, 2000).unwrap();
            assert!(flux < previous, "at {centimeters} cm: {flux}");
            previous = flux;
        }
    }

    #[test]
    fn extrapolated_share_is_returned_and_vanishes_inside_measured_domain() {
        assert!(close(out_of_domain_share(0.0, 6000).unwrap(), 0.1921, 1e-2));
        assert!(close(
            transmission("earth_180", 1.0).out_of_domain_share,
            0.0549,
            1e-2
        ));
        assert_eq!(transmission("earth_180", 3.0).out_of_domain_share, 0.0);
    }

    #[test]
    fn transmitted_fluxes_match_oracle() {
        for (mass, expected) in [
            (100.0, 80.228_58),
            (409.0, 64.183_20),
            (540.0, 58.644_80),
            (1000.0, 43.544_97),
            (1800.0, 27.842_58),
            (6900.0, 4.910_662),
            (25000.0, 0.405_371_4),
        ] {
            let flux = flux_beyond(mass, 6000).unwrap();
            assert!(
                close(flux, expected, 1e-5),
                "at {mass} g/cm2: {flux:.6} versus {expected}"
            );
        }
    }

    #[test]
    fn exposure_times_match_oracle() {
        let simulator = simulator();
        for (mass, expected_hours) in [
            (540.0, 1.578_871),
            (6900.0, 18.855_42),
            (25000.0, 228.414_2),
        ] {
            let flux = flux_beyond(mass, 6000).unwrap();
            let hours = simulator.exposure_time_s(flux).unwrap() / 3600.0;
            assert!(
                close(hours, expected_hours, 1e-5),
                "at {mass} g/cm2: {hours:.4} h versus {expected_hours}"
            );
        }
    }

    #[test]
    fn three_meters_of_earth_weigh_five_hundred_forty() {
        let transmission = transmission("earth_180", 3.0);
        assert!(close(transmission.areal_mass_g_per_cm2, 540.0, 1e-12));
        assert!(close(transmission.flux_per_m2_s_sr, 58.644_80, 1e-5));
        assert!(close(transmission.ratio_to_surface, 0.663_248_8, 1e-5));
    }

    #[test]
    fn thirty_meters_of_rock_give_the_note_mass() {
        let transmission = transmission("rock_230", 30.0);
        assert!(close(transmission.areal_mass_g_per_cm2, 6900.0, 1e-12));
        assert!(close(transmission.exposure_time_h(), 18.855_42, 1e-5));
    }

    #[test]
    fn only_available_power_is_area_times_time() {
        let mut large = simulator();
        large.detector_area_m2 = 2.0;
        let flux = flux_beyond(540.0, 6000).unwrap();
        let small_time = simulator().exposure_time_s(flux).unwrap();
        let large_time = large.exposure_time_s(flux).unwrap();
        assert!(close(large_time, small_time / 2.0, 1e-12));
    }

    #[test]
    fn zero_area_detector_is_rejected() {
        let mut bad = simulator();
        bad.detector_area_m2 = 0.0;
        assert!(bad.exposure_time_s(63.16).is_err());
        let mut bad = simulator();
        bad.solid_angle_sr = 0.0;
        assert!(bad.exposure_time_s(63.16).is_err());
    }

    #[test]
    fn vault_lets_more_muons_through() {
        let mut with = scene("earth_180", 5.0);
        with.add_object(
            Object::new(
                "vault",
                ObjectType::Vault,
                Geometry::Box {
                    half_x_m: 1.0,
                    half_y_m: 1.0,
                    half_z_m: 0.5,
                },
                Point3::new(5.0, 5.0, -1.5),
                Latents::dry("empty", 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        let departure = Point3::new(5.0, 5.0, 0.0);
        let arrival = Point3::new(5.0, 5.0, -3.0);
        let transmission_with = simulator().transmit(&with, &departure, &arrival).unwrap();
        let transmission_without = transmission("earth_180", 3.0);

        assert!(close(
            transmission_without.areal_mass_g_per_cm2 - transmission_with.areal_mass_g_per_cm2,
            180.0,
            1e-3
        ));
        assert!(transmission_with.flux_per_m2_s_sr > transmission_without.flux_per_m2_s_sr);
        assert!(transmission_with.exposure_time_s < transmission_without.exposure_time_s);
    }

    #[test]
    fn flux_decreases_as_mass_increases() {
        let mut previous = f64::INFINITY;
        for mass in [0.0, 100.0, 540.0, 1800.0, 6900.0, 25000.0] {
            let flux = flux_beyond(mass, 2000).unwrap();
            assert!(flux <= previous, "at {mass} g/cm2");
            previous = flux;
        }
    }

    #[test]
    fn negative_mass_is_rejected() {
        assert!(flux_beyond(-1.0, 6000).is_err());
        assert!(flux_derivative_wrt_mass(-1.0).is_err());
    }

    #[test]
    fn analytic_flux_derivative_matches_finite_difference() {
        for mass in [0.5, 100.0, 300.0, 540.0, 1800.0, 6900.0] {
            let analytic = flux_derivative_wrt_mass(mass).unwrap();
            let finite = finite_difference_derivative(|x| flux_beyond(x, 60000).unwrap(), mass);
            assert!(
                close(analytic, finite, 1e-3),
                "at {mass} g/cm2: {analytic:.6e} versus {finite:.6e}"
            );
            assert!(analytic < 0.0);
        }
    }

    #[test]
    fn at_a_node_derivative_takes_left_segment_and_jumps_three_percent() {
        let node = 553.4;
        let left = flux_derivative_wrt_mass(node - 1e-6).unwrap();
        let on = flux_derivative_wrt_mass(node).unwrap();
        let right = flux_derivative_wrt_mass(node + 1e-6).unwrap();
        assert!(close(on, left, 1e-6));
        let jump = (right / left - 1.0).abs();
        assert!(jump > 0.02 && jump < 0.04, "jump {jump:.4}");
    }

    #[test]
    fn derivative_stays_finite_and_negative_at_zero_mass() {
        let derivative = flux_derivative_wrt_mass(0.0).unwrap();
        assert!(derivative.is_finite() && derivative < 0.0, "{derivative}");
    }

    #[test]
    fn flux_derivative_wrt_latents_matches_finite_difference() {
        let simulator = simulator();
        let departure = Point3::new(5.0, 5.0, 0.0);
        let arrival = Point3::new(5.0, 5.0, -3.0);

        let build = |porosity: f64| {
            Scene::new(
                "muon-derivative-test",
                Frame::france_example(),
                InspectedSurface::soil(),
                Extent::new(Point3::new(-5.0, -5.0, -6.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
                Background::from_layers(vec![Layer::new(
                    "earth",
                    5.0,
                    Latents::wet("porous_earth", porosity, 0.5),
                )
                .unwrap()]),
            )
            .unwrap()
        };

        let porosity = 0.30;
        let scene = build(porosity);
        let (mass, flux) = simulator
            .transmit_with_derivative(
                &scene,
                &departure,
                &arrival,
                "porous_earth",
                TrackedVariable::Porosity,
            )
            .unwrap();

        let finite_mass = finite_difference_derivative(
            |x| {
                simulator
                    .transmit(&build(x), &departure, &arrival)
                    .unwrap()
                    .areal_mass_g_per_cm2
            },
            porosity,
        );
        let finite_flux = finite_difference_derivative(
            |x| {
                simulator
                    .transmit(&build(x), &departure, &arrival)
                    .unwrap()
                    .flux_per_m2_s_sr
            },
            porosity,
        );
        assert!(close(mass.derivative, finite_mass, 1e-5));
        assert!(close(flux.derivative, finite_flux, 1e-3));
        assert!(mass.derivative < 0.0);
        assert!(flux.derivative > 0.0);
    }

    #[test]
    fn wall_gives_same_mass_as_soil() {
        let soil = transmission("rock_250", 3.0).areal_mass_g_per_cm2;
        let wall = Scene::new(
            "wall-muons",
            Frame::france_example(),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(-1.0, -5.0, -1.0), Point3::new(6.0, 5.0, 4.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("rock", 4.0, Latents::dry("rock_250", 0.0)).unwrap()
            ]),
        )
        .unwrap();
        let wall_mass = simulator()
            .transmit(
                &wall,
                &Point3::new(0.0, 0.0, 2.0),
                &Point3::new(3.0, 0.0, 2.0),
            )
            .unwrap()
            .areal_mass_g_per_cm2;
        assert!(close(wall_mass, soil, 1e-12));
    }

    fn muon_measurement(unit: &str, depth_m: f64) -> Measurement {
        let mut sensor = Sensor::radar_reflection(0.0);
        sensor.physics = SensorPhysics::Muons;
        Measurement::new(
            "muon-test",
            sensor,
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(5.0, 5.0, 0.0))],
            vec![Exposure::from_position(Point3::new(5.0, 5.0, -depth_m))],
            Axis::regular_time(1, 1.0).unwrap(),
            Data::new(1, 1, unit, vec![0.0], Origin::Simulation).unwrap(),
            Noise::robust(1.0).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn simulator_announces_itself_correctly() {
        let simulator = simulator();
        assert_eq!(simulator.fidelity(), Fidelity::Analytic);
        assert_eq!(simulator.supported_physics(), vec![SensorPhysics::Muons]);
        assert!(simulator.name().contains("muons"));
        assert!(
            simulator
                .estimated_cost(&muon_measurement("s", 3.0))
                .seconds
                > 0.0
        );
    }

    #[test]
    fn prediction_returns_flux_time_or_mass() {
        let scene = scene("earth_180", 5.0);
        let flux = simulator()
            .predict(&scene, &muon_measurement("1/m2/s/sr", 3.0))
            .unwrap();
        assert!(close(flux.values[0], 58.644_80, 1e-5));

        let time = simulator()
            .predict(&scene, &muon_measurement("s", 3.0))
            .unwrap();
        assert!(close(time.values[0], 1.578_871 * 3600.0, 1e-5));

        let mass = simulator()
            .predict(&scene, &muon_measurement("kg/m2", 3.0))
            .unwrap();
        assert!(close(mass.values[0], 5400.0, 1e-9));
        assert_eq!(flux.out_of_domain_share, 0.0);
    }

    #[test]
    fn prediction_says_which_share_comes_from_outside_measured_domain() {
        let scene = scene("earth_180", 5.0);
        let flux = simulator()
            .predict(&scene, &muon_measurement("1/m2/s/sr", 1.0))
            .unwrap();
        assert!(close(flux.out_of_domain_share, 0.0549, 1e-2));
        let mass = simulator()
            .predict(&scene, &muon_measurement("kg/m2", 1.0))
            .unwrap();
        assert_eq!(mass.out_of_domain_share, 0.0);
    }

    #[test]
    fn too_long_exposure_is_rejected() {
        let scene = scene("rock_250", 320.0);
        let error_est = simulator()
            .predict(&scene, &muon_measurement("s", 300.0))
            .unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("exposure too long"), "{text}");
        assert!(text.contains("30.0"), "{text}");
    }

    #[test]
    fn unknown_unit_is_rejected() {
        let scene = scene("earth_180", 5.0);
        let error_est = simulator()
            .predict(&scene, &muon_measurement("V", 3.0))
            .unwrap_err();
        assert!(error_est.to_string().contains("unit"), "{error_est}");
    }

    #[test]
    fn radar_measurement_is_rejected() {
        let scene = scene("earth_180", 5.0);
        let mut measurement = muon_measurement("s", 3.0);
        measurement.sensor = Sensor::radar_reflection(400e6);
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(error_est.to_string().contains("muons"), "{error_est}");
    }

    #[test]
    fn material_missing_from_table_is_rejected() {
        let scene = Scene::new(
            "unknown",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(-5.0, -5.0, -6.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "mystery",
                5.0,
                Latents::dry("adamantium", 0.0),
            )
            .unwrap()]),
        )
        .unwrap();
        assert!(simulator()
            .transmit(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0)
            )
            .is_err());
    }
}

#[cfg(test)]
mod pumas_comparison {
    use super::*;

    fn reference() -> Vec<(f64, String, f64, f64)> {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lab/pumas/pumas_flux.txt");
        std::fs::read_to_string(path)
            .expect("reference PUMAS")
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let fields: Vec<&str> = line.split_whitespace().collect();
                (
                    fields[0].parse().unwrap(),
                    fields[1].to_string(),
                    fields[2].parse().unwrap(),
                    fields[3].parse().unwrap(),
                )
            })
            .collect()
    }

    #[test]
    fn flux_follows_pumas_within_one_and_a_half_percent() {
        for (mass, mode, flux, _) in reference() {
            let ratio = flux_beyond(mass, 6000).unwrap() / flux;
            assert!(
                (ratio - 1.0).abs() < 0.015,
                "{mass} g/cm2, {mode}: ratio {ratio}"
            );
        }
    }
}
