use base::error::{check_positive, check_strictly_positive, GprError};
use base::frames::Point3;
use base::materials::MaterialTable;
use base::measurement::{Measurement, SensorPhysics};
use base::numbers::{Dual, Number};
use base::petrophysics::generic_properties;
use base::scene::Scene;
use base::simulator::{Cost, Domain, Fidelity, Prediction, Simulator};
use base::units::{joules_to_mev, mev_to_joules};

use crate::croque_monsieur::TrackedVariable;
use crate::rays::{split_path, Crossing};

const ENERGIES_MEV: [f64; 20] = [
    0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0,
    15.0, 20.0,
];

const MASS_ATTENUATION: [f64; 20] = [
    1.738e-1, 1.436e-1, 1.282e-1, 1.097e-1, 9.783e-2, 8.915e-2, 8.236e-2, 7.227e-2, 6.495e-2,
    5.807e-2, 5.288e-2, 4.557e-2, 3.701e-2, 3.217e-2, 2.908e-2, 2.697e-2, 2.432e-2, 2.278e-2,
    2.096e-2, 2.030e-2,
];

const MASS_ENERGY_ATTENUATION: [f64; 20] = [
    3.649e-2, 2.897e-2, 2.868e-2, 2.969e-2, 3.024e-2, 3.033e-2, 3.015e-2, 2.940e-2, 2.843e-2,
    2.716e-2, 2.595e-2, 2.395e-2, 2.120e-2, 1.951e-2, 1.840e-2, 1.763e-2, 1.669e-2, 1.617e-2,
    1.559e-2, 1.539e-2,
];

pub const MIN_ENERGY_MEV: f64 = 0.1;

pub const MAX_ENERGY_MEV: f64 = 20.0;

fn interpolate_log_log(x: f64, abscissas: &[f64], ordinates: &[f64]) -> f64 {
    if x <= abscissas[0] {
        return ordinates[0];
    }
    let latest = abscissas.len() - 1;
    if x >= abscissas[latest] {
        return ordinates[latest];
    }
    let log_x = x.ln();
    for index in 1..abscissas.len() {
        if x <= abscissas[index] {
            let (x0, x1) = (abscissas[index - 1].ln(), abscissas[index].ln());
            let (y0, y1) = (ordinates[index - 1].ln(), ordinates[index].ln());
            let fraction = (log_x - x0) / (x1 - x0);
            return (y0 + fraction * (y1 - y0)).exp();
        }
    }
    ordinates[latest]
}

pub fn mass_attenuation_cm2_per_g(energy_mev: f64) -> f64 {
    interpolate_log_log(energy_mev, &ENERGIES_MEV, &MASS_ATTENUATION)
}

pub fn mass_energy_attenuation_cm2_per_g(energy_mev: f64) -> f64 {
    interpolate_log_log(energy_mev, &ENERGIES_MEV, &MASS_ENERGY_ATTENUATION)
}

pub fn depth_gained_per_factor_ten_m(
    energy_mev: f64,
    density_kg_per_m3: f64,
) -> Result<f64, GprError> {
    check_strictly_positive("energy_mev", energy_mev)?;
    check_strictly_positive("density_kg_per_m3", density_kg_per_m3)?;
    let density_g_per_cm3 = density_kg_per_m3 * 1e-3;
    let mu_per_cm = mass_attenuation_cm2_per_g(energy_mev) * density_g_per_cm3;
    Ok(std::f64::consts::LN_10 / mu_per_cm * 1e-2)
}

#[derive(Debug, Clone, PartialEq)]
pub struct XRayTransmission {
    pub length_m: f64,
    pub areal_mass_g_per_cm2: f64,
    pub primary_flux_per_cm2_s: f64,
    pub hits_per_s_per_pixel: f64,
    pub primary_kerma_gray_per_h: f64,
    pub out_of_domain_share: f64,
    pub crossings: Vec<Crossing>,
}

#[derive(Debug, Clone)]
pub struct XRaySimulator {
    pub table: MaterialTable,
    pub max_energy_mev: f64,
    pub dose_rate_gray_per_minute_at_1m: f64,
    pub source_height_m: f64,
    pub threshold_mev: f64,
    pub detector_efficiency: f64,
    pub surface_pixel_cm2: f64,
    pub spectrum_points: usize,
    pub mass_heterogeneity: f64,
}

impl XRaySimulator {
    pub fn new(
        table: MaterialTable,
        max_energy_mev: f64,
        dose_rate_gray_per_minute_at_1m: f64,
    ) -> Result<Self, GprError> {
        if !(1.0..=MAX_ENERGY_MEV).contains(&max_energy_mev) {
            return Err(GprError::out_of_domain(
                "max_energy_mev",
                max_energy_mev,
                "between 1 and 20 MeV (beyond, pair production makes mu/rho rise again)",
            ));
        }
        check_strictly_positive(
            "dose_rate_gray_per_minute_at_1m",
            dose_rate_gray_per_minute_at_1m,
        )?;
        Ok(XRaySimulator {
            table,
            max_energy_mev,
            dose_rate_gray_per_minute_at_1m,
            source_height_m: 0.30,
            threshold_mev: 1.0,
            detector_efficiency: 0.30,
            surface_pixel_cm2: 100.0,
            spectrum_points: 3000,
            mass_heterogeneity: 0.0,
        })
    }

    pub fn with_heterogeneity(self, mass_heterogeneity: f64) -> Result<Self, GprError> {
        check_positive("mass_heterogeneity", mass_heterogeneity)?;
        Ok(XRaySimulator {
            mass_heterogeneity,
            ..self
        })
    }

    fn exponent<N: Number>(&self, mu: f64, mass: N) -> N {
        let jensen = 0.5 * (mu * self.mass_heterogeneity).powi(2);
        N::constant(-mu) * mass + N::constant(jensen) * mass * mass
    }

    fn spectrum(&self) -> (Vec<f64>, Vec<f64>) {
        let count = self.spectrum_points.max(3);
        let step = (self.max_energy_mev - MIN_ENERGY_MEV) / (count as f64 - 1.0);
        let mut energies = Vec::with_capacity(count - 1);
        let mut weight = Vec::with_capacity(count - 1);
        for index in 0..(count - 1) {
            let energy = MIN_ENERGY_MEV + index as f64 * step;
            energies.push(energy);
            weight.push((self.max_energy_mev - energy) / energy);
        }
        (energies, weight)
    }

    fn fluence_at_one_meter(&self) -> (Vec<f64>, Vec<f64>) {
        let (energies, weight) = self.spectrum();
        let value = |i: usize| {
            weight[i]
                * energies[i]
                * mev_to_joules(1.0)
                * mass_energy_attenuation_cm2_per_g(energies[i])
                * 1e3
        };
        let mut kerma_per_unit = 0.0;
        for index in 1..energies.len() {
            kerma_per_unit +=
                0.5 * (value(index - 1) + value(index)) * (energies[index] - energies[index - 1]);
        }
        let factor = (self.dose_rate_gray_per_minute_at_1m / 60.0) / kerma_per_unit;
        let fluence = weight.iter().map(|p| p * factor).collect();
        (energies, fluence)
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

    pub fn primary_flux<N: Number>(
        &self,
        areal_mass_g_per_cm2: N,
        source_detector_distance_m: f64,
    ) -> N {
        let (energies, fluence) = self.fluence_at_one_meter();
        let distance_factor = 1.0 / (source_detector_distance_m * source_detector_distance_m);
        let flux_a = |index: usize| -> N {
            let mu = mass_attenuation_cm2_per_g(energies[index]);
            let exponent = self.exponent(mu, areal_mass_g_per_cm2);
            N::constant(fluence[index] * distance_factor) * exponent.exponential()
        };
        let mut total = N::constant(0.0);
        for index in 1..energies.len() {
            if energies[index - 1] < self.threshold_mev {
                continue;
            }
            let width = N::constant(0.5 * (energies[index] - energies[index - 1]));
            total += (flux_a(index - 1) + flux_a(index)) * width;
        }
        total
    }

    pub fn lines_spectral(&self) -> Vec<(f64, f64)> {
        let (energies, fluence) = self.fluence_at_one_meter();
        let mut weight = vec![0.0; energies.len()];
        for index in 1..energies.len() {
            if energies[index - 1] < self.threshold_mev {
                continue;
            }
            let width = 0.5 * (energies[index] - energies[index - 1]);
            weight[index - 1] += fluence[index - 1] * width;
            weight[index] += fluence[index] * width;
        }
        energies
            .iter()
            .zip(weight)
            .filter(|(_, weight)| *weight > 0.0)
            .map(|(energy, weight)| (weight, mass_attenuation_cm2_per_g(*energy)))
            .collect()
    }

    pub fn flux_and_derivative_in_variance(
        &self,
        areal_mass_g_per_cm2: f64,
        source_detector_distance_m: f64,
    ) -> (f64, f64) {
        line_flux(
            &self.lines_spectral(),
            areal_mass_g_per_cm2,
            source_detector_distance_m,
            self.mass_heterogeneity.powi(2),
        )
    }

    pub fn out_of_domain_share(&self, areal_mass_g_per_cm2: f64) -> f64 {
        if self.mass_heterogeneity <= 0.0 {
            return 0.0;
        }
        let (energies, fluence) = self.fluence_at_one_meter();
        let x = areal_mass_g_per_cm2;
        let term = |index: usize| -> (f64, f64) {
            let mu = mass_attenuation_cm2_per_g(energies[index]);
            let flux = fluence[index] * self.exponent(mu, x).exp();
            let outside = if mu * self.mass_heterogeneity * x > 1.0 {
                flux
            } else {
                0.0
            };
            (flux, outside)
        };
        let (mut total, mut outside) = (0.0, 0.0);
        for index in 1..energies.len() {
            if energies[index - 1] < self.threshold_mev {
                continue;
            }
            let width = energies[index] - energies[index - 1];
            let (a, b) = (term(index - 1), term(index));
            total += (a.0 + b.0) * width;
            outside += (a.1 + b.1) * width;
        }
        if total > 0.0 {
            outside / total
        } else {
            0.0
        }
    }

    fn kerma_gray_per_h(&self, areal_mass_g_per_cm2: f64, distance_m: f64) -> f64 {
        let (energies, fluence) = self.fluence_at_one_meter();
        let distance_factor = 1.0 / (distance_m * distance_m);
        let value = |index: usize| -> f64 {
            let energy = energies[index];
            let mu = mass_attenuation_cm2_per_g(energy);
            let phi =
                fluence[index] * distance_factor * self.exponent(mu, areal_mass_g_per_cm2).exp();
            phi * energy * mev_to_joules(1.0) * mass_energy_attenuation_cm2_per_g(energy) * 1e3
        };
        let mut total = 0.0;
        for index in 1..energies.len() {
            total +=
                0.5 * (value(index - 1) + value(index)) * (energies[index] - energies[index - 1]);
        }
        total * 3600.0
    }

    pub fn transmit(
        &self,
        scene: &Scene,
        departure: &Point3,
        arrival: &Point3,
    ) -> Result<XRayTransmission, GprError> {
        let crossings = split_path(scene, departure, arrival)?;
        let areal_mass_g_per_cm2 = self.areal_mass::<f64, _>(&crossings, simple_latents)?;
        let length_m = departure.distance(arrival);
        let distance_m = length_m + self.source_height_m;

        let primary_flux_per_cm2_s = self.primary_flux(areal_mass_g_per_cm2, distance_m);
        Ok(XRayTransmission {
            length_m,
            areal_mass_g_per_cm2,
            primary_flux_per_cm2_s,
            hits_per_s_per_pixel: primary_flux_per_cm2_s
                * self.surface_pixel_cm2
                * self.detector_efficiency,
            primary_kerma_gray_per_h: self.kerma_gray_per_h(areal_mass_g_per_cm2, distance_m),
            out_of_domain_share: self.out_of_domain_share(areal_mass_g_per_cm2),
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
        let distance_m = departure.distance(arrival) + self.source_height_m;
        let flux = self.primary_flux(mass, distance_m);
        Ok((mass, flux))
    }

    pub fn contrast(
        &self,
        reference_mass_g_per_cm2: f64,
        mass_gap_g_per_cm2: f64,
        distance_m: f64,
    ) -> Result<f64, GprError> {
        check_positive("reference_mass_g_per_cm2", reference_mass_g_per_cm2)?;
        let reference = self.primary_flux(reference_mass_g_per_cm2, distance_m);
        if reference <= 0.0 {
            return Err(GprError::out_of_domain(
                "reference flux",
                reference,
                "> 0 (otherwise there is nothing to contrast)",
            ));
        }
        let with_target =
            self.primary_flux(reference_mass_g_per_cm2 + mass_gap_g_per_cm2, distance_m);
        Ok(with_target / reference - 1.0)
    }

    pub fn time_for_five_sigma_s(
        &self,
        contrast: f64,
        hit_rate_per_s: f64,
        scatter_to_primary_ratio: f64,
    ) -> Result<f64, GprError> {
        check_strictly_positive("hit_rate_per_s", hit_rate_per_s)?;
        check_positive("scatter_to_primary_ratio", scatter_to_primary_ratio)?;
        if contrast == 0.0 {
            return Err(GprError::out_of_domain(
                "contrast",
                contrast,
                "non-zero (a zero contrast needs an infinite time)",
            ));
        }
        let required_primaries = 25.0 * (1.0 + scatter_to_primary_ratio) / (contrast * contrast);
        Ok(required_primaries / hit_rate_per_s)
    }
}

pub fn line_flux(
    lines_spectral: &[(f64, f64)],
    areal_mass_g_per_cm2: f64,
    source_detector_distance_m: f64,
    relative_variance: f64,
) -> (f64, f64) {
    let x = areal_mass_g_per_cm2;
    let distance_factor = 1.0 / (source_detector_distance_m * source_detector_distance_m);
    let (mut flux, mut derivative) = (0.0, 0.0);
    for (weight, mu) in lines_spectral {
        let mu_x = mu * x;
        let term = weight * (-mu_x + 0.5 * mu_x * mu_x * relative_variance).exp();
        flux += term;
        derivative += 0.5 * mu_x * mu_x * term;
    }
    (flux * distance_factor, derivative * distance_factor)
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

impl Simulator for XRaySimulator {
    fn name(&self) -> &str {
        "X-rays in transmission, analytic"
    }

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn supported_physics(&self) -> Vec<SensorPhysics> {
        vec![SensorPhysics::XRays]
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
            max_depth_m: 5.0,
        }
    }

    fn estimated_cost(&self, measurement: &Measurement) -> Cost {
        let traces = measurement.data.trace_count().max(1);
        Cost {
            seconds: 2e-4 * traces as f64,
            memory_bytes: 64_000 * traces as u64,
        }
    }

    fn predict(&self, scene: &Scene, measurement: &Measurement) -> Result<Prediction, GprError> {
        measurement.check()?;
        if !self
            .supported_physics()
            .contains(&measurement.sensor.physics)
        {
            return Err(GprError::MalformedFile(format!(
                "this simulator only handles X-rays, not \"{}\"",
                measurement.sensor.physics.label()
            )));
        }
        if measurement.sensor.characteristic_energy_j > 0.0 {
            let energy_mev = joules_to_mev(measurement.sensor.characteristic_energy_j);
            if !(1.0..=MAX_ENERGY_MEV).contains(&energy_mev) {
                return Err(GprError::out_of_domain(
                    "sensor energy, in MeV",
                    energy_mev,
                    "between 1 and 20 MeV",
                ));
            }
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
            out_of_domain_share = out_of_domain_share.max(transmission.out_of_domain_share);
            let value = match measurement.data.unit.as_str() {
                "1/m2/s" => transmission.primary_flux_per_cm2_s * 1e4,
                "1/s" => transmission.hits_per_s_per_pixel,
                "kg/m2" => transmission.areal_mass_g_per_cm2 * 10.0,
                other => {
                    return Err(GprError::MalformedFile(format!(
                        "unit \"{other}\": this simulator predicts \"1/m2/s\" (flux), \
                         \"1/s\" (counts per pixel) or \"kg/m2\" (crossed mass)"
                    )));
                }
            };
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
        add("asphalt_235", 2350.0);
        add("gravel_220", 2200.0);
        add("earth_180", 1800.0);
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

    fn simulator() -> XRaySimulator {
        XRaySimulator::new(test_table(), 6.0, 3.0).unwrap()
    }

    fn column(depth_m: f64) -> Scene {
        let earth_m = depth_m + 2.0 - 0.38;
        Scene::new(
            "reference-column",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(
                Point3::new(-5.0, -5.0, -(depth_m + 3.0)),
                Point3::new(15.0, 15.0, 1.0),
            )
            .unwrap(),
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt_235", 0.0)).unwrap(),
                Layer::new("gravel", 0.30, Latents::dry("gravel_220", 0.0)).unwrap(),
                Layer::new("earth", earth_m, Latents::dry("earth_180", 0.0)).unwrap(),
            ]),
        )
        .unwrap()
    }

    fn transmission(depth_m: f64) -> XRayTransmission {
        simulator()
            .transmit(
                &column(depth_m),
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -depth_m),
            )
            .unwrap()
    }

    #[test]
    fn nist_table_is_returned_exactly_at_its_own_points() {
        for (index, energy) in ENERGIES_MEV.iter().enumerate() {
            assert!(close(
                mass_attenuation_cm2_per_g(*energy),
                MASS_ATTENUATION[index],
                1e-12
            ));
            assert!(close(
                mass_energy_attenuation_cm2_per_g(*energy),
                MASS_ENERGY_ATTENUATION[index],
                1e-12
            ));
        }
    }

    #[test]
    fn attenuation_decreases_with_energy_over_whole_table() {
        for pair in MASS_ATTENUATION.windows(2) {
            assert!(pair[0] > pair[1]);
        }
    }

    #[test]
    fn outside_the_table_interpolation_stays_bounded() {
        assert_eq!(mass_attenuation_cm2_per_g(0.01), MASS_ATTENUATION[0]);
        assert_eq!(mass_attenuation_cm2_per_g(1000.0), MASS_ATTENUATION[19]);
    }

    #[test]
    fn ten_times_more_intensity_buys_forty_seven_centimeters_at_six_mev() {
        let gain_m = depth_gained_per_factor_ten_m(6.0, 1800.0).unwrap();
        assert!(close(gain_m, 0.47, 0.02), "{gain_m} m");
    }

    #[test]
    fn same_law_gives_sixty_three_centimeters_at_twenty_mev() {
        let gain_m = depth_gained_per_factor_ten_m(20.0, 1800.0).unwrap();
        assert!(close(gain_m, 0.63, 0.02), "{gain_m} m");
    }

    #[test]
    fn same_law_on_low_energies_of_the_note() {
        assert!(close(
            depth_gained_per_factor_ten_m(1.0, 1800.0).unwrap(),
            0.20,
            0.03
        ));
        assert!(close(
            depth_gained_per_factor_ten_m(2.0, 1800.0).unwrap(),
            0.28,
            0.03
        ));
    }

    #[test]
    fn power_law_rejects_absurd_inputs() {
        assert!(depth_gained_per_factor_ten_m(0.0, 1800.0).is_err());
        assert!(depth_gained_per_factor_ten_m(6.0, 0.0).is_err());
    }

    #[test]
    fn crossed_mass_matches_reference_calculation() {
        for (depth, expected) in [(1.5, 286.4), (2.0, 376.4), (3.0, 556.4), (4.0, 736.4)] {
            let obtained = transmission(depth).areal_mass_g_per_cm2;
            assert!(
                close(obtained, expected, 1e-9),
                "at {depth} m: {obtained} g/cm2 versus {expected}"
            );
        }
    }

    #[test]
    fn void_on_path_removes_mass() {
        let mut scene = column(3.0);
        scene
            .add_object(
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
        let with = simulator()
            .transmit(
                &scene,
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -3.0),
            )
            .unwrap();
        let without = transmission(3.0);
        assert!(close(
            without.areal_mass_g_per_cm2 - with.areal_mass_g_per_cm2,
            180.0,
            1e-3
        ));
        assert!(with.primary_flux_per_cm2_s > without.primary_flux_per_cm2_s);
    }

    #[test]
    fn primary_flux_matches_reference_calculation() {
        for (depth, expected) in [(1.5, 2.97e4), (2.0, 1.06e3), (3.0, 2.14), (4.0, 6.13e-3)] {
            let obtained = transmission(depth).primary_flux_per_cm2_s;
            assert!(
                close(obtained, expected, 0.05),
                "at {depth} m: {obtained:.3e} /cm2/s versus {expected:.3e}"
            );
        }
    }

    #[test]
    fn hits_per_pixel_follow_flux() {
        let transmission = transmission(2.0);
        assert!(close(
            transmission.hits_per_s_per_pixel,
            transmission.primary_flux_per_cm2_s * 100.0 * 0.30,
            1e-12
        ));
        assert!(close(transmission.hits_per_s_per_pixel, 3.17e4, 0.05));
    }

    #[test]
    fn detector_kerma_matches_reference_calculation() {
        assert!(close(
            transmission(2.0).primary_kerma_gray_per_h * 1e6,
            51.5,
            0.05
        ));
        assert!(close(
            transmission(1.5).primary_kerma_gray_per_h * 1e6,
            1381.8,
            0.05
        ));
    }

    #[test]
    fn ten_times_more_dose_gives_ten_times_more_flux() {
        let weak = simulator().primary_flux(556.4, 3.3);
        let strong = XRaySimulator::new(test_table(), 6.0, 30.0)
            .unwrap()
            .primary_flux(556.4, 3.3);
        assert!(close(strong, 10.0 * weak, 1e-9));
    }

    #[test]
    fn going_from_six_to_nine_megavolts_strongly_increases_flux() {
        let nine_mv = XRaySimulator::new(test_table(), 9.0, 30.0).unwrap();
        let flux = nine_mv.primary_flux(556.4, 3.3);
        assert!(close(flux, 1.98e2, 0.05), "{flux:.3e}");
    }

    #[test]
    fn flux_decreases_as_depth_increases() {
        let mut previous = f64::INFINITY;
        for depth in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0] {
            let flux = transmission(depth).primary_flux_per_cm2_s;
            assert!(flux < previous, "at {depth} m");
            previous = flux;
        }
    }

    #[test]
    fn three_meter_contrasts_match_reference_calculation() {
        let simulator = simulator();
        let mass = 556.4;
        let distance = 3.3;
        for (name, gap, expected) in [
            ("empty vault (1.0 m of air)", -(100.0 * 1.8), 239.168),
            ("coffin (0.4 m of air)", -0.4 * 100.0 * 1.8, 7.741),
            ("masonry (0.5 m, +0.6)", 0.5 * 100.0 * 0.6, -0.592),
            ("filled pit (0.5 m, -0.15)", -0.5 * 100.0 * 0.15, 0.252),
        ] {
            let obtained = simulator.contrast(mass, gap, distance).unwrap();
            assert!(
                close(obtained, expected, 0.02),
                "{name}: contrast {obtained:+.3} versus {expected:+.3}"
            );
        }
    }

    #[test]
    fn zero_contrast_needs_infinite_time_so_is_rejected() {
        let simulator = simulator();
        assert!(simulator.time_for_five_sigma_s(0.0, 64.2, 1.0).is_err());
        assert!(simulator.time_for_five_sigma_s(0.5, 0.0, 1.0).is_err());
        assert!(simulator.time_for_five_sigma_s(0.5, 64.2, -1.0).is_err());
    }

    #[test]
    fn exposure_times_match_reference_calculation() {
        let simulator = simulator();
        let rate = 64.2;
        assert!(close(
            simulator.time_for_five_sigma_s(-0.592, rate, 1.0).unwrap(),
            2.2,
            0.05
        ));
        assert!(close(
            simulator.time_for_five_sigma_s(0.252, rate, 10.0).unwrap(),
            67.5,
            0.05
        ));
    }

    #[test]
    fn more_scatter_requires_more_time() {
        let simulator = simulator();
        let without = simulator.time_for_five_sigma_s(0.25, 64.2, 1.0).unwrap();
        let with = simulator.time_for_five_sigma_s(0.25, 64.2, 30.0).unwrap();
        assert!(with > without);
        assert!(close(with / without, 31.0 / 2.0, 1e-9));
    }

    #[test]
    fn flux_derivative_matches_finite_difference() {
        let simulator = simulator();
        let departure = Point3::new(5.0, 5.0, 0.0);
        let arrival = Point3::new(5.0, 5.0, -3.0);

        let build = |porosity: f64, saturation: f64| {
            Scene::new(
                "x-derivative-test",
                Frame::france_example(),
                InspectedSurface::soil(),
                Extent::new(Point3::new(-5.0, -5.0, -6.0), Point3::new(15.0, 15.0, 1.0)).unwrap(),
                Background::from_layers(vec![Layer::new(
                    "earth",
                    5.0,
                    Latents {
                        porosity,
                        water_saturation: saturation,
                        salinity_g_per_liter: 0.0,
                        material: "porous_earth".to_string(),
                        temperature_c: None,
                    },
                )
                .unwrap()]),
            )
            .unwrap()
        };

        for (variable, porosity, saturation) in [
            (TrackedVariable::Porosity, 0.30, 0.50),
            (TrackedVariable::WaterSaturation, 0.35, 0.60),
        ] {
            let scene = build(porosity, saturation);
            let (mass, flux) = simulator
                .transmit_with_derivative(&scene, &departure, &arrival, "porous_earth", variable)
                .unwrap();

            let initial_value = match variable {
                TrackedVariable::Porosity => porosity,
                _ => saturation,
            };
            let transmission_de = |x: f64| {
                let scene = match variable {
                    TrackedVariable::Porosity => build(x, saturation),
                    _ => build(porosity, x),
                };
                simulator.transmit(&scene, &departure, &arrival).unwrap()
            };

            let finite_mass = finite_difference_derivative(
                |x| transmission_de(x).areal_mass_g_per_cm2,
                initial_value,
            );
            let finite_flux = finite_difference_derivative(
                |x| transmission_de(x).primary_flux_per_cm2_s,
                initial_value,
            );

            assert!(
                close(mass.derivative, finite_mass, 1e-5),
                "{variable:?}: mass {} versus {finite_mass}",
                mass.derivative
            );
            assert!(
                close(flux.derivative, finite_flux, 1e-4),
                "{variable:?}: flux {} versus {finite_flux}",
                flux.derivative
            );
            if variable == TrackedVariable::Porosity {
                assert!(mass.derivative < 0.0);
                assert!(flux.derivative > 0.0);
            }
        }
    }

    #[test]
    fn wall_gives_same_mass_as_soil() {
        let simulator = simulator();
        let soil = transmission(3.0).areal_mass_g_per_cm2;

        let wall = Scene::new(
            "wall-xrays",
            Frame::france_example(),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(-1.0, -5.0, -1.0), Point3::new(6.0, 5.0, 4.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt_235", 0.0)).unwrap(),
                Layer::new("gravel", 0.30, Latents::dry("gravel_220", 0.0)).unwrap(),
                Layer::new("earth", 4.62, Latents::dry("earth_180", 0.0)).unwrap(),
            ]),
        )
        .unwrap();
        let wall_mass = simulator
            .transmit(
                &wall,
                &Point3::new(0.0, 0.0, 2.0),
                &Point3::new(3.0, 0.0, 2.0),
            )
            .unwrap()
            .areal_mass_g_per_cm2;
        assert!(close(wall_mass, soil, 1e-12));
    }

    fn xray_measurement(unit: &str) -> Measurement {
        let mut sensor = Sensor::radar_reflection(0.0);
        sensor.physics = SensorPhysics::XRays;
        sensor.center_frequency_hz = 0.0;
        sensor.characteristic_energy_j = mev_to_joules(6.0);
        Measurement::new(
            "xray-test",
            sensor,
            Frame::france_example(),
            vec![Exposure::from_position(Point3::new(5.0, 5.0, 0.0))],
            vec![Exposure::from_position(Point3::new(5.0, 5.0, -3.0))],
            Axis::regular_time(1, 1e-3).unwrap(),
            Data::new(1, 1, unit, vec![0.0], Origin::Simulation).unwrap(),
            Noise::robust(1.0).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn simulator_announces_itself_correctly() {
        let simulator = simulator();
        assert_eq!(simulator.fidelity(), Fidelity::Analytic);
        assert_eq!(simulator.supported_physics(), vec![SensorPhysics::XRays]);
        assert!(simulator.name().contains("X-rays"));
        assert!(simulator.estimated_cost(&xray_measurement("1/s")).seconds > 0.0);
    }

    #[test]
    fn prediction_returns_flux_in_si_units() {
        let scene = column(3.0);
        let prediction = simulator()
            .predict(&scene, &xray_measurement("1/m2/s"))
            .unwrap();
        assert!(close(prediction.values[0], 2.14e4, 0.05));
    }

    #[test]
    fn prediction_also_returns_hits_and_mass() {
        let scene = column(3.0);
        let hits = simulator()
            .predict(&scene, &xray_measurement("1/s"))
            .unwrap();
        assert!(close(hits.values[0], 64.2, 0.05));
        let mass = simulator()
            .predict(&scene, &xray_measurement("kg/m2"))
            .unwrap();
        assert!(close(mass.values[0], 5564.0, 1e-3));
    }

    #[test]
    fn unknown_unit_is_rejected() {
        let scene = column(3.0);
        let error_est = simulator()
            .predict(&scene, &xray_measurement("V"))
            .unwrap_err();
        assert!(error_est.to_string().contains("unit"), "{error_est}");
    }

    #[test]
    fn radar_measurement_is_rejected() {
        let scene = column(3.0);
        let mut measurement = xray_measurement("1/s");
        measurement.sensor = Sensor::radar_reflection(400e6);
        let error_est = simulator().predict(&scene, &measurement).unwrap_err();
        assert!(error_est.to_string().contains("X-rays"), "{error_est}");
    }

    #[test]
    fn energy_above_twenty_mev_is_rejected() {
        assert!(XRaySimulator::new(test_table(), 25.0, 3.0).is_err());
        assert!(XRaySimulator::new(test_table(), 0.5, 3.0).is_err());
        let scene = column(3.0);
        let mut measurement = xray_measurement("1/s");
        measurement.sensor.characteristic_energy_j = mev_to_joules(30.0);
        assert!(simulator().predict(&scene, &measurement).is_err());
    }

    #[test]
    fn zero_dose_rate_is_rejected() {
        assert!(XRaySimulator::new(test_table(), 6.0, 0.0).is_err());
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

    fn drawn_mean_flux(s: f64, mass: f64, gaussian: bool) -> f64 {
        let simulator = simulator();
        let lines_spectral = simulator.lines_spectral();
        let flux = |m: f64| line_flux(&lines_spectral, m, 2.3, 0.0).0;
        for factor in [1.0, 1.0 - 4.0 * s, 1.0 + 4.0 * s] {
            let m = mass * factor;
            assert!(close(flux(m), simulator.primary_flux(m, 2.3), 1e-10));
        }
        let mut rng = base::rng::Generator::from_seed(2077);
        let draws = 4_000;
        let mut sum = 0.0;
        for _ in 0..draws / 2 {
            let d = if gaussian {
                let (u, v) = (rng.float().max(1e-300), rng.float());
                (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
            } else {
                (rng.float() * 2.0 - 1.0) * 3f64.sqrt()
            };
            for sign in [1.0, -1.0] {
                sum += flux(mass * (1.0 + s * sign * d));
            }
        }
        sum / draws as f64
    }

    #[test]
    fn jensen_correction_matches_mean_drawn_from_gaussian_mass() {
        let (s, mass) = (0.04, 376.0);
        let drawn = drawn_mean_flux(s, mass, true);
        let naive = simulator().primary_flux(mass, 2.3);
        let jensen = simulator()
            .with_heterogeneity(s)
            .unwrap()
            .primary_flux(mass, 2.3);
        assert!(
            (drawn / jensen - 1.0).abs() < 0.02,
            "{drawn} versus {jensen}"
        );
        assert!(
            drawn / naive - 1.0 > 0.08,
            "the effect exists: {drawn} versus {naive}"
        );
        assert_eq!(
            simulator()
                .with_heterogeneity(s)
                .unwrap()
                .out_of_domain_share(mass),
            0.0
        );
    }

    #[test]
    fn outside_its_domain_the_correction_flags_itself_and_errs() {
        let (s, mass) = (0.15, 376.0);
        let strong = simulator().with_heterogeneity(s).unwrap();
        assert!(strong.out_of_domain_share(mass) > 0.9);
        let drawn = drawn_mean_flux(s, mass, false);
        let jensen = strong.primary_flux(mass, 2.3);
        assert!(
            (drawn / jensen - 1.0).abs() > 0.1,
            "{drawn} versus {jensen}"
        );
        let prediction = strong
            .transmit(
                &column(2.0),
                &Point3::new(5.0, 5.0, 0.0),
                &Point3::new(5.0, 5.0, -2.0),
            )
            .unwrap();
        assert!(prediction.out_of_domain_share > 0.9);
    }

    #[test]
    fn variance_derivative_matches_finite_difference() {
        let (v, h, mass) = (0.02_f64.powi(2), 1e-6, 376.0);
        let flux = |v: f64| {
            simulator()
                .with_heterogeneity(v.sqrt())
                .unwrap()
                .primary_flux(mass, 2.3)
        };
        let (value, derivative) = simulator()
            .with_heterogeneity(v.sqrt())
            .unwrap()
            .flux_and_derivative_in_variance(mass, 2.3);
        assert!(close(value, flux(v), 1e-10));
        assert!(close(
            derivative,
            (flux(v + h) - flux(v - h)) / (2.0 * h),
            1e-5
        ));
    }

    #[test]
    fn negative_heterogeneity_is_rejected() {
        assert!(simulator().with_heterogeneity(-0.01).is_err());
    }
}
