use base::error::{check_strictly_positive, GprError};
use base::frames::{Exposure, Point3};
use base::materials::MaterialTable;
use base::measurement::{Axis, Data, Measurement, Noise, Sensor, SensorPhysics};
use base::scene::Scene;
use base::simulator::Simulator;
use base::traceability::Origin;
use physics::croque_monsieur::CroqueMonsieurSimulator;
use physics::muons::MuonSimulator;
use physics::radar_reflection::RadarReflectionSimulator;
use physics::xrays::XRaySimulator;

use crate::noise::{normal_law, peak_noise, poisson_law};
use crate::sampler::Sampler;

#[derive(Debug, Clone)]
pub struct MeasurementSettings {
    pub table: MaterialTable,
    pub radar_frequency_hz: f64,
    pub trace_count: usize,
    pub peak_gap_s: f64,
    pub outlier_probability: f64,
    pub xray_energy_mev: f64,
    pub dose_rate_gray_per_minute: f64,
    pub xray_exposure_time_s: f64,
    pub muon_exposure_time_s: f64,
    pub receiver_depth_m: f64,
    pub rays_per_trace: usize,
    pub relative_heterogeneity: f64,
    pub position_error_m: f64,
    pub relative_drift: f64,
    pub mute_depth_m: f64,
    pub with_amplitude: bool,
    pub amplitude_gap_db: f64,
}

impl MeasurementSettings {
    pub fn defaults(table: MaterialTable) -> Self {
        MeasurementSettings {
            table,
            radar_frequency_hz: 400e6,
            trace_count: 24,
            peak_gap_s: 0.2e-9,
            outlier_probability: 0.02,
            xray_energy_mev: 6.0,
            dose_rate_gray_per_minute: 3.0,
            xray_exposure_time_s: 60.0,
            muon_exposure_time_s: 4.0 * 3600.0,
            receiver_depth_m: 3.0,
            rays_per_trace: 1,
            relative_heterogeneity: 0.0,
            position_error_m: 0.0,
            relative_drift: 0.0,
            mute_depth_m: 0.0,
            with_amplitude: false,
            amplitude_gap_db: 2.0,
        }
    }

    pub fn fine(table: MaterialTable) -> Self {
        MeasurementSettings {
            rays_per_trace: 3,
            relative_heterogeneity: 0.30,
            position_error_m: 0.05,
            relative_drift: 0.02,
            ..MeasurementSettings::defaults(table)
        }
    }

    pub fn are_fine(&self) -> bool {
        self.rays_per_trace > 1
            || self.relative_heterogeneity > 0.0
            || self.position_error_m > 0.0
            || self.relative_drift > 0.0
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_strictly_positive("radar_frequency_hz", self.radar_frequency_hz)?;
        check_strictly_positive("peak_gap_s", self.peak_gap_s)?;
        check_strictly_positive("xray_exposure_time_s", self.xray_exposure_time_s)?;
        check_strictly_positive("muon_exposure_time_s", self.muon_exposure_time_s)?;
        check_strictly_positive("receiver_depth_m", self.receiver_depth_m)?;
        base::error::check_fraction("outlier_probability", self.outlier_probability)?;
        base::error::check_fraction("relative_heterogeneity", self.relative_heterogeneity)?;
        base::error::check_positive("position_error_m", self.position_error_m)?;
        base::error::check_positive("relative_drift", self.relative_drift)?;
        base::error::check_positive("mute_depth_m", self.mute_depth_m)?;
        check_strictly_positive("amplitude_gap_db", self.amplitude_gap_db)?;
        if self.trace_count == 0 {
            return Err(GprError::MalformedFile(
                "a profile without a trace measures nothing".to_string(),
            ));
        }
        if self.rays_per_trace == 0 {
            return Err(GprError::MalformedFile(
                "at least one ray per trace is needed".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeasurementSet {
    pub radar_reflection: Option<Measurement>,
    pub radar_amplitude: Option<Measurement>,
    pub croque_monsieur: Option<Measurement>,
    pub xrays: Option<Measurement>,
    pub muons: Option<Measurement>,
    pub refusal: Vec<String>,
}

impl MeasurementSet {
    pub fn every(&self) -> Vec<&Measurement> {
        [
            &self.radar_reflection,
            &self.radar_amplitude,
            &self.croque_monsieur,
            &self.xrays,
            &self.muons,
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    pub fn usable_sensor_count(&self) -> usize {
        self.every().len()
    }
}

fn point_de_surface(scene: &Scene, fraction: f64) -> Point3 {
    let minimum = &scene.extent.minimum;
    let maximum = &scene.extent.maximum;
    match scene.inspected_surface.nature {
        base::scene::SurfaceNature::Soil => Point3::new(
            minimum.x + fraction * (maximum.x - minimum.x),
            0.5 * (minimum.y + maximum.y),
            0.0,
        ),
        _ => Point3::new(
            0.0,
            minimum.y + fraction * (maximum.y - minimum.y),
            0.5 * (minimum.z + maximum.z),
        ),
    }
}

fn deep_point(scene: &Scene, surface: &Point3, depth_m: f64) -> Result<Point3, GprError> {
    let normal = scene.inspected_surface.normal.normalize()?;
    Ok(Point3::new(
        surface.x + depth_m * normal.x,
        surface.y + depth_m * normal.y,
        surface.z + depth_m * normal.z,
    ))
}

fn receiver_depth(scene: &Scene, requested_m: f64) -> f64 {
    let background = scene.background.total_thickness_m();
    requested_m.min(background - 0.15).max(0.5)
}

#[allow(clippy::too_many_arguments)]
fn blank_measurement(
    id: &str,
    sensor: Sensor,
    scene: &Scene,
    transmitters: Vec<Exposure>,
    receivers: Vec<Exposure>,
    unit: &str,
    axis_step: f64,
    noise: Noise,
) -> Result<Measurement, GprError> {
    let count = transmitters.len().max(receivers.len());
    Measurement::new(
        id,
        sensor,
        scene.frame.clone(),
        transmitters,
        receivers,
        Axis::regular_time(1, axis_step)?,
        Data::new(count, 1, unit, vec![0.0; count], Origin::Simulation)?,
        noise,
    )
}

fn shift_in_plane(scene: &Scene, point: &Point3, along: f64, across: f64) -> Point3 {
    match scene.inspected_surface.nature {
        base::scene::SurfaceNature::Soil => Point3::new(point.x + along, point.y + across, point.z),
        _ => Point3::new(point.x, point.y + along, point.z + across),
    }
}

fn radius_gap(count: usize, rank: usize) -> (f64, f64) {
    const FRESNEL_RADIUS_M: f64 = 0.35;
    if count <= 1 {
        return (0.0, 0.0);
    }
    let share = rank as f64 / (count as f64 - 1.0) - 0.5;
    (share * FRESNEL_RADIUS_M, share * FRESNEL_RADIUS_M * 0.5)
}

fn drift_factor(settings: &MeasurementSettings, index: usize, count: usize) -> f64 {
    if count <= 1 {
        return 1.0;
    }
    let share = index as f64 / (count as f64 - 1.0) - 0.5;
    1.0 + settings.relative_drift * share
}

fn shuffled_scene(scene: &Scene, amplitude: f64, sampler: &mut Sampler) -> Scene {
    let mut copy = scene.clone();
    for layer in &mut copy.background.layers {
        if layer.latents.material != "air" {
            layer.latents.porosity =
                (layer.latents.porosity * (1.0 + sampler.around(0.0, amplitude))).clamp(0.01, 0.60);
        }
    }
    for object in &mut copy.objects {
        if object.latents.material != "air" {
            object.latents.porosity = (object.latents.porosity
                * (1.0 + sampler.around(0.0, amplitude)))
            .clamp(0.01, 0.60);
        }
    }
    copy
}

fn one_trace(
    scene: &Scene,
    measurement: &Measurement,
    index: usize,
    along: f64,
    across: f64,
) -> Result<Measurement, GprError> {
    let mut alone_one = measurement.clone();
    let transmitter =
        &measurement.transmitter_poses[index.min(measurement.transmitter_poses.len() - 1)];
    let receiver = &measurement.receiver_poses[index.min(measurement.receiver_poses.len() - 1)];
    alone_one.transmitter_poses = vec![Exposure {
        position: shift_in_plane(scene, &transmitter.position, along, across),
        ..transmitter.clone()
    }];
    alone_one.receiver_poses = vec![Exposure {
        position: shift_in_plane(scene, &receiver.position, along, across),
        ..receiver.clone()
    }];
    alone_one.data = Data::new(1, 1, &measurement.data.unit, vec![0.0], Origin::Simulation)?;
    Ok(alone_one)
}

fn predict_finely(
    simulator: &dyn Simulator,
    scene: &Scene,
    measurement: &Measurement,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
) -> Result<Vec<f64>, GprError> {
    if !settings.are_fine() {
        return Ok(simulator.predict(scene, measurement)?.values);
    }
    let count = measurement.data.trace_count();
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let mut sum = 0.0;
        for rank in 0..settings.rays_per_trace {
            let (along, across) = radius_gap(settings.rays_per_trace, rank);
            let ray_scene = if settings.relative_heterogeneity > 0.0 {
                shuffled_scene(scene, settings.relative_heterogeneity, sampler)
            } else {
                scene.clone()
            };
            let alone_one = one_trace(scene, measurement, index, along, across)?;
            sum += simulator.predict(&ray_scene, &alone_one)?.values[0];
        }
        let average = sum / settings.rays_per_trace as f64;
        values.push(average * drift_factor(settings, index, count));
    }
    Ok(values)
}

fn scramble_positions(
    measurement: &mut Measurement,
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
) {
    if settings.position_error_m <= 0.0 {
        return;
    }
    let error_est = settings.position_error_m;
    for pose in measurement
        .transmitter_poses
        .iter_mut()
        .chain(measurement.receiver_poses.iter_mut())
    {
        pose.position = shift_in_plane(
            scene,
            &pose.position,
            error_est * normal_law(sampler),
            error_est * normal_law(sampler),
        );
        pose.position_uncertainty_m = pose.position_uncertainty_m.max(error_est);
    }
}

fn mark(measurement: &mut Measurement, seed: u64) {
    measurement.traceability = measurement
        .traceability
        .clone()
        .with_seed(seed)
        .with_warning("generated data: simulation, not a measurement");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    RadarReflection,
    RadarAmplitude,
    CroqueMonsieur,
    XRays,
    Muons,
}

impl Lane {
    pub fn every() -> [Lane; 5] {
        [
            Lane::RadarReflection,
            Lane::RadarAmplitude,
            Lane::CroqueMonsieur,
            Lane::XRays,
            Lane::Muons,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            Lane::RadarReflection => "reflection radar",
            Lane::RadarAmplitude => "amplitude radar",
            Lane::CroqueMonsieur => "croque-monsieur",
            Lane::XRays => "X-rays",
            Lane::Muons => "muons",
        }
    }

    fn seed(&self, seed: u64) -> u64 {
        seed ^ match self {
            Lane::RadarReflection => 0x5244_5F52_4546_4C58,
            Lane::RadarAmplitude => 0x414D_504C_4954_5544,
            Lane::CroqueMonsieur => 0x4352_4F51_5545_4D4F,
            Lane::XRays => 0x5241_594F_4E53_5F58,
            Lane::Muons => 0x4D55_4F4E_535F_4D55,
        }
    }
}

pub fn measure_a_lane(
    scene: &Scene,
    settings: &MeasurementSettings,
    seed: u64,
    lane: Lane,
) -> Result<(Option<Measurement>, Vec<String>), GprError> {
    settings.check()?;
    scene.check()?;
    let mut refusal = Vec::new();
    let mut sampler = Sampler::from_seed(lane.seed(seed));
    let measurement = match lane {
        Lane::RadarReflection => {
            measure_radar_reflection(scene, settings, &mut sampler, &mut refusal)?
        }
        Lane::RadarAmplitude => {
            measure_radar_amplitude(scene, settings, &mut sampler, &mut refusal)?
        }
        Lane::CroqueMonsieur => {
            measure_croque_monsieur(scene, settings, &mut sampler, &mut refusal)?
        }
        Lane::XRays => measure_xrays(scene, settings, &mut sampler, &mut refusal)?,
        Lane::Muons => measure_muons(scene, settings, &mut sampler, &mut refusal)?,
    };
    Ok((measurement, refusal))
}

pub fn measure(
    scene: &Scene,
    settings: &MeasurementSettings,
    seed: u64,
) -> Result<MeasurementSet, GprError> {
    settings.check()?;
    scene.check()?;
    let mut refusal = Vec::new();

    let radar_reflection = measure_radar_reflection(
        scene,
        settings,
        &mut Sampler::from_seed(seed ^ 0x5244_5F52_4546_4C58),
        &mut refusal,
    )?;
    let radar_amplitude = if settings.with_amplitude {
        measure_radar_amplitude(
            scene,
            settings,
            &mut Sampler::from_seed(seed ^ 0x414D_504C_4954_5544),
            &mut refusal,
        )?
    } else {
        None
    };
    let croque_monsieur = measure_croque_monsieur(
        scene,
        settings,
        &mut Sampler::from_seed(seed ^ 0x4352_4F51_5545_4D4F),
        &mut refusal,
    )?;
    let xrays = measure_xrays(
        scene,
        settings,
        &mut Sampler::from_seed(seed ^ 0x5241_594F_4E53_5F58),
        &mut refusal,
    )?;
    let muons = measure_muons(
        scene,
        settings,
        &mut Sampler::from_seed(seed ^ 0x4D55_4F4E_535F_4D55),
        &mut refusal,
    )?;

    Ok(MeasurementSet {
        radar_reflection,
        radar_amplitude,
        croque_monsieur,
        xrays,
        muons,
        refusal,
    })
}

fn measure_radar_reflection(
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
    refusal: &mut Vec<String>,
) -> Result<Option<Measurement>, GprError> {
    let simulator =
        RadarReflectionSimulator::new(settings.table.clone(), settings.radar_frequency_hz)?
            .under_roadway(settings.mute_depth_m);
    let mut transmitters = Vec::with_capacity(settings.trace_count);
    let mut receivers = Vec::with_capacity(settings.trace_count);
    for index in 0..settings.trace_count {
        let fraction = (index as f64 + 0.5) / settings.trace_count as f64;
        let surface = point_de_surface(scene, fraction);
        let mut pose = Exposure::from_position(surface);
        pose.position_uncertainty_m = 0.03;
        pose.instant_s = index as f64 * 0.1;
        transmitters.push(pose.clone());
        let mut receiving = pose;
        receiving.position = shift_in_plane(scene, &receiving.position, 0.2, 0.0);
        receivers.push(receiving);
    }

    let mut measurement = blank_measurement(
        &format!("{}-radar-reflection", scene.id),
        Sensor::radar_reflection(settings.radar_frequency_hz),
        scene,
        transmitters,
        receivers,
        "s",
        1e-10,
        Noise::mixture(settings.peak_gap_s, settings.outlier_probability, 20.0)?,
    )?;

    match predict_finely(&simulator, scene, &measurement, settings, sampler) {
        Ok(prediction) => {
            measurement.data.values = prediction
                .iter()
                .map(|value| {
                    peak_noise(
                        sampler,
                        *value,
                        settings.peak_gap_s,
                        settings.outlier_probability,
                    )
                    .max(0.0)
                })
                .collect();
            scramble_positions(&mut measurement, scene, settings, sampler);
            mark(&mut measurement, sampler.seed());
            measurement.check()?;
            Ok(Some(measurement))
        }
        Err(error_est) => {
            refusal.push(format!("reflection radar: {error_est}"));
            Ok(None)
        }
    }
}

fn measure_radar_amplitude(
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
    refusal: &mut Vec<String>,
) -> Result<Option<Measurement>, GprError> {
    let simulator =
        RadarReflectionSimulator::new(settings.table.clone(), settings.radar_frequency_hz)?
            .under_roadway(settings.mute_depth_m);
    let mut transmitters = Vec::with_capacity(settings.trace_count);
    let mut receivers = Vec::with_capacity(settings.trace_count);
    for index in 0..settings.trace_count {
        let fraction = (index as f64 + 0.5) / settings.trace_count as f64;
        let surface = point_de_surface(scene, fraction);
        let mut pose = Exposure::from_position(surface);
        pose.position_uncertainty_m = 0.03;
        pose.instant_s = index as f64 * 0.1;
        transmitters.push(pose.clone());
        let mut receiving = pose;
        receiving.position = shift_in_plane(scene, &receiving.position, 0.2, 0.0);
        receivers.push(receiving);
    }

    let mut measurement = blank_measurement(
        &format!("{}-radar-amplitude", scene.id),
        Sensor::radar_reflection(settings.radar_frequency_hz),
        scene,
        transmitters,
        receivers,
        "dB",
        1e-10,
        Noise::gaussian(settings.amplitude_gap_db)?,
    )?;

    match predict_finely(&simulator, scene, &measurement, settings, sampler) {
        Ok(prediction) => {
            measurement.data.values = prediction
                .iter()
                .map(|attenuation| attenuation + settings.amplitude_gap_db * normal_law(sampler))
                .collect();
            scramble_positions(&mut measurement, scene, settings, sampler);
            mark(&mut measurement, sampler.seed());
            measurement.check()?;
            Ok(Some(measurement))
        }
        Err(error_est) => {
            refusal.push(format!("radar amplitude: {error_est}"));
            Ok(None)
        }
    }
}

fn measure_croque_monsieur(
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
    refusal: &mut Vec<String>,
) -> Result<Option<Measurement>, GprError> {
    let simulator =
        CroqueMonsieurSimulator::new(settings.table.clone(), settings.radar_frequency_hz)?;
    let depth = receiver_depth(scene, settings.receiver_depth_m);

    let mut transmitters = Vec::with_capacity(settings.trace_count);
    let mut receivers = Vec::with_capacity(settings.trace_count);
    for index in 0..settings.trace_count {
        let fraction = (index as f64 + 0.5) / settings.trace_count as f64;
        let surface = point_de_surface(scene, fraction);
        let mut transmitting = Exposure::from_position(surface);
        transmitting.position_uncertainty_m = 0.03;
        transmitting.instant_s = index as f64 * 0.5;
        transmitters.push(transmitting);

        let mut receiving = Exposure::from_position(deep_point(scene, &surface, depth)?);
        receiving.position_uncertainty_m = 0.30;
        receiving.instant_s = index as f64 * 0.5;
        receivers.push(receiving);
    }

    let mut sensor = Sensor::radar_transmission(settings.radar_frequency_hz);
    sensor.brand = "synchronized carts".to_string();
    let mut measurement = blank_measurement(
        &format!("{}-croque-monsieur", scene.id),
        sensor,
        scene,
        transmitters,
        receivers,
        "s",
        1e-10,
        Noise::mixture(settings.peak_gap_s, settings.outlier_probability, 20.0)?,
    )?;

    match predict_finely(&simulator, scene, &measurement, settings, sampler) {
        Ok(prediction) => {
            measurement.data.values = prediction
                .iter()
                .map(|value| {
                    peak_noise(
                        sampler,
                        *value,
                        settings.peak_gap_s,
                        settings.outlier_probability,
                    )
                    .max(0.0)
                })
                .collect();
            scramble_positions(&mut measurement, scene, settings, sampler);
            mark(&mut measurement, sampler.seed());
            measurement.check()?;
            Ok(Some(measurement))
        }
        Err(error_est) => {
            refusal.push(format!("croque-monsieur: {error_est}"));
            Ok(None)
        }
    }
}

fn measure_xrays(
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
    refusal: &mut Vec<String>,
) -> Result<Option<Measurement>, GprError> {
    let simulator = XRaySimulator::new(
        settings.table.clone(),
        settings.xray_energy_mev,
        settings.dose_rate_gray_per_minute,
    )?;
    let depth = receiver_depth(scene, settings.receiver_depth_m);

    let count = settings.trace_count.clamp(1, 8);
    let mut transmitters = Vec::with_capacity(count);
    let mut receivers = Vec::with_capacity(count);
    for index in 0..count {
        let fraction = (index as f64 + 0.5) / count as f64;
        let surface = point_de_surface(scene, fraction);
        transmitters.push(Exposure::from_position(surface));
        receivers.push(Exposure::from_position(deep_point(scene, &surface, depth)?));
    }

    let mut sensor = Sensor::radar_reflection(0.0);
    sensor.physics = SensorPhysics::XRays;
    sensor.center_frequency_hz = 0.0;
    sensor.characteristic_energy_j = base::units::mev_to_joules(settings.xray_energy_mev);
    sensor.brand = "linac".to_string();

    let mut measurement = blank_measurement(
        &format!("{}-xrays", scene.id),
        sensor,
        scene,
        transmitters,
        receivers,
        "1/s",
        1.0,
        Noise::poisson(settings.xray_exposure_time_s)?,
    )?;

    match predict_finely(&simulator, scene, &measurement, settings, sampler) {
        Ok(prediction) => {
            let pose = settings.xray_exposure_time_s;
            measurement.data.values = prediction
                .iter()
                .map(|rate| poisson_law(sampler, rate * pose) / pose)
                .collect();
            scramble_positions(&mut measurement, scene, settings, sampler);
            mark(&mut measurement, sampler.seed());
            measurement.check()?;
            Ok(Some(measurement))
        }
        Err(error_est) => {
            refusal.push(format!("X-rays: {error_est}"));
            Ok(None)
        }
    }
}

fn measure_muons(
    scene: &Scene,
    settings: &MeasurementSettings,
    sampler: &mut Sampler,
    refusal: &mut Vec<String>,
) -> Result<Option<Measurement>, GprError> {
    let simulator = MuonSimulator::new(settings.table.clone());
    let depth = receiver_depth(scene, settings.receiver_depth_m);

    let count = settings.trace_count.clamp(1, 4);
    let mut transmitters = Vec::with_capacity(count);
    let mut receivers = Vec::with_capacity(count);
    for index in 0..count {
        let fraction = (index as f64 + 0.5) / count as f64;
        let surface = point_de_surface(scene, fraction);
        transmitters.push(Exposure::from_position(surface));
        receivers.push(Exposure::from_position(deep_point(scene, &surface, depth)?));
    }

    let mut sensor = Sensor::radar_reflection(0.0);
    sensor.physics = SensorPhysics::Muons;
    sensor.center_frequency_hz = 0.0;
    sensor.brand = "muon telescope".to_string();

    let factor =
        simulator.detector_area_m2 * simulator.solid_angle_sr * settings.muon_exposure_time_s;
    let mut measurement = blank_measurement(
        &format!("{}-muons", scene.id),
        sensor,
        scene,
        transmitters,
        receivers,
        "1/m2/s/sr",
        1.0,
        Noise::poisson(factor)?,
    )?;

    match predict_finely(&simulator, scene, &measurement, settings, sampler) {
        Ok(prediction) => {
            measurement.data.values = prediction
                .iter()
                .map(|flux| poisson_law(sampler, flux * factor) / factor)
                .collect();
            scramble_positions(&mut measurement, scene, settings, sampler);
            mark(&mut measurement, sampler.seed());
            measurement.check()?;
            Ok(Some(measurement))
        }
        Err(error_est) => {
            refusal.push(format!("muons: {error_est}"));
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{generate, Settings};
    use crate::truth::Texture;

    fn table() -> MaterialTable {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    fn settings() -> MeasurementSettings {
        MeasurementSettings::defaults(table())
    }

    #[test]
    fn street_gives_measurements_for_several_sensors() {
        let scene = generate(&Settings::street_with_pit(2077, Texture::Mixed)).unwrap();
        let measurements = measure(&scene.scene, &settings(), 1).unwrap();
        assert!(
            measurements.usable_sensor_count() >= 2,
            "only {} sensors: {:?}",
            measurements.usable_sensor_count(),
            measurements.refusal
        );
        for measurement in measurements.every() {
            assert!(measurement.check().is_ok(), "{}", measurement.id);
            assert_eq!(measurement.data.origin, Origin::Simulation);
            assert!(!measurement.traceability.warnings.is_empty());
        }
    }

    #[test]
    fn amplitude_is_measured_only_on_request() {
        let scene = generate(&Settings::street(5)).unwrap();
        assert!(measure(&scene.scene, &settings(), 1)
            .unwrap()
            .radar_amplitude
            .is_none());
        let with = measure(
            &scene.scene,
            &MeasurementSettings {
                with_amplitude: true,
                ..settings()
            },
            1,
        )
        .unwrap();
        let amplitude = with
            .radar_amplitude
            .expect("the amplitude must be measured");
        assert_eq!(amplitude.data.unit, "dB");
        for value in &amplitude.data.values {
            assert!(*value > 0.0 && *value < 140.0, "{value} dB");
        }
    }

    #[test]
    fn void_returns_stronger_echo_than_disturbed_fill() {
        use base::petrophysics::Latents;
        use base::scene::{Geometry, Object, ObjectType};
        let base = generate(&Settings::street(5)).unwrap().scene;
        let place = |material: &str, porosity: f64| {
            let mut scene = base.clone();
            scene.objects.clear();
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
                        Point3::new(
                            0.5 * (base.extent.minimum.x + base.extent.maximum.x),
                            0.5 * (base.extent.minimum.y + base.extent.maximum.y),
                            -1.2,
                        ),
                        Latents::wet(material, porosity, 0.5),
                    )
                    .unwrap(),
                )
                .unwrap();
            let settings = MeasurementSettings {
                with_amplitude: true,
                amplitude_gap_db: 1e-9,
                mute_depth_m: 0.40,
                ..settings()
            };
            let measurements = measure(&scene, &settings, 1).unwrap();
            let amplitude = measurements.radar_amplitude.unwrap();
            amplitude
                .data
                .values
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min)
        };
        let empty = place("air", 0.0);
        let disturbed = place("urban_fill", 0.45);
        assert!(empty < disturbed, "void {empty} dB, fill {disturbed} dB");
    }

    #[test]
    fn single_lane_gives_exactly_what_measure_would_have() {
        let scene = generate(&Settings::street(5)).unwrap();
        let settings = MeasurementSettings {
            with_amplitude: true,
            ..settings()
        };
        let every = measure(&scene.scene, &settings, 42).unwrap();
        for (lane, expected_value) in [
            (Lane::RadarReflection, &every.radar_reflection),
            (Lane::RadarAmplitude, &every.radar_amplitude),
            (Lane::CroqueMonsieur, &every.croque_monsieur),
            (Lane::XRays, &every.xrays),
            (Lane::Muons, &every.muons),
        ] {
            let (alone_one, _) = measure_a_lane(&scene.scene, &settings, 42, lane).unwrap();
            assert_eq!(&alone_one, expected_value, "{}", lane.label());
        }
        assert_eq!(Lane::every().len(), 5);
    }

    #[test]
    fn measurements_are_reproducible() {
        let scene = generate(&Settings::street(5)).unwrap();
        let single = measure(&scene.scene, &settings(), 42).unwrap();
        let two = measure(&scene.scene, &settings(), 42).unwrap();
        assert_eq!(single, two);
    }

    #[test]
    fn two_noise_seeds_give_two_different_sets() {
        let scene = generate(&Settings::street(5)).unwrap();
        let single = measure(&scene.scene, &settings(), 1).unwrap();
        let two = measure(&scene.scene, &settings(), 2).unwrap();
        assert_ne!(single, two);
    }

    #[test]
    fn radar_profile_has_requested_trace_count() {
        let scene = generate(&Settings::street(7)).unwrap();
        let mut settings = settings();
        settings.trace_count = 12;
        let measurements = measure(&scene.scene, &settings, 1).unwrap();
        if let Some(radar) = &measurements.radar_reflection {
            assert_eq!(radar.data.trace_count(), 12);
            assert_eq!(radar.transmitter_poses.len(), 12);
            assert_eq!(radar.receiver_poses.len(), 12);
        }
    }

    #[test]
    fn measured_times_stay_physically_plausible() {
        let scene = generate(&Settings::street(11)).unwrap();
        let measurements = measure(&scene.scene, &settings(), 1).unwrap();
        for measurement in [
            &measurements.radar_reflection,
            &measurements.croque_monsieur,
        ]
        .into_iter()
        .flatten()
        {
            for value in &measurement.data.values {
                assert!(*value >= 0.0, "negative time: {value}");
                assert!(*value < 500e-9, "time of {} ns", value * 1e9);
            }
        }
    }

    #[test]
    fn counting_noise_never_returns_negative_value() {
        for seed in 0..10 {
            let scene = generate(&Settings::street(seed)).unwrap();
            let measurements = measure(&scene.scene, &settings(), seed).unwrap();
            for measurement in [&measurements.xrays, &measurements.muons]
                .into_iter()
                .flatten()
            {
                for value in &measurement.data.values {
                    assert!(*value >= 0.0, "negative count: {value}");
                }
            }
        }
    }

    #[test]
    fn buried_receiver_stays_in_described_background() {
        let street = generate(&Settings::street(3)).unwrap();
        assert!((receiver_depth(&street.scene, 3.0) - 3.0).abs() < 1e-12);
        let wall = generate(&Settings::wall(3)).unwrap();
        let depth = receiver_depth(&wall.scene, 3.0);
        assert!(depth < wall.scene.background.total_thickness_m(), "{depth}");
    }

    #[test]
    fn wall_can_be_measured_too() {
        let wall = generate(&Settings::wall(13)).unwrap();
        let measurements = measure(&wall.scene, &settings(), 1).unwrap();
        assert!(
            measurements.usable_sensor_count() >= 2,
            "refusal: {:?}",
            measurements.refusal
        );
    }

    #[test]
    fn blind_sensor_is_rejected_with_its_reason() {
        use base::frames::{Extent, Frame};
        use base::petrophysics::Latents;
        use base::scene::{Background, InspectedSurface, Layer};
        let scene = Scene::new(
            "saline-clay",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -5.0), Point3::new(20.0, 6.0, 1.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "saline-clay",
                4.0,
                Latents {
                    porosity: 0.50,
                    water_saturation: 1.0,
                    salinity_g_per_liter: 4.0,
                    material: "clay".to_string(),
                    temperature_c: None,
                },
            )
            .unwrap()]),
        )
        .unwrap();
        let measurements = measure(&scene, &settings(), 1).unwrap();
        assert!(measurements.croque_monsieur.is_none());
        let reason = measurements
            .refusal
            .iter()
            .find(|text| text.contains("croque-monsieur"))
            .expect("the reason for the refusal must be recorded");
        assert!(reason.contains("out of range"), "{reason}");
        assert!(measurements.muons.is_some());
    }

    #[test]
    fn absurd_settings_are_rejected() {
        let scene = generate(&Settings::street(1)).unwrap();
        for bad in [
            MeasurementSettings {
                trace_count: 0,
                ..settings()
            },
            MeasurementSettings {
                peak_gap_s: 0.0,
                ..settings()
            },
            MeasurementSettings {
                rays_per_trace: 0,
                ..settings()
            },
            MeasurementSettings {
                relative_heterogeneity: 1.5,
                ..settings()
            },
            MeasurementSettings {
                position_error_m: -0.1,
                ..settings()
            },
        ] {
            assert!(measure(&scene.scene, &bad, 1).is_err());
        }
    }

    #[test]
    fn fine_model_does_not_give_same_data_as_fast_model() {
        let scene = generate(&Settings::street_with_pit(21, Texture::Mixed)).unwrap();
        let fast = measure(&scene.scene, &settings(), 7).unwrap();
        let end = measure(&scene.scene, &MeasurementSettings::fine(table()), 7).unwrap();

        let mut compared = 0;
        for (one, two) in [
            (&fast.radar_reflection, &end.radar_reflection),
            (&fast.croque_monsieur, &end.croque_monsieur),
            (&fast.xrays, &end.xrays),
            (&fast.muons, &end.muons),
        ] {
            if let (Some(one), Some(two)) = (one, two) {
                compared += 1;
                assert_ne!(
                    one.data.values, two.data.values,
                    "{}: the fine model changed nothing",
                    one.id
                );
            }
        }
        assert!(compared >= 2, "too few sensors compared");
        assert!(!settings().are_fine());
        assert!(MeasurementSettings::fine(table()).are_fine());
    }

    #[test]
    fn window_under_roadway_changes_measured_times() {
        let scene = generate(&Settings::street(41)).unwrap();
        let without = measure(&scene.scene, &settings(), 1).unwrap();
        let with = measure(
            &scene.scene,
            &MeasurementSettings {
                mute_depth_m: 0.40,
                ..settings()
            },
            1,
        )
        .unwrap();
        if let (Some(without), Some(with)) = (&without.radar_reflection, &with.radar_reflection) {
            for (without, with) in without.data.values.iter().zip(with.data.values.iter()) {
                assert!(
                    with + 1e-12 >= *without - 10.0 * 0.2e-9,
                    "{without} then {with}"
                );
            }
        }
    }

    #[test]
    fn fine_measurements_are_reproducible_too() {
        let scene = generate(&Settings::street(5)).unwrap();
        let fine = MeasurementSettings::fine(table());
        assert_eq!(
            measure(&scene.scene, &fine, 42).unwrap(),
            measure(&scene.scene, &fine, 42).unwrap()
        );
    }

    #[test]
    fn fine_model_records_imperfect_positions() {
        let scene = generate(&Settings::street(23)).unwrap();
        let end = measure(&scene.scene, &MeasurementSettings::fine(table()), 7).unwrap();
        let measurement = *end.every().first().expect("at least one sensor");
        let gaps: Vec<f64> = measurement
            .transmitter_poses
            .windows(2)
            .map(|pair| pair[1].position.distance(&pair[0].position))
            .collect();
        assert!(gaps.len() >= 2);
        let first_item = gaps[0];
        assert!(
            gaps.iter().any(|gap| (gap - first_item).abs() > 1e-6),
            "the recorded positions are too regular"
        );
        assert!(measurement.transmitter_poses[0].position_uncertainty_m >= 0.05);
    }

    #[test]
    fn drift_slides_along_profile() {
        let settings = MeasurementSettings {
            relative_drift: 0.2,
            ..settings()
        };
        assert!(drift_factor(&settings, 0, 10) < 1.0);
        assert!(drift_factor(&settings, 9, 10) > 1.0);
        assert_eq!(drift_factor(&settings, 0, 1), 1.0);
    }

    #[test]
    fn heterogeneity_shuffles_porosity_but_never_voids() {
        let scene = generate(&Settings::street_with_pit(29, Texture::Mixed)).unwrap();
        let mut sampler = Sampler::from_seed(1);
        let shuffled = shuffled_scene(&scene.scene, 0.3, &mut sampler);
        assert!(scene
            .scene
            .background
            .layers
            .iter()
            .zip(shuffled.background.layers.iter())
            .any(
                |(before, after)| (before.latents.porosity - after.latents.porosity).abs() > 1e-12
            ));
        for (before, after) in scene.scene.objects.iter().zip(shuffled.objects.iter()) {
            if before.latents.material == "air" {
                assert_eq!(before.latents.porosity, after.latents.porosity);
            }
        }
    }

    #[test]
    fn fast_model_consumes_no_draw() {
        let scene = generate(&Settings::street(31)).unwrap();
        let simulator = RadarReflectionSimulator::new(table(), 400e6).unwrap();
        let measurement = blank_measurement(
            "test",
            Sensor::radar_reflection(400e6),
            &scene.scene,
            vec![Exposure::from_position(point_de_surface(&scene.scene, 0.5))],
            vec![Exposure::from_position(point_de_surface(&scene.scene, 0.6))],
            "s",
            1e-10,
            Noise::gaussian(1e-10).unwrap(),
        )
        .unwrap();
        let mut control = Sampler::from_seed(5);
        let mut fast = Sampler::from_seed(5);
        predict_finely(
            &simulator,
            &scene.scene,
            &measurement,
            &settings(),
            &mut fast,
        )
        .unwrap();
        assert_eq!(fast.between(0.0, 1.0), control.between(0.0, 1.0));

        let mut end = Sampler::from_seed(5);
        let fine = MeasurementSettings::fine(table());
        predict_finely(&simulator, &scene.scene, &measurement, &fine, &mut end).unwrap();
        assert_ne!(
            end.between(0.0, 1.0),
            Sampler::from_seed(5).between(0.0, 1.0)
        );
    }

    #[test]
    fn noise_moves_measurements_away_from_truth_without_destroying_them() {
        let scene = generate(&Settings::street(17)).unwrap();
        let noiseless_settings = MeasurementSettings {
            peak_gap_s: 1e-15,
            outlier_probability: 0.0,
            ..settings()
        };
        let own = measure(&scene.scene, &noiseless_settings, 1).unwrap();
        let noisy = measure(&scene.scene, &settings(), 1).unwrap();
        if let (Some(own), Some(noisy)) = (&own.radar_reflection, &noisy.radar_reflection) {
            let gaps: Vec<f64> = own
                .data
                .values
                .iter()
                .zip(noisy.data.values.iter())
                .map(|(one, two)| (one - two).abs())
                .collect();
            let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
            assert!(mean > 0.0, "the noise changed nothing");
            assert!(mean < 20.0 * 0.2e-9, "mean gap of {} ns", mean * 1e9);
        }
    }
}
