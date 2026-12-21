use base::error::GprError;
use base::frames::{Extent, Frame, Point3};
use base::materials::MaterialTable;
use base::measurement::{Measurement, SensorPhysics};
use base::petrophysics::Latents;
use base::scene::{Background, Geometry, InspectedSurface, Layer, Object, ObjectType, Scene};
use base::simulator::{Prediction, Simulator};
use physics::croque_monsieur::CroqueMonsieurSimulator;
use physics::muons::MuonSimulator;
use physics::radar_reflection::RadarReflectionSimulator;
use physics::xrays::XRaySimulator;

use crate::budget::Budget;
use crate::objects::State;
use crate::parameters::Parameters;

#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    pub length_m: f64,
    pub width_m: f64,
    pub bedrock_depth_m: f64,
    pub fill_material: String,
    pub asphalt_material: String,
    pub gravel_material: String,
    pub gravel_thickness_m: f64,
    pub gravel_porosity: f64,
    pub mute_depth_m: f64,
    pub saturation: f64,
    pub bedrock_thickness_m: f64,
    pub bedrock_material: String,
    pub bedrock_porosity: f64,
    pub half_target_m: (f64, f64, f64),
}

impl Template {
    pub fn de_reference() -> Self {
        Template {
            length_m: 20.0,
            width_m: 6.0,
            bedrock_depth_m: 2.60,
            fill_material: "urban_fill".to_string(),
            asphalt_material: "asphalt".to_string(),
            gravel_material: "gravel".to_string(),
            gravel_thickness_m: 0.25,
            gravel_porosity: 0.20,
            mute_depth_m: 0.40,
            saturation: 0.50,
            bedrock_thickness_m: 1.40,
            bedrock_material: "limestone".to_string(),
            bedrock_porosity: 0.15,
            half_target_m: (1.0, 0.30, 0.25),
        }
    }

    pub fn total_thickness_m(&self) -> f64 {
        self.bedrock_depth_m + self.bedrock_thickness_m
    }

    pub fn layers(&self, parameters: &Parameters) -> Result<Vec<Layer>, GprError> {
        let bedrock = if parameters.bedrock_depth_m > 0.0 {
            parameters.bedrock_depth_m
        } else {
            self.bedrock_depth_m
        };
        self.shifted_layers(parameters.porosity, parameters.asphalt_thickness_m, bedrock)
    }

    pub fn shifted_layers(
        &self,
        fill_porosity: f64,
        asphalt_thickness_m: f64,
        bedrock_depth_m: f64,
    ) -> Result<Vec<Layer>, GprError> {
        let fill_m = bedrock_depth_m - asphalt_thickness_m - self.gravel_thickness_m;
        if fill_m <= 0.0 {
            return Err(GprError::out_of_domain(
                "fill thickness",
                fill_m,
                "a roadway that does not eat the whole fill",
            ));
        }
        Ok(vec![
            Layer::new(
                "asphalt",
                asphalt_thickness_m,
                Latents::dry(&self.asphalt_material, 0.05),
            )?,
            Layer::new(
                "gravel",
                self.gravel_thickness_m,
                Latents::wet(&self.gravel_material, self.gravel_porosity, self.saturation),
            )?,
            Layer::new(
                "fill",
                fill_m,
                Latents::wet(&self.fill_material, fill_porosity, self.saturation),
            )?,
            Layer::new(
                "bedrock",
                self.total_thickness_m() - bedrock_depth_m,
                Latents::wet(
                    &self.bedrock_material,
                    self.bedrock_porosity,
                    self.saturation,
                ),
            )?,
        ])
    }

    pub fn scene(&self, id: &str, parameters: &Parameters) -> Result<Scene, GprError> {
        let extent = Extent::new(
            Point3::new(0.0, 0.0, -self.total_thickness_m()),
            Point3::new(self.length_m, self.width_m, 1.0),
        )?;
        let background = Background::from_layers(self.layers(parameters)?);
        let mut scene = Scene::new(
            id,
            Frame::france_example(),
            InspectedSurface::soil(),
            extent,
            background,
        )?;
        scene.add_object(self.target(parameters)?)?;
        Ok(scene)
    }

    pub fn state_scene(&self, id: &str, state: &State) -> Result<Scene, GprError> {
        let extent = Extent::new(
            Point3::new(0.0, 0.0, -self.total_thickness_m()),
            Point3::new(self.length_m, self.width_m, 1.0),
        )?;
        let background = Background::from_layers(self.shifted_layers(
            state.background.porosity,
            state.background.asphalt_thickness_m,
            self.bedrock_depth_m,
        )?);
        let mut scene = Scene::new(
            id,
            Frame::france_example(),
            InspectedSurface::soil(),
            extent,
            background,
        )?;
        for (rank, object) in state.objects.iter().enumerate() {
            scene.add_object(Object::new(
                &format!("object-{:02}", rank + 1),
                object.nature.object_type(),
                object.nature.geometry(object.half_length_m),
                Point3::new(object.x_m, 0.5 * self.width_m, -object.depth_m),
                object.nature.latents(),
            )?)?;
        }
        Ok(scene)
    }

    pub fn target(&self, parameters: &Parameters) -> Result<Object, GprError> {
        Object::new(
            "target",
            ObjectType::Coffin,
            Geometry::Box {
                half_x_m: self.half_target_m.0,
                half_y_m: self.half_target_m.1,
                half_z_m: self.half_target_m.2,
            },
            Point3::new(parameters.x_m, 0.5 * self.width_m, -parameters.depth_m),
            Latents::dry("air", 0.0),
        )
    }
}

pub struct FastModel {
    template: Template,
    budget: Budget,
    table: MaterialTable,
    reflection: RadarReflectionSimulator,
    transmission: CroqueMonsieurSimulator,
    xrays: XRaySimulator,
    muons: MuonSimulator,
}

impl FastModel {
    pub fn new(
        table: MaterialTable,
        template: Template,
        radar_frequency_hz: f64,
        xray_energy_mev: f64,
        dose_rate_gray_per_minute: f64,
    ) -> Result<Self, GprError> {
        let window = template.mute_depth_m;
        Ok(FastModel {
            template,
            table: table.clone(),
            budget: Budget::de_reference(),
            reflection: RadarReflectionSimulator::new(table.clone(), radar_frequency_hz)?
                .under_roadway(window),
            transmission: CroqueMonsieurSimulator::new(table.clone(), radar_frequency_hz)?,
            xrays: XRaySimulator::new(table.clone(), xray_energy_mev, dose_rate_gray_per_minute)?,
            muons: MuonSimulator::new(table),
        })
    }

    pub fn template(&self) -> &Template {
        &self.template
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }

    pub fn table(&self) -> &MaterialTable {
        &self.table
    }

    pub fn with_budget(mut self, budget: Budget) -> Self {
        let s = budget.xray_heterogeneity;
        self.xrays.mass_heterogeneity = if s.is_finite() && s >= 0.0 { s } else { 0.0 };
        FastModel { budget, ..self }
    }

    pub fn xrays(&self) -> &XRaySimulator {
        &self.xrays
    }

    pub fn xray_columns(
        &self,
        parameters: &Parameters,
        measurement: &Measurement,
    ) -> Result<Vec<(f64, f64)>, GprError> {
        let scene = self.scene(parameters)?;
        (0..measurement.data.trace_count())
            .map(|index| {
                let transmitter = &measurement.transmitter_poses
                    [index.min(measurement.transmitter_poses.len() - 1)];
                let receiver =
                    &measurement.receiver_poses[index.min(measurement.receiver_poses.len() - 1)];
                let transmission =
                    self.xrays
                        .transmit(&scene, &transmitter.position, &receiver.position)?;
                Ok((
                    transmission.areal_mass_g_per_cm2,
                    transmission.length_m + self.xrays.source_height_m,
                ))
            })
            .collect()
    }

    pub fn scene(&self, parameters: &Parameters) -> Result<Scene, GprError> {
        self.template.scene("fast-model", parameters)
    }

    pub fn predict_on(
        &self,
        scene: &Scene,
        measurement: &Measurement,
    ) -> Result<Prediction, GprError> {
        match measurement.sensor.physics {
            SensorPhysics::RadarReflection => self.reflection.predict(scene, measurement),
            SensorPhysics::RadarTransmission => self.transmission.predict(scene, measurement),
            SensorPhysics::XRays => self.xrays.predict(scene, measurement),
            SensorPhysics::Muons => self.muons.predict(scene, measurement),
            other => Err(GprError::MalformedFile(format!(
                "no simulator for the physics \"{}\"",
                other.label()
            ))),
        }
    }

    pub fn predict(
        &self,
        parameters: &Parameters,
        measurement: &Measurement,
    ) -> Result<Prediction, GprError> {
        self.predict_on(&self.scene(parameters)?, measurement)
    }

    pub fn state_scene(&self, state: &State) -> Result<Scene, GprError> {
        self.template.state_scene("fast-model", state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    fn model() -> FastModel {
        FastModel::new(table(), Template::de_reference(), 400e6, 6.0, 3.0).unwrap()
    }

    #[test]
    fn model_scene_carries_a_target_and_the_roadway() {
        let scene = model()
            .scene(&Parameters::new(10.0, 1.2, 0.35, 0.12))
            .unwrap();
        assert_eq!(scene.objects.len(), 1);
        let names: Vec<&str> = scene
            .background
            .layers
            .iter()
            .map(|layer| layer.name.as_str())
            .collect();
        assert_eq!(names, vec!["asphalt", "gravel", "fill", "bedrock"]);
        assert!(scene.check().is_ok());
        assert_eq!(scene.objects[0].center.z, -1.2);
        let thick = model()
            .scene(&Parameters::new(10.0, 1.2, 0.35, 0.20))
            .unwrap();
        assert!(
            (scene.background.total_thickness_m() - thick.background.total_thickness_m()).abs()
                < 1e-12
        );
    }

    #[test]
    fn multi_object_scene_builds() {
        use crate::objects::{Nature, State, UnknownBackground, UnknownObject};
        let state = State {
            background: UnknownBackground {
                porosity: 0.35,
                asphalt_thickness_m: 0.12,
            },
            objects: vec![
                UnknownObject::new(5.0, 0.80, 0.20, Nature::Utility),
                UnknownObject::new(12.0, 1.30, 1.00, Nature::Burial),
            ],
        };
        let scene = model().state_scene(&state).unwrap();
        assert_eq!(scene.objects.len(), 2);
        assert_eq!(scene.objects[0].id, "object-01");
        assert_eq!(scene.objects[1].latents.material, "air");
        assert!(scene.check().is_ok());
        let empty = model()
            .state_scene(&State::empty(state.background))
            .unwrap();
        assert_eq!(empty.objects.len(), 0);
        assert!(empty.check().is_ok());
    }

    #[test]
    fn thicker_roadway_delays_all_echoes() {
        let model = model();
        let measurement = crate::experiments::radar_reflection_measurement(10.0);
        let thin = model
            .predict(&Parameters::new(10.0, 1.2, 0.35, 0.06), &measurement)
            .unwrap();
        let thick_one = model
            .predict(&Parameters::new(10.0, 1.2, 0.35, 0.20), &measurement)
            .unwrap();
        assert!(
            thick_one.values[0] < thin.values[0],
            "{} then {}",
            thin.values[0],
            thick_one.values[0]
        );
    }

    #[test]
    fn deeper_target_gives_later_echo() {
        let model = model();
        let measurement = crate::experiments::radar_reflection_measurement(10.0);
        let tot = model
            .predict(&Parameters::new(10.0, 0.8, 0.35, 0.12), &measurement)
            .unwrap();
        let late = model
            .predict(&Parameters::new(10.0, 1.8, 0.35, 0.12), &measurement)
            .unwrap();
        assert!(
            late.values[0] > tot.values[0],
            "{} then {}",
            tot.values[0],
            late.values[0]
        );
    }

    #[test]
    fn higher_porosity_slows_the_wave() {
        let model = model();
        let measurement = crate::experiments::radar_reflection_measurement(10.0);
        let dry = model
            .predict(&Parameters::new(10.0, 1.2, 0.20, 0.12), &measurement)
            .unwrap();
        let wet = model
            .predict(&Parameters::new(10.0, 1.2, 0.50, 0.12), &measurement)
            .unwrap();
        assert!(wet.values[0] > dry.values[0]);
    }
}
