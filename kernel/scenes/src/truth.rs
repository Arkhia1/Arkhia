use std::collections::BTreeMap;

use base::error::{check_fraction, GprError};
use base::frames::Point3;
use base::scene::{ObjectType, Scene};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SceneKind {
    Street,
    Wall,
}

impl SceneKind {
    pub fn label(&self) -> &'static str {
        match self {
            SceneKind::Street => "street",
            SceneKind::Wall => "wall",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Texture {
    Mixed,
    Layered,
}

impl Texture {
    pub fn label(&self) -> &'static str {
        match self {
            Texture::Mixed => "mixed",
            Texture::Layered => "layered",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrueObject {
    pub id: String,
    pub object_type: ObjectType,
    pub center: Point3,
    pub depth_m: f64,
    pub volume_m3: f64,
    pub is_funerary: bool,
    pub material: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PitTruth {
    pub id: String,
    pub length_m: f64,
    pub width_m: f64,
    pub top_depth_m: f64,
    pub thickness_m: f64,
    pub azimuth_rad: f64,
    pub cut_layers: usize,
    pub texture: Texture,
    pub saturation_contrast: f64,
    pub contains_coffin: bool,
    pub contains_nails: bool,
}

impl PitTruth {
    pub fn surface_m2(&self) -> f64 {
        self.length_m * self.width_m
    }

    pub fn matches_grave_template(&self) -> bool {
        (1.4..=2.6).contains(&self.length_m)
            && (0.4..=1.0).contains(&self.width_m)
            && self.length_m > self.width_m
    }

    pub fn check(&self) -> Result<(), GprError> {
        for (name, value) in [
            ("length_m", self.length_m),
            ("width_m", self.width_m),
            ("thickness_m", self.thickness_m),
            ("top_depth_m", self.top_depth_m),
        ] {
            base::error::check_strictly_positive(name, value)?;
        }
        if !self.azimuth_rad.is_finite() {
            return Err(GprError::out_of_domain(
                "azimuth_rad",
                self.azimuth_rad,
                "finite",
            ));
        }
        if !(-1.0..=1.0).contains(&self.saturation_contrast) {
            return Err(GprError::out_of_domain(
                "saturation_contrast",
                self.saturation_contrast,
                "[-1, 1]",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Truth {
    pub scene_id: String,
    pub seed: u64,
    pub kind: SceneKind,
    pub objects: Vec<TrueObject>,
    pub count_per_type: BTreeMap<String, usize>,
    pub contains_burial: bool,
    #[serde(default)]
    pub pit: Option<PitTruth>,
    pub background_saturation: f64,
    #[serde(default)]
    pub texture_blocks: usize,
    pub what_is_tested: String,
}

impl Truth {
    pub fn from_scene(
        scene: &Scene,
        seed: u64,
        kind: SceneKind,
        pit: Option<PitTruth>,
        what_is_tested: &str,
    ) -> Result<Self, GprError> {
        Truth::from_scene_with_parts(scene, seed, kind, pit, what_is_tested, &[])
    }

    pub fn from_scene_with_parts(
        scene: &Scene,
        seed: u64,
        kind: SceneKind,
        pit: Option<PitTruth>,
        what_is_tested: &str,
        parts: &[String],
    ) -> Result<Self, GprError> {
        scene.check()?;
        let mut objects = Vec::with_capacity(scene.objects.len());
        let mut count_per_type: BTreeMap<String, usize> = BTreeMap::new();
        let mut texture_blocks = 0;
        for object in &scene.objects {
            if parts.contains(&object.id) {
                texture_blocks += 1;
                continue;
            }
            let depth_m = scene.inspected_surface.depth(&object.center)?;
            objects.push(TrueObject {
                id: object.id.clone(),
                object_type: object.object_type,
                center: object.center,
                depth_m,
                volume_m3: object.geometry.volume_m3(),
                is_funerary: object.object_type.is_funerary(),
                material: object.latents.material.clone(),
            });
            *count_per_type
                .entry(object.object_type.label().to_string())
                .or_insert(0) += 1;
        }
        let background_saturation = scene
            .background
            .layers
            .last()
            .map(|layer| layer.latents.water_saturation)
            .unwrap_or(0.0);

        let truth = Truth {
            scene_id: scene.id.clone(),
            seed,
            kind,
            contains_burial: objects.iter().any(|object| object.is_funerary),
            objects,
            count_per_type,
            pit,
            background_saturation,
            texture_blocks,
            what_is_tested: what_is_tested.to_string(),
        };
        truth.check()?;
        Ok(truth)
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    pub fn funerary_count(&self) -> usize {
        self.objects
            .iter()
            .filter(|object| object.is_funerary)
            .count()
    }

    pub fn objects_of_type(&self, object_type: ObjectType) -> Vec<&TrueObject> {
        self.objects
            .iter()
            .filter(|object| object.object_type == object_type)
            .collect()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.scene_id.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "a truth without a scene identifier is useless".to_string(),
            ));
        }
        if self.what_is_tested.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "saying what the scene puts to the test is mandatory".to_string(),
            ));
        }
        check_fraction("background_saturation", self.background_saturation)?;
        let total: usize = self.count_per_type.values().sum();
        if total != self.objects.len() {
            return Err(GprError::MalformedFile(format!(
                "the count per type ({total}) does not match the number of objects ({})",
                self.objects.len()
            )));
        }
        if let Some(pit) = &self.pit {
            pit.check()?;
            if !self.objects.iter().any(|object| object.id == pit.id) {
                return Err(GprError::MalformedFile(format!(
                    "the truth describes a pit \"{}\" missing from the object list",
                    pit.id
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base::frames::{Extent, Frame};
    use base::petrophysics::Latents;
    use base::scene::{Background, Geometry, InspectedSurface, Layer, Object};

    fn street_with_pit() -> Scene {
        let mut scene = Scene::new(
            "test-street-truth",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05)).unwrap(),
                Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20)).unwrap(),
                Layer::new("fill", 3.62, Latents::wet("urban_fill", 0.30, 0.50)).unwrap(),
            ]),
        )
        .unwrap();
        scene
            .add_object(
                Object::new(
                    "pit-01",
                    ObjectType::Pit,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 0.3,
                        half_z_m: 0.4,
                    },
                    Point3::new(8.0, 3.0, -1.2),
                    Latents::wet("urban_fill", 0.45, 0.60),
                )
                .unwrap(),
            )
            .unwrap();
        scene
            .add_object(
                Object::new(
                    "aep-12",
                    ObjectType::Utility,
                    Geometry::Cylinder {
                        radius_m: 0.1,
                        length_m: 20.0,
                    },
                    Point3::new(10.0, 1.5, -0.9),
                    Latents::dry("cast_iron", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        scene
    }

    fn reference_pit() -> PitTruth {
        PitTruth {
            id: "pit-01".to_string(),
            length_m: 2.0,
            width_m: 0.6,
            top_depth_m: 0.8,
            thickness_m: 0.8,
            azimuth_rad: std::f64::consts::FRAC_PI_2,
            cut_layers: 2,
            texture: Texture::Mixed,
            saturation_contrast: 0.10,
            contains_coffin: false,
            contains_nails: true,
        }
    }

    #[test]
    fn truth_is_derived_from_scene() {
        let scene = street_with_pit();
        let truth = Truth::from_scene(
            &scene,
            2077,
            SceneKind::Street,
            Some(reference_pit()),
            "low-contrast filled pit under a roadway",
        )
        .unwrap();
        assert_eq!(truth.object_count(), 2);
        assert_eq!(truth.funerary_count(), 1);
        assert!(truth.contains_burial);
        assert_eq!(truth.seed, 2077);
        assert_eq!(truth.kind, SceneKind::Street);
    }

    #[test]
    fn truth_counts_objects_by_type() {
        let truth = Truth::from_scene(
            &street_with_pit(),
            1,
            SceneKind::Street,
            Some(reference_pit()),
            "test",
        )
        .unwrap();
        assert_eq!(truth.count_per_type.get("pit"), Some(&1));
        assert_eq!(truth.count_per_type.get("buried utility"), Some(&1));
        assert_eq!(truth.objects_of_type(ObjectType::Pit).len(), 1);
        assert!(truth.objects_of_type(ObjectType::Vault).is_empty());
    }

    #[test]
    fn truth_keeps_each_object_depth() {
        let truth = Truth::from_scene(
            &street_with_pit(),
            1,
            SceneKind::Street,
            Some(reference_pit()),
            "test",
        )
        .unwrap();
        let pit = &truth.objects_of_type(ObjectType::Pit)[0];
        assert!((pit.depth_m - 1.2).abs() < 1e-12);
        assert!((pit.volume_m3 - 0.96).abs() < 1e-12);
    }

    #[test]
    fn truth_without_trial_sentence_is_rejected() {
        assert!(Truth::from_scene(
            &street_with_pit(),
            1,
            SceneKind::Street,
            Some(reference_pit()),
            "   ",
        )
        .is_err());
    }

    #[test]
    fn pit_missing_from_objects_is_rejected() {
        let mut pit = reference_pit();
        pit.id = "ghost-pit".to_string();
        let error_est =
            Truth::from_scene(&street_with_pit(), 1, SceneKind::Street, Some(pit), "test")
                .unwrap_err();
        assert!(error_est.to_string().contains("ghost-pit"), "{error_est}");
    }

    #[test]
    fn grave_template_is_recognized() {
        let pit = reference_pit();
        assert!(pit.matches_grave_template());
        assert!((pit.surface_m2() - 1.2).abs() < 1e-12);

        let mut decided = reference_pit();
        decided.length_m = 20.0;
        decided.width_m = 0.5;
        assert!(!decided.matches_grave_template());

        let mut squared = reference_pit();
        squared.width_m = 2.0;
        assert!(!squared.matches_grave_template());
    }

    #[test]
    fn pit_with_absurd_dimensions_is_rejected() {
        let mut pit = reference_pit();
        pit.length_m = 0.0;
        assert!(pit.check().is_err());
        let mut pit = reference_pit();
        pit.saturation_contrast = 1.5;
        assert!(pit.check().is_err());
    }

    #[test]
    fn both_textures_carry_a_label() {
        assert_eq!(Texture::Mixed.label(), "mixed");
        assert_eq!(Texture::Layered.label(), "layered");
        assert_eq!(SceneKind::Street.label(), "street");
        assert_eq!(SceneKind::Wall.label(), "wall");
    }

    #[test]
    fn truth_round_trips_json_losslessly() {
        let truth = Truth::from_scene(
            &street_with_pit(),
            2077,
            SceneKind::Street,
            Some(reference_pit()),
            "low-contrast filled pit",
        )
        .unwrap();
        let text = base::storage::to_text(&truth).unwrap();
        let reread_one: Truth = base::storage::from_text(&text).unwrap();
        assert_eq!(truth, reread_one);
    }
}
