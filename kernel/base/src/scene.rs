use serde::{Deserialize, Serialize};

use crate::error::{check_fraction, check_positive, check_strictly_positive, GprError};
use crate::frames::{Extent, Frame, Point3, Vector3};
use crate::petrophysics::Latents;
use crate::traceability::Traceability;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceNature {
    Soil,
    Wall,
    Arch,
    Ceiling,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectedSurface {
    pub nature: SurfaceNature,
    pub normal: Vector3,
    pub origin: Point3,
}

impl InspectedSurface {
    pub fn soil() -> Self {
        InspectedSurface {
            nature: SurfaceNature::Soil,
            normal: Vector3::new(0.0, 0.0, -1.0),
            origin: Point3::origin(),
        }
    }

    pub fn wall(horizontal_direction: Vector3) -> Result<Self, GprError> {
        let normal = horizontal_direction.normalize()?;
        Ok(InspectedSurface {
            nature: SurfaceNature::Wall,
            normal,
            origin: Point3::origin(),
        })
    }

    pub fn arch(origin: Point3) -> Self {
        InspectedSurface {
            nature: SurfaceNature::Arch,
            normal: Vector3::new(0.0, 0.0, 1.0),
            origin,
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        let normal = self.normal.normalize()?;
        match self.nature {
            SurfaceNature::Soil => {
                if normal.z >= 0.0 {
                    return Err(GprError::out_of_domain(
                        "normal.z of a soil",
                        normal.z,
                        "< 0 (looking down)",
                    ));
                }
            }
            SurfaceNature::Arch | SurfaceNature::Ceiling => {
                if normal.z <= 0.0 {
                    return Err(GprError::out_of_domain(
                        "normal.z of a vault or a ceiling",
                        normal.z,
                        "> 0 (looking up)",
                    ));
                }
            }
            SurfaceNature::Wall => {
                if normal.z.abs() > 0.5 {
                    return Err(GprError::out_of_domain(
                        "normal.z of a wall",
                        normal.z,
                        "close to 0 (horizontal pointing)",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn depth(&self, point: &Point3) -> Result<f64, GprError> {
        let normal = self.normal.normalize()?;
        let gap = Vector3::new(
            point.x - self.origin.x,
            point.y - self.origin.y,
            point.z - self.origin.z,
        );
        Ok(gap.dot_product(&normal))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub thickness_m: f64,
    pub latents: Latents,
}

impl Layer {
    pub fn new(name: &str, thickness_m: f64, latents: Latents) -> Result<Self, GprError> {
        let layer = Layer {
            name: name.to_string(),
            thickness_m,
            latents,
        };
        layer.check()?;
        Ok(layer)
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_strictly_positive("thickness_m", self.thickness_m)?;
        self.latents.check()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomField {
    pub nu: f64,
    pub correlation_length_m: f64,
    pub variance: f64,
    pub seed: u64,
}

impl RandomField {
    pub fn check(&self) -> Result<(), GprError> {
        check_strictly_positive("nu", self.nu)?;
        check_strictly_positive("correlation_length_m", self.correlation_length_m)?;
        check_positive("variance", self.variance)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Background {
    pub layers: Vec<Layer>,
    #[serde(default)]
    pub random_field: Option<RandomField>,
}

impl Background {
    pub fn from_layers(layers: Vec<Layer>) -> Self {
        Background {
            layers,
            random_field: None,
        }
    }

    pub fn total_thickness_m(&self) -> f64 {
        self.layers.iter().map(|c| c.thickness_m).sum()
    }

    pub fn layer_a(&self, depth_m: f64) -> Option<&Layer> {
        let mut high = 0.0;
        for layer in &self.layers {
            let low = high + layer.thickness_m;
            if (high..low).contains(&depth_m) {
                return Some(layer);
            }
            high = low;
        }
        None
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.layers.is_empty() {
            return Err(GprError::MalformedFile(
                "a background without any layer describes nothing".to_string(),
            ));
        }
        for layer in &self.layers {
            layer.check()?;
        }
        if let Some(field) = &self.random_field {
            field.check()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjectType {
    Utility,
    Pit,
    Coffin,
    Vault,
    Masonry,
    WalledVoid,
    Pillar,
    Unknown,
}

impl ObjectType {
    pub fn is_funerary(&self) -> bool {
        matches!(
            self,
            ObjectType::Pit | ObjectType::Coffin | ObjectType::Vault
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            ObjectType::Utility => "buried utility",
            ObjectType::Pit => "pit",
            ObjectType::Coffin => "coffin",
            ObjectType::Vault => "vault",
            ObjectType::Masonry => "masonry",
            ObjectType::WalledVoid => "walled void",
            ObjectType::Pillar => "pillar",
            ObjectType::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Geometry {
    Box {
        half_x_m: f64,
        half_y_m: f64,
        half_z_m: f64,
    },
    Cylinder {
        radius_m: f64,
        length_m: f64,
    },
    Ellipsoid {
        half_x_m: f64,
        half_y_m: f64,
        half_z_m: f64,
    },
    Polyline {
        points: Vec<Point3>,
        radius_m: f64,
    },
}

impl Geometry {
    pub fn volume_m3(&self) -> f64 {
        match self {
            Geometry::Box {
                half_x_m,
                half_y_m,
                half_z_m,
            } => 8.0 * half_x_m * half_y_m * half_z_m,
            Geometry::Cylinder { radius_m, length_m } => {
                std::f64::consts::PI * radius_m * radius_m * length_m
            }
            Geometry::Ellipsoid {
                half_x_m,
                half_y_m,
                half_z_m,
            } => 4.0 / 3.0 * std::f64::consts::PI * half_x_m * half_y_m * half_z_m,
            Geometry::Polyline { points, radius_m } => {
                let mut length = 0.0;
                for pair in points.windows(2) {
                    length += pair[0].distance(&pair[1]);
                }
                std::f64::consts::PI * radius_m * radius_m * length
            }
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        match self {
            Geometry::Box {
                half_x_m,
                half_y_m,
                half_z_m,
            }
            | Geometry::Ellipsoid {
                half_x_m,
                half_y_m,
                half_z_m,
            } => {
                check_strictly_positive("half_x_m", *half_x_m)?;
                check_strictly_positive("half_y_m", *half_y_m)?;
                check_strictly_positive("half_z_m", *half_z_m)?;
            }
            Geometry::Cylinder { radius_m, length_m } => {
                check_strictly_positive("radius_m", *radius_m)?;
                check_strictly_positive("length_m", *length_m)?;
            }
            Geometry::Polyline { points, radius_m } => {
                check_strictly_positive("radius_m", *radius_m)?;
                if points.len() < 2 {
                    return Err(GprError::MalformedFile(
                        "a polyline needs at least two points".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Object {
    pub id: String,
    pub object_type: ObjectType,
    pub geometry: Geometry,
    pub center: Point3,
    #[serde(default)]
    pub rotation_rad: f64,
    pub latents: Latents,
    pub prior_confidence: f64,
}

impl Object {
    pub fn new(
        id: &str,
        object_type: ObjectType,
        geometry: Geometry,
        center: Point3,
        latents: Latents,
    ) -> Result<Self, GprError> {
        let object = Object {
            id: id.to_string(),
            object_type,
            geometry,
            center,
            rotation_rad: 0.0,
            latents,
            prior_confidence: 0.5,
        };
        object.check()?;
        Ok(object)
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.id.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "an object without an identifier is not traceable".to_string(),
            ));
        }
        self.geometry.check()?;
        self.latents.check()?;
        check_fraction("prior_confidence", self.prior_confidence)?;
        if !self.rotation_rad.is_finite() {
            return Err(GprError::out_of_domain(
                "rotation_rad",
                self.rotation_rad,
                "finite",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrayKey {
    pub path: String,
    pub shape: Vec<usize>,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub id: String,
    pub contract_version: String,
    pub frame: Frame,
    pub inspected_surface: InspectedSurface,
    pub extent: Extent,
    pub background: Background,
    pub objects: Vec<Object>,
    #[serde(default)]
    pub residual_field: Option<ArrayKey>,
    pub traceability: Traceability,
}

impl Scene {
    pub fn new(
        id: &str,
        frame: Frame,
        inspected_surface: InspectedSurface,
        extent: Extent,
        background: Background,
    ) -> Result<Self, GprError> {
        let scene = Scene {
            id: id.to_string(),
            contract_version: crate::CONTRACT_VERSION.to_string(),
            frame,
            inspected_surface,
            extent,
            background,
            objects: Vec::new(),
            residual_field: None,
            traceability: Traceability::manual_entry("scene built in the kernel, no measurement"),
        };
        scene.check()?;
        Ok(scene)
    }

    pub fn add_object(&mut self, object: Object) -> Result<(), GprError> {
        object.check()?;
        if self.objects.iter().any(|o| o.id == object.id) {
            return Err(GprError::MalformedFile(format!(
                "two objects carry the identifier \"{}\"",
                object.id
            )));
        }
        self.objects.push(object);
        Ok(())
    }

    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    pub fn funerary_objects(&self) -> Vec<&Object> {
        self.objects
            .iter()
            .filter(|o| o.object_type.is_funerary())
            .collect()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.id.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "a scene without an identifier is not traceable".to_string(),
            ));
        }
        if self.contract_version != crate::CONTRACT_VERSION {
            return Err(GprError::ContractVersion {
                read_back: self.contract_version.clone(),
                expected_value: crate::CONTRACT_VERSION.to_string(),
            });
        }
        self.frame.check()?;
        self.inspected_surface.check()?;
        self.extent.check()?;
        self.background.check()?;
        for object in &self.objects {
            object.check()?;
        }
        self.traceability.check()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    fn street_background() -> Background {
        Background::from_layers(vec![
            Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05)).unwrap(),
            Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20)).unwrap(),
            Layer::new("fill", 3.62, Latents::wet("urban_fill", 0.30, 0.50)).unwrap(),
        ])
    }

    fn street_scene() -> Scene {
        Scene::new(
            "test-street",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0)).unwrap(),
            street_background(),
        )
        .unwrap()
    }

    #[test]
    fn street_scene_is_valid() {
        let scene = street_scene();
        assert!(scene.check().is_ok());
        assert_eq!(scene.object_count(), 0);
    }

    #[test]
    fn roadway_faces_down() {
        let surface = InspectedSurface::soil();
        assert!(surface.check().is_ok());
        assert_eq!(surface.normal.z, -1.0);
    }

    #[test]
    fn wall_faces_horizontally() {
        let surface = InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap();
        assert!(surface.check().is_ok());
        assert_eq!(surface.nature, SurfaceNature::Wall);
    }

    #[test]
    fn sewer_vault_faces_up() {
        let surface = InspectedSurface::arch(Point3::new(0.0, 0.0, -3.0));
        assert!(surface.check().is_ok());
        assert_eq!(surface.normal.z, 1.0);
    }

    #[test]
    fn normal_inconsistent_with_nature_is_rejected() {
        let surface = InspectedSurface {
            nature: SurfaceNature::Soil,
            normal: Vector3::new(0.0, 0.0, 1.0),
            origin: Point3::origin(),
        };
        assert!(surface.check().is_err());
    }

    #[test]
    fn depth_is_measured_along_the_normal() {
        let soil = InspectedSurface::soil();
        assert!(close(
            soil.depth(&Point3::new(5.0, 2.0, -2.0)).unwrap(),
            2.0
        ));
        let wall = InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap();
        assert!(close(wall.depth(&Point3::new(0.6, 0.0, 1.2)).unwrap(), 0.6));
        let arch = InspectedSurface::arch(Point3::new(0.0, 0.0, -3.0));
        assert!(close(
            arch.depth(&Point3::new(0.0, 0.0, -2.5)).unwrap(),
            0.5
        ));
    }

    #[test]
    fn background_adds_its_layers() {
        let background = street_background();
        assert!(close(background.total_thickness_m(), 4.0));
    }

    #[test]
    fn layer_at_a_depth_is_found() {
        let background = street_background();
        assert_eq!(background.layer_a(0.04).unwrap().name, "asphalt");
        assert_eq!(background.layer_a(0.20).unwrap().name, "gravel");
        assert_eq!(background.layer_a(2.00).unwrap().name, "fill");
        assert!(background.layer_a(10.0).is_none());
    }

    #[test]
    fn background_without_layer_is_rejected() {
        assert!(Background::from_layers(Vec::new()).check().is_err());
    }

    #[test]
    fn zero_thickness_layer_is_rejected() {
        assert!(Layer::new("empty", 0.0, Latents::dry("sand", 0.3)).is_err());
    }

    #[test]
    fn random_field_must_have_positive_parameters() {
        let mut field = RandomField {
            nu: 1.5,
            correlation_length_m: 0.5,
            variance: 0.09,
            seed: 2077,
        };
        assert!(field.check().is_ok());
        field.correlation_length_m = 0.0;
        assert!(field.check().is_err());
    }

    #[test]
    fn geometric_volumes_are_known_formulas() {
        let bbox = Geometry::Box {
            half_x_m: 1.0,
            half_y_m: 0.25,
            half_z_m: 0.2,
        };
        assert!(close(bbox.volume_m3(), 0.4));

        let cylinder = Geometry::Cylinder {
            radius_m: 0.1,
            length_m: 10.0,
        };
        assert!(close(
            cylinder.volume_m3(),
            std::f64::consts::PI * 0.01 * 10.0
        ));

        let ellipsoid = Geometry::Ellipsoid {
            half_x_m: 1.0,
            half_y_m: 1.0,
            half_z_m: 1.0,
        };
        assert!(close(
            ellipsoid.volume_m3(),
            4.0 / 3.0 * std::f64::consts::PI
        ));
    }

    #[test]
    fn utility_polyline_has_its_tube_volume() {
        let polyline = Geometry::Polyline {
            points: vec![Point3::new(0.0, 0.0, -1.0), Point3::new(10.0, 0.0, -1.0)],
            radius_m: 0.1,
        };
        assert!(close(
            polyline.volume_m3(),
            std::f64::consts::PI * 0.01 * 10.0
        ));
    }

    #[test]
    fn degenerate_geometry_is_rejected() {
        assert!(Geometry::Cylinder {
            radius_m: 0.0,
            length_m: 1.0
        }
        .check()
        .is_err());
        assert!(Geometry::Polyline {
            points: vec![Point3::origin()],
            radius_m: 0.1
        }
        .check()
        .is_err());
    }

    #[test]
    fn funerary_types_are_identified() {
        assert!(ObjectType::Pit.is_funerary());
        assert!(ObjectType::Coffin.is_funerary());
        assert!(ObjectType::Vault.is_funerary());
        assert!(!ObjectType::Utility.is_funerary());
        assert!(!ObjectType::Unknown.is_funerary());
        assert!(!ObjectType::Pillar.is_funerary());
    }

    #[test]
    fn adding_a_pit_and_a_utility_to_a_scene() {
        let mut scene = street_scene();
        scene
            .add_object(
                Object::new(
                    "pit-01",
                    ObjectType::Pit,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 0.3,
                        half_z_m: 0.25,
                    },
                    Point3::new(8.0, 3.0, -1.6),
                    Latents::wet("urban_fill", 0.40, 0.45),
                )
                .unwrap(),
            )
            .unwrap();
        scene
            .add_object(
                Object::new(
                    "water-pipe",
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
        assert_eq!(scene.object_count(), 2);
        assert_eq!(scene.funerary_objects().len(), 1);
        assert!(scene.check().is_ok());
    }

    #[test]
    fn two_objects_cannot_share_an_identifier() {
        let mut scene = street_scene();
        let object = Object::new(
            "pit-01",
            ObjectType::Pit,
            Geometry::Box {
                half_x_m: 1.0,
                half_y_m: 0.3,
                half_z_m: 0.25,
            },
            Point3::new(8.0, 3.0, -1.6),
            Latents::wet("urban_fill", 0.40, 0.45),
        )
        .unwrap();
        scene.add_object(object.clone()).unwrap();
        assert!(scene.add_object(object).is_err());
    }

    #[test]
    fn object_without_id_is_rejected() {
        assert!(Object::new(
            "  ",
            ObjectType::Unknown,
            Geometry::Cylinder {
                radius_m: 0.1,
                length_m: 1.0
            },
            Point3::origin(),
            Latents::dry("sand", 0.3),
        )
        .is_err());
    }

    #[test]
    fn prior_confidence_stays_a_fraction() {
        let mut object = Object::new(
            "test",
            ObjectType::Unknown,
            Geometry::Cylinder {
                radius_m: 0.1,
                length_m: 1.0,
            },
            Point3::origin(),
            Latents::dry("sand", 0.3),
        )
        .unwrap();
        object.prior_confidence = 1.5;
        assert!(object.check().is_err());
    }

    #[test]
    fn crypt_wall_scene_is_valid() {
        let scene = Scene::new(
            "crypt-north-wall",
            Frame::from_epsg(2154, 5720),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(0.0, 0.0, 0.0), Point3::new(1.2, 4.0, 3.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("facing", 0.15, Latents::dry("building_limestone", 0.20)).unwrap(),
                Layer::new("rubble", 1.05, Latents::dry("lime_mortar", 0.30)).unwrap(),
            ]),
        )
        .unwrap();
        assert!(scene.check().is_ok());
        assert_eq!(scene.inspected_surface.nature, SurfaceNature::Wall);
    }

    #[test]
    fn foreign_contract_version_fails_the_scene() {
        let mut scene = street_scene();
        scene.contract_version = "0.9".to_string();
        assert!(scene.check().is_err());
    }
}
