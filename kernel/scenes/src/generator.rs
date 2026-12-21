use base::error::{check_fraction, check_strictly_positive, GprError};
use base::frames::{Extent, Frame, Point3, Vector3};
use base::petrophysics::Latents;
use base::scene::{
    Background, Geometry, InspectedSurface, Layer, Object, ObjectType, RandomField, Scene,
};

use crate::sampler::Sampler;
use crate::truth::{PitTruth, SceneKind, Texture, Truth};

const ARCHAEOLOGICAL_MATERIALS: [&str; 4] = ["urban_fill", "silt", "clay", "sand"];

const UTILITY_MATERIALS: [&str; 4] = ["cast_iron", "pvc", "concrete", "steel"];

const BLOCKING_MATERIALS: [&str; 3] = ["lime_mortar", "brick", "building_limestone"];

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub seed: u64,
    pub kind: SceneKind,
    pub length_m: f64,
    pub width_m: f64,
    pub background_thickness_m: f64,
    pub mean_saturation: f64,
    pub utility_count: (usize, usize),
    pub burial_count: (usize, usize),
    pub filled_pit_probability: f64,
    pub imposed_texture: Option<Texture>,
    pub with_random_field: bool,
    pub with_rebar: bool,
    pub cable_count: (usize, usize),
}

impl Settings {
    pub fn street(seed: u64) -> Self {
        Settings {
            seed,
            kind: SceneKind::Street,
            length_m: 20.0,
            width_m: 6.0,
            background_thickness_m: 4.0,
            mean_saturation: 0.45,
            utility_count: (0, 3),
            burial_count: (0, 2),
            filled_pit_probability: 0.5,
            imposed_texture: None,
            with_random_field: true,
            with_rebar: false,
            cable_count: (0, 0),
        }
    }

    pub fn wall(seed: u64) -> Self {
        Settings {
            seed,
            kind: SceneKind::Wall,
            length_m: 6.0,
            width_m: 3.0,
            background_thickness_m: 1.4,
            mean_saturation: 0.25,
            utility_count: (0, 1),
            burial_count: (0, 2),
            filled_pit_probability: 0.0,
            imposed_texture: None,
            with_random_field: true,
            with_rebar: false,
            cable_count: (0, 0),
        }
    }

    pub fn street_with_pit(seed: u64, texture: Texture) -> Self {
        Settings {
            filled_pit_probability: 1.0,
            imposed_texture: Some(texture),
            ..Settings::street(seed)
        }
    }

    pub fn saline_street(seed: u64) -> Self {
        Settings {
            with_rebar: true,
            cable_count: (1, 3),
            utility_count: (1, 4),
            ..Settings::street(seed)
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_strictly_positive("length_m", self.length_m)?;
        if self.cable_count.1 < self.cable_count.0 {
            return Err(GprError::MalformedFile(
                "cable_count: the high bound is below the low bound".to_string(),
            ));
        }
        check_strictly_positive("width_m", self.width_m)?;
        check_strictly_positive("background_thickness_m", self.background_thickness_m)?;
        check_fraction("mean_saturation", self.mean_saturation)?;
        check_fraction("filled_pit_probability", self.filled_pit_probability)?;
        if self.utility_count.1 < self.utility_count.0 {
            return Err(GprError::MalformedFile(
                "utility_count: the high bound is below the low bound".to_string(),
            ));
        }
        if self.burial_count.1 < self.burial_count.0 {
            return Err(GprError::MalformedFile(
                "burial_count: the high bound is below the low bound".to_string(),
            ));
        }
        if self.background_thickness_m < 1.0 {
            return Err(GprError::out_of_domain(
                "background_thickness_m",
                self.background_thickness_m,
                ">= 1 m (room is needed for layers and objects)",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VirtualScene {
    pub scene: Scene,
    pub truth: Truth,
}

pub fn generate(settings: &Settings) -> Result<VirtualScene, GprError> {
    settings.check()?;
    let mut sampler = Sampler::from_seed(settings.seed);

    let frame = site_frame(&mut sampler);
    let surface = inspected_surface(settings)?;
    let extent = domain_extent(settings)?;
    let (background, boundary_depths) = layered_background(settings, &mut sampler)?;

    let id = format!("{}-{:016x}", settings.kind.label(), settings.seed);
    let mut scene = Scene::new(&id, frame, surface, extent, background)?;

    let mut parts: Vec<String> = Vec::new();
    place_utilities(&mut scene, settings, &mut sampler)?;
    place_rebar(&mut scene, settings, &mut sampler)?;
    place_cables(&mut scene, settings, &mut sampler)?;
    place_burials(&mut scene, settings, &mut sampler)?;
    let pit = if sampler.chance(settings.filled_pit_probability) {
        Some(place_filled_pit(
            &mut scene,
            settings,
            &mut sampler,
            &boundary_depths,
            &mut parts,
        )?)
    } else {
        None
    };

    scene.traceability = scene
        .traceability
        .clone()
        .with_seed(settings.seed)
        .with_warning("generated virtual scene: no measurement, no real site");

    let what_is_tested = trial_sentence(settings, &pit, &scene);
    let truth = Truth::from_scene_with_parts(
        &scene,
        settings.seed,
        settings.kind,
        pit,
        &what_is_tested,
        &parts,
    )?;
    Ok(VirtualScene { scene, truth })
}

pub fn generate_moisture_pair(
    settings: &Settings,
    dry_saturation: f64,
    wet_saturation: f64,
    fill_gain: f64,
) -> Result<(VirtualScene, VirtualScene), GprError> {
    check_fraction("dry_saturation", dry_saturation)?;
    check_fraction("wet_saturation", wet_saturation)?;
    check_fraction("fill_gain", fill_gain)?;

    let mut dry_settings = settings.clone();
    dry_settings.mean_saturation = dry_saturation;
    let before = generate(&dry_settings)?;

    let mut after = before.clone();
    let gap = wet_saturation - dry_saturation;
    let pit_ids: Vec<String> = after
        .truth
        .pit
        .as_ref()
        .map(|pit| pit.id.clone())
        .into_iter()
        .collect();

    for layer in &mut after.scene.background.layers {
        layer.latents.water_saturation = (layer.latents.water_saturation + gap).clamp(0.0, 1.0);
    }
    for object in &mut after.scene.objects {
        let belongs_to_pit = pit_ids.iter().any(|root| object.id.starts_with(root));
        let object_gap = if belongs_to_pit {
            gap * (1.0 + fill_gain)
        } else {
            gap
        };
        if object.latents.material != "air" {
            object.latents.water_saturation =
                (object.latents.water_saturation + object_gap).clamp(0.0, 1.0);
        }
    }
    after.scene.id = format!("{}-wet", before.scene.id);
    after.scene.check()?;

    let mut wet_truth = Truth::from_scene_with_parts(
        &after.scene,
        settings.seed,
        settings.kind,
        after.truth.pit.clone(),
        &format!(
            "{} — wet state of the before/after rain pair",
            before.truth.what_is_tested
        ),
        &parts_of(&after.scene, &pit_ids),
    )?;
    if let Some(pit) = &mut wet_truth.pit {
        pit.saturation_contrast = (gap * fill_gain).clamp(-1.0, 1.0);
    }
    after.truth = wet_truth;
    Ok((before, after))
}

fn parts_of(scene: &Scene, roots: &[String]) -> Vec<String> {
    scene
        .objects
        .iter()
        .filter(|object| {
            roots
                .iter()
                .any(|root| object.id.starts_with(&format!("{root}-block-")))
        })
        .map(|object| object.id.clone())
        .collect()
}

fn site_frame(sampler: &mut Sampler) -> Frame {
    let origin = Point3::new(
        sampler.between(600_000.0, 700_000.0),
        sampler.between(6_800_000.0, 6_900_000.0),
        sampler.between(20.0, 150.0),
    );
    Frame::france_example().with_local_frame(origin, sampler.between(0.0, std::f64::consts::TAU))
}

fn inspected_surface(settings: &Settings) -> Result<InspectedSurface, GprError> {
    match settings.kind {
        SceneKind::Street => Ok(InspectedSurface::soil()),
        SceneKind::Wall => InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)),
    }
}

fn domain_extent(settings: &Settings) -> Result<Extent, GprError> {
    let margin = 1.0;
    match settings.kind {
        SceneKind::Street => Extent::new(
            Point3::new(0.0, 0.0, -(settings.background_thickness_m + margin)),
            Point3::new(settings.length_m, settings.width_m, margin),
        ),
        SceneKind::Wall => Extent::new(
            Point3::new(-margin, 0.0, 0.0),
            Point3::new(
                settings.background_thickness_m + margin,
                settings.length_m,
                settings.width_m,
            ),
        ),
    }
}

fn layered_background(
    settings: &Settings,
    sampler: &mut Sampler,
) -> Result<(Background, Vec<f64>), GprError> {
    let mut layers = Vec::new();
    let mut boundaries = Vec::new();
    let mut cumul = 0.0;
    let saturation = settings.mean_saturation;

    match settings.kind {
        SceneKind::Street => {
            let asphalt = sampler.between(0.06, 0.10);
            layers.push(Layer::new(
                "asphalt",
                asphalt,
                Latents {
                    porosity: sampler.around_bounded(0.05, 0.02, 0.01, 0.15),
                    water_saturation: sampler.around_bounded(0.10, 0.08, 0.0, 0.4),
                    salinity_g_per_liter: 0.0,
                    material: "asphalt".to_string(),
                    temperature_c: None,
                },
            )?);
            cumul += asphalt;
            boundaries.push(cumul);

            let gravel = sampler.between(0.20, 0.40);
            layers.push(Layer::new(
                "gravel",
                gravel,
                Latents {
                    porosity: sampler.around_bounded(0.18, 0.04, 0.05, 0.30),
                    water_saturation: sampler.around_bounded(saturation * 0.5, 0.10, 0.0, 1.0),
                    salinity_g_per_liter: 0.0,
                    material: "gravel".to_string(),
                    temperature_c: None,
                },
            )?);
            cumul += gravel;
            boundaries.push(cumul);

            let count = sampler.integer_between(2, 4);
            let remaining = settings.background_thickness_m - cumul;
            if remaining <= 0.2 {
                return Err(GprError::out_of_domain(
                    "background_thickness_m",
                    settings.background_thickness_m,
                    "large enough for the roadway and the archaeological layers",
                ));
            }
            for rank in 0..count {
                let latest_one = rank + 1 == count;
                let thickness = if latest_one {
                    settings.background_thickness_m - cumul
                } else {
                    (remaining / count as f64) * sampler.between(0.7, 1.3)
                };
                let thickness = thickness
                    .max(0.15)
                    .min(settings.background_thickness_m - cumul);
                let material = *sampler.among(&ARCHAEOLOGICAL_MATERIALS);
                layers.push(Layer::new(
                    &format!("layer-{}", rank + 1),
                    thickness,
                    Latents {
                        porosity: sampler.around_bounded(0.32, 0.08, 0.10, 0.55),
                        water_saturation: sampler.around_bounded(saturation, 0.12, 0.0, 1.0),
                        salinity_g_per_liter: sampler.between(0.0, 1.5),
                        material: material.to_string(),
                        temperature_c: None,
                    },
                )?);
                cumul += thickness;
                if !latest_one {
                    boundaries.push(cumul);
                }
            }
        }
        SceneKind::Wall => {
            let facing = sampler.between(0.10, 0.20);
            layers.push(Layer::new(
                "facing",
                facing,
                Latents {
                    porosity: sampler.around_bounded(0.20, 0.06, 0.05, 0.40),
                    water_saturation: sampler.around_bounded(saturation, 0.10, 0.0, 1.0),
                    salinity_g_per_liter: 0.0,
                    material: "building_limestone".to_string(),
                    temperature_c: None,
                },
            )?);
            cumul += facing;
            boundaries.push(cumul);

            let count = sampler.integer_between(1, 2);
            for rank in 0..count {
                let latest_one = rank + 1 == count;
                let thickness = if latest_one {
                    settings.background_thickness_m - cumul
                } else {
                    (settings.background_thickness_m - cumul) * sampler.between(0.3, 0.6)
                };
                let thickness = thickness.max(0.10);
                let material = *sampler.among(&BLOCKING_MATERIALS);
                layers.push(Layer::new(
                    &format!("rubble-{}", rank + 1),
                    thickness,
                    Latents {
                        porosity: sampler.around_bounded(0.28, 0.08, 0.10, 0.45),
                        water_saturation: sampler.around_bounded(saturation, 0.10, 0.0, 1.0),
                        salinity_g_per_liter: 0.0,
                        material: material.to_string(),
                        temperature_c: None,
                    },
                )?);
                cumul += thickness;
                if !latest_one {
                    boundaries.push(cumul);
                }
            }
        }
    }

    let mut background = Background::from_layers(layers);
    if settings.with_random_field {
        background.random_field = Some(RandomField {
            nu: sampler.between(0.5, 2.5),
            correlation_length_m: sampler.between(0.2, 1.5),
            variance: sampler.between(0.02, 0.10),
            seed: settings.seed ^ 0xA5A5_A5A5_A5A5_A5A5,
        });
    }
    background.check()?;
    Ok((background, boundaries))
}

fn point_at_depth(
    settings: &Settings,
    sampler: &mut Sampler,
    depth_m: f64,
    margin_m: f64,
) -> Point3 {
    match settings.kind {
        SceneKind::Street => Point3::new(
            sampler.between(margin_m, settings.length_m - margin_m),
            sampler.between(margin_m, settings.width_m - margin_m),
            -depth_m,
        ),
        SceneKind::Wall => Point3::new(
            depth_m,
            sampler.between(margin_m, settings.length_m - margin_m),
            sampler.between(margin_m, settings.width_m - margin_m),
        ),
    }
}

fn place_utilities(
    scene: &mut Scene,
    settings: &Settings,
    sampler: &mut Sampler,
) -> Result<(), GprError> {
    let count = sampler.integer_between(settings.utility_count.0, settings.utility_count.1);
    for rank in 0..count {
        let depth = sampler.between(0.5, (settings.background_thickness_m * 0.5).max(0.6));
        let center = point_at_depth(settings, sampler, depth, 0.5);
        let material = *sampler.among(&UTILITY_MATERIALS);
        let ray = sampler.between(0.05, 0.20);
        scene.add_object(Object {
            id: format!("utility-{:02}", rank + 1),
            object_type: ObjectType::Utility,
            geometry: Geometry::Cylinder {
                radius_m: ray,
                length_m: settings.length_m,
            },
            center,
            rotation_rad: sampler.between(0.0, std::f64::consts::TAU),
            latents: Latents::dry(material, 0.0),
            prior_confidence: sampler.between(0.3, 0.9),
        })?;
    }
    Ok(())
}

fn place_rebar(
    scene: &mut Scene,
    settings: &Settings,
    sampler: &mut Sampler,
) -> Result<(), GprError> {
    if !settings.with_rebar || settings.kind != SceneKind::Street {
        return Ok(());
    }
    let depth = sampler.between(0.40, 0.60);
    let length = sampler.between(2.0, 4.0).min(settings.length_m - 1.0);
    let width = sampler.between(2.0, 3.0).min(settings.width_m - 0.5);
    let center = point_at_depth(settings, sampler, depth, length / 2.0 + 0.5);
    let step = sampler.between(0.15, 0.25);

    scene.add_object(Object {
        id: "concrete-slab".to_string(),
        object_type: ObjectType::Masonry,
        geometry: Geometry::Box {
            half_x_m: length / 2.0,
            half_y_m: width / 2.0,
            half_z_m: sampler.between(0.08, 0.15),
        },
        center,
        rotation_rad: 0.0,
        latents: Latents::wet("concrete", 0.12, 0.30),
        prior_confidence: 0.7,
    })?;

    let count = ((width / step) as usize).clamp(2, 12);
    for rank in 0..count {
        let offset = -width / 2.0 + step * (rank as f64 + 0.5);
        scene.add_object(Object {
            id: format!("steel-{:02}", rank + 1),
            object_type: ObjectType::Utility,
            geometry: Geometry::Cylinder {
                radius_m: 0.008,
                length_m: length,
            },
            center: Point3::new(center.x, center.y + offset, center.z),
            rotation_rad: 0.0,
            latents: Latents::dry("steel", 0.0),
            prior_confidence: 0.5,
        })?;
    }
    Ok(())
}

fn place_cables(
    scene: &mut Scene,
    settings: &Settings,
    sampler: &mut Sampler,
) -> Result<(), GprError> {
    let count = sampler.integer_between(settings.cable_count.0, settings.cable_count.1);
    for rank in 0..count {
        let depth = sampler.between(0.25, 0.70);
        let center = point_at_depth(settings, sampler, depth, 0.5);
        scene.add_object(Object {
            id: format!("cable-{:02}", rank + 1),
            object_type: ObjectType::Utility,
            geometry: Geometry::Cylinder {
                radius_m: sampler.between(0.01, 0.04),
                length_m: settings.length_m,
            },
            center,
            rotation_rad: sampler.between(0.0, std::f64::consts::TAU),
            latents: Latents::dry("steel", 0.0),
            prior_confidence: sampler.between(0.2, 0.7),
        })?;
    }
    Ok(())
}

fn place_burials(
    scene: &mut Scene,
    settings: &Settings,
    sampler: &mut Sampler,
) -> Result<(), GprError> {
    let count = sampler.integer_between(settings.burial_count.0, settings.burial_count.1);
    for rank in 0..count {
        let vault = sampler.chance(0.3);
        let (half_height, object_type, material) = if vault {
            (sampler.between(0.4, 0.6), ObjectType::Vault, "air")
        } else {
            (sampler.between(0.15, 0.25), ObjectType::Coffin, "air")
        };
        let max_depth = (settings.background_thickness_m - half_height - 0.3).max(0.8);
        let depth = sampler.between(0.8, max_depth.max(0.9));
        let center = point_at_depth(settings, sampler, depth, 1.2);
        let azimuth = east_west_azimuth_favored(sampler);
        scene.add_object(Object {
            id: format!("{}-{:02}", if vault { "vault" } else { "coffin" }, rank + 1),
            object_type,
            geometry: Geometry::Box {
                half_x_m: sampler.between(0.9, 1.1),
                half_y_m: sampler.between(0.25, 0.4),
                half_z_m: half_height,
            },
            center,
            rotation_rad: azimuth,
            latents: Latents::dry(material, 0.0),
            prior_confidence: sampler.between(0.2, 0.8),
        })?;
    }
    Ok(())
}

fn east_west_azimuth_favored(sampler: &mut Sampler) -> f64 {
    if sampler.chance(0.75) {
        std::f64::consts::FRAC_PI_2 + sampler.around(0.0, 0.17)
    } else {
        sampler.between(0.0, std::f64::consts::PI)
    }
}

fn place_filled_pit(
    scene: &mut Scene,
    settings: &Settings,
    sampler: &mut Sampler,
    boundaries: &[f64],
    parts: &mut Vec<String>,
) -> Result<PitTruth, GprError> {
    let id = "pit-01".to_string();

    let length = sampler.between(1.7, 2.3);
    let width = sampler.between(0.5, 0.8);
    let azimuth = east_west_azimuth_favored(sampler);

    let thickness = sampler.between(0.6, 1.1);
    let background_ceiling = (settings.background_thickness_m - thickness - 0.10).max(0.45);
    let candidates: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|boundary| *boundary > 0.45 && *boundary < background_ceiling + thickness)
        .collect();
    let top_depth = if candidates.is_empty() {
        sampler.between(0.45, background_ceiling.max(0.45))
    } else {
        let target = *sampler.among(&candidates);
        let share_above = sampler.between(0.25, 0.75) * thickness;
        (target - share_above).clamp(0.45, background_ceiling.max(0.45))
    };
    let center_depth = top_depth + thickness / 2.0;
    let cut_layers = boundaries
        .iter()
        .filter(|boundary| **boundary > top_depth && **boundary < top_depth + thickness)
        .count();

    let neighbor_layer = scene
        .background
        .layer_a(center_depth)
        .ok_or_else(|| {
            GprError::MalformedFile(format!(
                "no layer at {center_depth:.2} m: the pit leaves the described background"
            ))
        })?
        .clone();
    let saturation_contrast = sampler.around(0.0, 0.12);
    let fill_latents = Latents {
        porosity: (neighbor_layer.latents.porosity + sampler.between(0.05, 0.15)).clamp(0.05, 0.60),
        water_saturation: (neighbor_layer.latents.water_saturation + saturation_contrast)
            .clamp(0.0, 1.0),
        salinity_g_per_liter: neighbor_layer.latents.salinity_g_per_liter,
        material: neighbor_layer.latents.material.clone(),
        temperature_c: None,
    };

    let center = point_at_depth(settings, sampler, center_depth, 1.5);
    scene.add_object(Object {
        id: id.clone(),
        object_type: ObjectType::Pit,
        geometry: Geometry::Box {
            half_x_m: length / 2.0,
            half_y_m: width / 2.0,
            half_z_m: thickness / 2.0,
        },
        center,
        rotation_rad: azimuth,
        latents: fill_latents.clone(),
        prior_confidence: sampler.between(0.2, 0.6),
    })?;

    let texture = settings.imposed_texture.unwrap_or(if sampler.chance(0.5) {
        Texture::Mixed
    } else {
        Texture::Layered
    });
    place_texture(
        scene,
        sampler,
        &id,
        &center,
        (length, width, thickness),
        azimuth,
        &fill_latents,
        texture,
        parts,
    )?;

    let contains_coffin = sampler.chance(0.4);
    if contains_coffin {
        scene.add_object(Object {
            id: format!("{id}-coffin"),
            object_type: ObjectType::Coffin,
            geometry: Geometry::Box {
                half_x_m: length / 2.0 * 0.8,
                half_y_m: width / 2.0 * 0.7,
                half_z_m: (thickness / 2.0 * 0.5).max(0.1),
            },
            center: Point3::new(center.x, center.y, center.z),
            rotation_rad: azimuth,
            latents: Latents::dry("air", 0.0),
            prior_confidence: 0.5,
        })?;
    }
    let contains_nails = sampler.chance(0.6);
    if contains_nails {
        let nail_count = sampler.integer_between(2, 5);
        for rank in 0..nail_count {
            let offset = sampler.between(-length / 3.0, length / 3.0);
            let (sine, cosine) = azimuth.sin_cos();
            scene.add_object(Object {
                id: format!("{id}-nail-{:02}", rank + 1),
                object_type: ObjectType::Unknown,
                geometry: Geometry::Box {
                    half_x_m: 0.02,
                    half_y_m: 0.02,
                    half_z_m: 0.04,
                },
                center: Point3::new(
                    center.x + offset * cosine,
                    center.y + offset * sine,
                    center.z + sampler.around(0.0, thickness / 4.0),
                ),
                rotation_rad: 0.0,
                latents: Latents::dry("steel", 0.0),
                prior_confidence: 0.4,
            })?;
        }
    }

    let pit = PitTruth {
        id,
        length_m: length,
        width_m: width,
        top_depth_m: top_depth,
        thickness_m: thickness,
        azimuth_rad: azimuth,
        cut_layers,
        texture,
        saturation_contrast,
        contains_coffin,
        contains_nails,
    };
    pit.check()?;
    Ok(pit)
}

#[allow(clippy::too_many_arguments)]
fn place_texture(
    scene: &mut Scene,
    sampler: &mut Sampler,
    pit_id: &str,
    center: &Point3,
    dimensions: (f64, f64, f64),
    azimuth: f64,
    average: &Latents,
    texture: Texture,
    parts: &mut Vec<String>,
) -> Result<(), GprError> {
    let (length, width, thickness) = dimensions;
    let (sine, cosine) = azimuth.sin_cos();
    let porosity_gap = 0.08;

    match texture {
        Texture::Mixed => {
            let count = sampler.integer_between(6, 12);
            for rank in 0..count {
                let along = sampler.between(-length / 2.0 * 0.7, length / 2.0 * 0.7);
                let across = sampler.between(-width / 2.0 * 0.6, width / 2.0 * 0.6);
                let in_height = sampler.between(-thickness / 2.0 * 0.7, thickness / 2.0 * 0.7);
                let half = sampler.between(0.06, 0.14);
                let id = format!("{pit_id}-block-{:02}", rank + 1);
                parts.push(id.clone());
                scene.add_object(Object {
                    id,
                    object_type: ObjectType::Pit,
                    geometry: Geometry::Box {
                        half_x_m: half,
                        half_y_m: half,
                        half_z_m: half,
                    },
                    center: Point3::new(
                        center.x + along * cosine - across * sine,
                        center.y + along * sine + across * cosine,
                        center.z + in_height,
                    ),
                    rotation_rad: azimuth,
                    latents: Latents {
                        porosity: sampler.around_bounded(
                            average.porosity,
                            porosity_gap,
                            0.05,
                            0.60,
                        ),
                        water_saturation: sampler.around_bounded(
                            average.water_saturation,
                            0.10,
                            0.0,
                            1.0,
                        ),
                        salinity_g_per_liter: average.salinity_g_per_liter,
                        material: average.material.clone(),
                        temperature_c: None,
                    },
                    prior_confidence: 0.3,
                })?;
            }
        }
        Texture::Layered => {
            let count = sampler.integer_between(3, 5);
            let height = thickness / count as f64;
            for rank in 0..count {
                let position = (rank as f64 + 0.5) / count as f64 * 2.0 - 1.0;
                let id = format!("{pit_id}-block-{:02}", rank + 1);
                parts.push(id.clone());
                scene.add_object(Object {
                    id,
                    object_type: ObjectType::Pit,
                    geometry: Geometry::Box {
                        half_x_m: length / 2.0 * 0.9,
                        half_y_m: width / 2.0 * 0.9,
                        half_z_m: height / 2.0,
                    },
                    center: Point3::new(
                        center.x,
                        center.y,
                        center.z - thickness / 2.0 + height * (rank as f64 + 0.5),
                    ),
                    rotation_rad: azimuth,
                    latents: Latents {
                        porosity: (average.porosity + position * porosity_gap).clamp(0.05, 0.60),
                        water_saturation: (average.water_saturation + position * 0.08)
                            .clamp(0.0, 1.0),
                        salinity_g_per_liter: average.salinity_g_per_liter,
                        material: average.material.clone(),
                        temperature_c: None,
                    },
                    prior_confidence: 0.3,
                })?;
            }
        }
    }
    Ok(())
}

fn trial_sentence(settings: &Settings, pit: &Option<PitTruth>, scene: &Scene) -> String {
    let mut chunks = Vec::new();
    chunks.push(format!(
        "{} of {:.0} m by {:.0} m, background of {:.1} m in {} layers",
        settings.kind.label(),
        settings.length_m,
        settings.width_m,
        settings.background_thickness_m,
        scene.background.layers.len()
    ));
    match pit {
        Some(pit) => chunks.push(format!(
            "filled pit of {:.2} x {:.2} m at {:.2} m, texture {}, {} layer(s) cut, \
             moisture contrast {:+.2}{}{}",
            pit.length_m,
            pit.width_m,
            pit.top_depth_m,
            pit.texture.label(),
            pit.cut_layers,
            pit.saturation_contrast,
            if pit.contains_coffin { ", coffin" } else { "" },
            if pit.contains_nails { ", nails" } else { "" },
        )),
        None => chunks.push("without filled pit".to_string()),
    }
    let burials = scene
        .objects
        .iter()
        .filter(|object| object.object_type.is_funerary())
        .count();
    chunks.push(format!("{burials} funerary object(s)"));
    chunks.join(" ; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn street_generates_and_checks() {
        let scene = generate(&Settings::street(2077)).unwrap();
        assert!(scene.scene.check().is_ok());
        assert!(scene.truth.check().is_ok());
        assert_eq!(scene.truth.kind, SceneKind::Street);
        assert_eq!(scene.truth.seed, 2077);
        assert!(scene.scene.background.layers.len() >= 4);
        assert_eq!(scene.scene.background.layers[0].name, "asphalt");
        assert_eq!(scene.scene.background.layers[1].name, "gravel");
    }

    #[test]
    fn wall_generates_and_checks() {
        let scene = generate(&Settings::wall(2077)).unwrap();
        assert!(scene.scene.check().is_ok());
        assert_eq!(scene.truth.kind, SceneKind::Wall);
        assert_eq!(scene.scene.background.layers[0].name, "facing");
        assert!(scene.scene.inspected_surface.normal.z.abs() < 1e-12);
    }

    #[test]
    fn same_seed_gives_exactly_same_scene() {
        let single = generate(&Settings::street(42)).unwrap();
        let two = generate(&Settings::street(42)).unwrap();
        assert_eq!(single.scene, two.scene);
        assert_eq!(single.truth, two.truth);
    }

    #[test]
    fn two_seeds_give_two_different_scenes() {
        let single = generate(&Settings::street(1)).unwrap();
        let two = generate(&Settings::street(2)).unwrap();
        assert_ne!(single.scene, two.scene);
    }

    #[test]
    fn background_thickness_is_respected() {
        for seed in 0..20 {
            let scene = generate(&Settings::street(seed)).unwrap();
            let total = scene.scene.background.total_thickness_m();
            assert!(
                (total - 4.0).abs() < 1e-9,
                "seed {seed}: background of {total} m"
            );
        }
    }

    #[test]
    fn requested_pit_is_always_present() {
        for seed in 0..20 {
            let scene = generate(&Settings::street_with_pit(seed, Texture::Mixed)).unwrap();
            let pit = scene.truth.pit.as_ref().unwrap_or_else(|| {
                panic!("seed {seed}: pit requested but missing");
            });
            assert!(pit.matches_grave_template(), "seed {seed}");
            assert_eq!(pit.texture, Texture::Mixed);
        }
    }

    #[test]
    fn pit_always_cuts_at_least_one_layer() {
        for seed in 0..50 {
            let scene = generate(&Settings::street_with_pit(seed, Texture::Mixed)).unwrap();
            let pit = scene.truth.pit.as_ref().unwrap();
            assert!(
                pit.cut_layers >= 1,
                "seed {seed}: pit of {:.2} m whose top is at {:.2} m, no layer cut",
                pit.thickness_m,
                pit.top_depth_m
            );
        }
    }

    #[test]
    fn mixed_pit_has_unordered_blocks() {
        let scene = generate(&Settings::street_with_pit(7, Texture::Mixed)).unwrap();
        let blocks: Vec<_> = scene
            .scene
            .objects
            .iter()
            .filter(|object| object.id.contains("-block-"))
            .collect();
        assert!(blocks.len() >= 6, "{} blocks", blocks.len());
        let porosities: Vec<f64> = blocks.iter().map(|b| b.latents.porosity).collect();
        let monotone = porosities.windows(2).all(|p| p[0] <= p[1])
            || porosities.windows(2).all(|p| p[0] >= p[1]);
        assert!(!monotone, "mixed blocks must not be ordered");
    }

    #[test]
    fn layered_pit_has_ordered_layers() {
        let scene = generate(&Settings::street_with_pit(7, Texture::Layered)).unwrap();
        let blocks: Vec<_> = scene
            .scene
            .objects
            .iter()
            .filter(|object| object.id.contains("-block-"))
            .collect();
        assert!((3..=5).contains(&blocks.len()), "{} blocks", blocks.len());
        let porosities: Vec<f64> = blocks.iter().map(|b| b.latents.porosity).collect();
        let monotone = porosities.windows(2).all(|p| p[0] <= p[1])
            || porosities.windows(2).all(|p| p[0] >= p[1]);
        assert!(monotone, "layers must be ordered: {porosities:?}");
    }

    #[test]
    fn texture_blocks_do_not_count_as_objects_to_find() {
        let scene = generate(&Settings::street_with_pit(3, Texture::Mixed)).unwrap();
        let scene_objects = scene.scene.object_count();
        let objects_to_find = scene.truth.object_count();
        assert!(objects_to_find < scene_objects);
        assert!(!scene
            .truth
            .objects
            .iter()
            .any(|object| object.id.contains("-block-")));
    }

    #[test]
    fn trial_sentence_describes_the_scene() {
        let scene = generate(&Settings::street_with_pit(11, Texture::Layered)).unwrap();
        let sentence = &scene.truth.what_is_tested;
        assert!(sentence.contains("street"), "{sentence}");
        assert!(sentence.contains("filled pit"), "{sentence}");
        assert!(sentence.contains("layered"), "{sentence}");
    }

    #[test]
    fn before_after_rain_pair_keeps_same_geometry() {
        let settings = Settings::street_with_pit(5, Texture::Mixed);
        let (before, after) = generate_moisture_pair(&settings, 0.30, 0.60, 0.5).unwrap();

        assert_eq!(before.scene.objects.len(), after.scene.objects.len());
        for (one, two) in before.scene.objects.iter().zip(after.scene.objects.iter()) {
            assert_eq!(one.id, two.id);
            assert_eq!(one.center, two.center);
            assert_eq!(one.geometry, two.geometry);
        }
        let dry = before
            .scene
            .background
            .layers
            .last()
            .unwrap()
            .latents
            .water_saturation;
        let wet = after
            .scene
            .background
            .layers
            .last()
            .unwrap()
            .latents
            .water_saturation;
        assert!(wet > dry, "{wet} versus {dry}");

        let dry_pit = before
            .scene
            .objects
            .iter()
            .find(|object| object.id == "pit-01")
            .unwrap()
            .latents
            .water_saturation;
        let wet_pit = after
            .scene
            .objects
            .iter()
            .find(|object| object.id == "pit-01")
            .unwrap()
            .latents
            .water_saturation;
        assert!(
            wet_pit - dry_pit > wet - dry,
            "the pit must react more strongly"
        );
    }

    #[test]
    fn void_does_not_take_water() {
        let settings = Settings::street(13);
        let (before, after) = generate_moisture_pair(&settings, 0.20, 0.70, 0.5).unwrap();
        for (one, two) in before.scene.objects.iter().zip(after.scene.objects.iter()) {
            if one.latents.material == "air" {
                assert_eq!(one.latents.water_saturation, two.latents.water_saturation);
            }
        }
    }

    #[test]
    fn saline_street_has_rebar_and_cables() {
        let scene = generate(&Settings::saline_street(7)).unwrap();
        let names: Vec<&str> = scene
            .scene
            .objects
            .iter()
            .map(|object| object.id.as_str())
            .collect();
        assert!(names.contains(&"concrete-slab"), "{names:?}");
        assert!(
            names
                .iter()
                .filter(|name| name.starts_with("steel-"))
                .count()
                >= 2
        );
        assert!(names.iter().any(|name| name.starts_with("cable-")));
        assert!(scene.scene.check().is_ok());
    }

    #[test]
    fn clean_street_has_neither_rebar_nor_cable() {
        let own = generate(&Settings::street(7)).unwrap();
        assert!(!own
            .scene
            .objects
            .iter()
            .any(|object| object.id.starts_with("steel-")
                || object.id.starts_with("cable-")
                || object.id == "concrete-slab"));
    }

    #[test]
    fn wall_has_no_reinforced_slab() {
        let mut settings = Settings::wall(3);
        settings.with_rebar = true;
        let scene = generate(&settings).unwrap();
        assert!(!scene
            .scene
            .objects
            .iter()
            .any(|object| object.id == "concrete-slab"));
    }

    #[test]
    fn absurd_settings_are_rejected() {
        let mut settings = Settings::street(1);
        settings.background_thickness_m = 0.5;
        assert!(generate(&settings).is_err());

        let mut settings = Settings::street(1);
        settings.mean_saturation = 1.5;
        assert!(generate(&settings).is_err());

        let mut settings = Settings::street(1);
        settings.utility_count = (3, 1);
        assert!(generate(&settings).is_err());
    }

    #[test]
    fn thousand_scenes_all_generate_without_error() {
        let mut with_pit = 0;
        let mut walls = 0;
        for index in 0..1000u64 {
            let settings = if index % 5 == 0 {
                Settings::wall(index)
            } else {
                Settings::street(index)
            };
            let scene = generate(&settings).expect("each scene must generate");
            scene.scene.check().expect("each scene must be valid");
            scene.truth.check().expect("each truth must be valid");
            if scene.truth.pit.is_some() {
                with_pit += 1;
            }
            if scene.truth.kind == SceneKind::Wall {
                walls += 1;
            }
        }
        assert_eq!(walls, 200);
        assert!((300..500).contains(&with_pit), "{with_pit} pits");
    }
}
