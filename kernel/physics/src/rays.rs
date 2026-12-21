use base::error::GprError;
use base::frames::{Point3, Vector3};
use base::petrophysics::Latents;
use base::scene::{Geometry, Object, Scene};

const BOUNDARY_TOLERANCE: f64 = 1e-12;

#[derive(Debug, Clone, PartialEq)]
pub struct Crossing {
    pub length_m: f64,
    pub latents: Latents,
    pub matter: String,
}

fn gap(de: &Point3, to: &Point3) -> Vector3 {
    Vector3::new(to.x - de.x, to.y - de.y, to.z - de.z)
}

fn point_on_ray(departure: &Point3, direction: &Vector3, t: f64) -> Point3 {
    Point3::new(
        departure.x + t * direction.x,
        departure.y + t * direction.y,
        departure.z + t * direction.z,
    )
}

fn rotate_to_object(v: &Vector3, angle: f64) -> Vector3 {
    let (sine, cosine) = angle.sin_cos();
    Vector3::new(v.x * cosine + v.y * sine, -v.x * sine + v.y * cosine, v.z)
}

type Interval = Option<(f64, f64)>;

fn box_intersection(origin: &Vector3, direction: &Vector3, half: (f64, f64, f64)) -> Interval {
    let mut t_in = f64::NEG_INFINITY;
    let mut t_out = f64::INFINITY;
    let axes = [
        (origin.x, direction.x, half.0),
        (origin.y, direction.y, half.1),
        (origin.z, direction.z, half.2),
    ];
    for (o, d, half_axis) in axes {
        if d.abs() < f64::EPSILON {
            if o.abs() > half_axis {
                return None;
            }
            continue;
        }
        let t1 = (-half_axis - o) / d;
        let t2 = (half_axis - o) / d;
        let (low, high) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_in = t_in.max(low);
        t_out = t_out.min(high);
        if t_in > t_out {
            return None;
        }
    }
    Some((t_in, t_out))
}

fn ellipsoid_intersection(
    origin: &Vector3,
    direction: &Vector3,
    half: (f64, f64, f64),
) -> Interval {
    let o = Vector3::new(origin.x / half.0, origin.y / half.1, origin.z / half.2);
    let d = Vector3::new(
        direction.x / half.0,
        direction.y / half.1,
        direction.z / half.2,
    );
    solve_quadratic(
        d.dot_product(&d),
        2.0 * o.dot_product(&d),
        o.dot_product(&o) - 1.0,
    )
}

fn cylinder_intersection(
    origin: &Vector3,
    direction: &Vector3,
    axis_origin: &Vector3,
    axis_direction: &Vector3,
    radius_m: f64,
    length_m: f64,
) -> Interval {
    let initial_gap = Vector3::new(
        origin.x - axis_origin.x,
        origin.y - axis_origin.y,
        origin.z - axis_origin.z,
    );
    let remove_axis = |v: &Vector3| {
        let along = v.dot_product(axis_direction);
        Vector3::new(
            v.x - along * axis_direction.x,
            v.y - along * axis_direction.y,
            v.z - along * axis_direction.z,
        )
    };
    let d_perpendicular = remove_axis(direction);
    let o_perpendicular = remove_axis(&initial_gap);

    let a = d_perpendicular.dot_product(&d_perpendicular);
    let b = 2.0 * o_perpendicular.dot_product(&d_perpendicular);
    let c = o_perpendicular.dot_product(&o_perpendicular) - radius_m * radius_m;

    let (mut t_in, mut t_out) = if a < f64::EPSILON {
        if c > 0.0 {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        solve_quadratic(a, b, c)?
    };

    let initial_position = initial_gap.dot_product(axis_direction);
    let advance = direction.dot_product(axis_direction);
    if advance.abs() < f64::EPSILON {
        if !(0.0..=length_m).contains(&initial_position) {
            return None;
        }
    } else {
        let t1 = (0.0 - initial_position) / advance;
        let t2 = (length_m - initial_position) / advance;
        let (low, high) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        t_in = t_in.max(low);
        t_out = t_out.min(high);
    }

    if t_in > t_out {
        None
    } else {
        Some((t_in, t_out))
    }
}

fn solve_quadratic(a: f64, b: f64, c: f64) -> Interval {
    if a.abs() < f64::EPSILON {
        return None;
    }
    let discriminant = b * b - 4.0 * a * c;
    if discriminant < 0.0 {
        return None;
    }
    let root = discriminant.sqrt();
    let t1 = (-b - root) / (2.0 * a);
    let t2 = (-b + root) / (2.0 * a);
    Some(if t1 <= t2 { (t1, t2) } else { (t2, t1) })
}

fn cylinder_axis(center: &Point3, rotation_rad: f64, length_m: f64) -> (Vector3, Vector3) {
    let (sine, cosine) = rotation_rad.sin_cos();
    let direction = Vector3::new(cosine, sine, 0.0);
    let origin = Vector3::new(
        center.x - 0.5 * length_m * direction.x,
        center.y - 0.5 * length_m * direction.y,
        center.z,
    );
    (origin, direction)
}

fn intervals_in_object(
    object: &Object,
    departure: &Point3,
    direction: &Vector3,
) -> Vec<(f64, f64)> {
    let relative_origin = gap(&object.center, departure);
    match &object.geometry {
        Geometry::Box {
            half_x_m,
            half_y_m,
            half_z_m,
        } => {
            let o = rotate_to_object(&relative_origin, object.rotation_rad);
            let d = rotate_to_object(direction, object.rotation_rad);
            box_intersection(&o, &d, (*half_x_m, *half_y_m, *half_z_m))
                .into_iter()
                .collect()
        }
        Geometry::Ellipsoid {
            half_x_m,
            half_y_m,
            half_z_m,
        } => {
            let o = rotate_to_object(&relative_origin, object.rotation_rad);
            let d = rotate_to_object(direction, object.rotation_rad);
            ellipsoid_intersection(&o, &d, (*half_x_m, *half_y_m, *half_z_m))
                .into_iter()
                .collect()
        }
        Geometry::Cylinder { radius_m, length_m } => {
            let (axis_origin, axis_direction) =
                cylinder_axis(&object.center, object.rotation_rad, *length_m);
            let absolute_origin = Vector3::new(departure.x, departure.y, departure.z);
            cylinder_intersection(
                &absolute_origin,
                direction,
                &axis_origin,
                &axis_direction,
                *radius_m,
                *length_m,
            )
            .into_iter()
            .collect()
        }
        Geometry::Polyline { points, radius_m } => {
            let absolute_origin = Vector3::new(departure.x, departure.y, departure.z);
            let mut intervals = Vec::new();
            for pair in points.windows(2) {
                let length = pair[0].distance(&pair[1]);
                if length <= 0.0 {
                    continue;
                }
                let raw = gap(&pair[0], &pair[1]);
                let axis_direction = Vector3::new(raw.x / length, raw.y / length, raw.z / length);
                let axis_origin = Vector3::new(pair[0].x, pair[0].y, pair[0].z);
                if let Some(interval) = cylinder_intersection(
                    &absolute_origin,
                    direction,
                    &axis_origin,
                    &axis_direction,
                    *radius_m,
                    length,
                ) {
                    intervals.push(interval);
                }
            }
            intervals
        }
    }
}

pub fn object_contains(object: &Object, point: &Point3) -> bool {
    let relative = gap(&object.center, point);
    match &object.geometry {
        Geometry::Box {
            half_x_m,
            half_y_m,
            half_z_m,
        } => {
            let p = rotate_to_object(&relative, object.rotation_rad);
            p.x.abs() <= *half_x_m && p.y.abs() <= *half_y_m && p.z.abs() <= *half_z_m
        }
        Geometry::Ellipsoid {
            half_x_m,
            half_y_m,
            half_z_m,
        } => {
            let p = rotate_to_object(&relative, object.rotation_rad);
            let sum =
                (p.x / half_x_m).powi(2) + (p.y / half_y_m).powi(2) + (p.z / half_z_m).powi(2);
            sum <= 1.0
        }
        Geometry::Cylinder { radius_m, length_m } => {
            let (axis_origin, axis_direction) =
                cylinder_axis(&object.center, object.rotation_rad, *length_m);
            distance_to_axis(point, &axis_origin, &axis_direction, *length_m)
                .is_some_and(|distance| distance <= *radius_m)
        }
        Geometry::Polyline { points, radius_m } => points.windows(2).any(|pair| {
            let length = pair[0].distance(&pair[1]);
            if length <= 0.0 {
                return false;
            }
            let raw = gap(&pair[0], &pair[1]);
            let axis_direction = Vector3::new(raw.x / length, raw.y / length, raw.z / length);
            let axis_origin = Vector3::new(pair[0].x, pair[0].y, pair[0].z);
            distance_to_axis(point, &axis_origin, &axis_direction, length)
                .is_some_and(|distance| distance <= *radius_m)
        }),
    }
}

fn distance_to_axis(
    point: &Point3,
    axis_origin: &Vector3,
    axis_direction: &Vector3,
    length_m: f64,
) -> Option<f64> {
    let relative = Vector3::new(
        point.x - axis_origin.x,
        point.y - axis_origin.y,
        point.z - axis_origin.z,
    );
    let along = relative.dot_product(axis_direction);
    if !(0.0..=length_m).contains(&along) {
        return None;
    }
    let perpendicular = Vector3::new(
        relative.x - along * axis_direction.x,
        relative.y - along * axis_direction.y,
        relative.z - along * axis_direction.z,
    );
    Some(perpendicular.norm())
}

pub fn split_path(
    scene: &Scene,
    departure: &Point3,
    arrival: &Point3,
) -> Result<Vec<Crossing>, GprError> {
    let direction = gap(departure, arrival);
    let total_length = direction.norm();
    let valid_length = total_length.is_finite() && total_length > 0.0;
    if !valid_length {
        return Err(GprError::out_of_domain(
            "path length",
            total_length,
            "finite and > 0",
        ));
    }

    let mut boundaries = vec![0.0, 1.0];

    let start_depth = scene.inspected_surface.depth(departure)?;
    let arrival_depth = scene.inspected_surface.depth(arrival)?;
    let variation = arrival_depth - start_depth;
    if variation.abs() > f64::EPSILON {
        let mut cumul = 0.0;
        for layer in &scene.background.layers {
            cumul += layer.thickness_m;
            let t = (cumul - start_depth) / variation;
            if t > 0.0 && t < 1.0 {
                boundaries.push(t);
            }
        }
        let t_surface = (0.0 - start_depth) / variation;
        if t_surface > 0.0 && t_surface < 1.0 {
            boundaries.push(t_surface);
        }
    }

    for object in &scene.objects {
        for (input, output) in intervals_in_object(object, departure, &direction) {
            for t in [input, output] {
                if t > 0.0 && t < 1.0 {
                    boundaries.push(t);
                }
            }
        }
    }

    boundaries.sort_by(f64::total_cmp);

    let background_thickness = scene.background.total_thickness_m();
    let mut crossings: Vec<Crossing> = Vec::new();
    for pair in boundaries.windows(2) {
        let (t1, t2) = (pair[0], pair[1]);
        if t2 - t1 <= BOUNDARY_TOLERANCE {
            continue;
        }
        let medium = point_on_ray(departure, &direction, 0.5 * (t1 + t2));
        let length_m = (t2 - t1) * total_length;

        let winning_object = scene
            .objects
            .iter()
            .rev()
            .find(|object| object_contains(object, &medium));

        let (latents, matter) = match winning_object {
            Some(object) => (object.latents.clone(), object.id.clone()),
            None => {
                let depth = scene.inspected_surface.depth(&medium)?;
                if depth < 0.0 {
                    (
                        Latents::dry("air", 0.0),
                        "air (above the surface)".to_string(),
                    )
                } else {
                    match scene.background.layer_a(depth) {
                        Some(layer) => (layer.latents.clone(), layer.name.clone()),
                        None => {
                            return Err(GprError::MalformedFile(format!(
                                "the path goes down to {depth:.3} m while the described \
                                 background stops at {background_thickness:.3} m: incomplete scene"
                            )));
                        }
                    }
                }
            }
        };

        crossings.push(Crossing {
            length_m,
            latents,
            matter,
        });
    }

    Ok(crossings)
}

pub fn fresnel_radius_m(wavelength_m: f64, path_length_m: f64) -> Result<f64, GprError> {
    base::error::check_strictly_positive("wavelength_m", wavelength_m)?;
    base::error::check_strictly_positive("path_length_m", path_length_m)?;
    Ok((wavelength_m * path_length_m / 4.0).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base::frames::{Extent, Frame};
    use base::scene::{Background, InspectedSurface, Layer, ObjectType};

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    fn street() -> Scene {
        Scene::new(
            "rays-street",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(
                Point3::new(-10.0, -10.0, -5.0),
                Point3::new(30.0, 20.0, 1.0),
            )
            .unwrap(),
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05)).unwrap(),
                Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20)).unwrap(),
                Layer::new("fill", 3.62, Latents::wet("urban_fill", 0.30, 0.50)).unwrap(),
            ]),
        )
        .unwrap()
    }

    fn total(crossings: &[Crossing]) -> f64 {
        crossings.iter().map(|t| t.length_m).sum()
    }

    #[test]
    fn vertical_path_recovers_layer_thicknesses() {
        let scene = street();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        assert_eq!(crossings.len(), 3);
        assert_eq!(crossings[0].matter, "asphalt");
        assert!(close(crossings[0].length_m, 0.08));
        assert_eq!(crossings[1].matter, "gravel");
        assert!(close(crossings[1].length_m, 0.30));
        assert_eq!(crossings[2].matter, "fill");
        assert!(close(crossings[2].length_m, 2.62));
        assert!(close(total(&crossings), 3.0));
    }

    #[test]
    fn oblique_path_lengthens_each_layer_by_same_factor() {
        let scene = street();
        let crossings = split_path(
            &scene,
            &Point3::new(0.0, 3.0, 0.0),
            &Point3::new(3.0, 3.0, -3.0),
        )
        .unwrap();
        let factor = std::f64::consts::SQRT_2;
        assert!(close(crossings[0].length_m, 0.08 * factor));
        assert!(close(crossings[1].length_m, 0.30 * factor));
        assert!(close(total(&crossings), 3.0 * factor));
    }

    #[test]
    fn sum_of_pieces_always_equals_path_length() {
        let mut scene = street();
        scene
            .add_object(
                Object::new(
                    "vault",
                    ObjectType::Vault,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 0.8,
                        half_z_m: 0.5,
                    },
                    Point3::new(5.0, 3.0, -1.5),
                    Latents::dry("air", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        for (departure, arrival) in [
            (Point3::new(5.0, 3.0, 0.0), Point3::new(5.0, 3.0, -3.0)),
            (Point3::new(0.0, 0.0, 0.0), Point3::new(9.0, 7.0, -3.5)),
            (Point3::new(2.0, 1.0, -0.2), Point3::new(8.0, 5.0, -2.9)),
        ] {
            let crossings = split_path(&scene, &departure, &arrival).unwrap();
            assert!(close(total(&crossings), departure.distance(&arrival)));
        }
    }

    #[test]
    fn vault_on_path_replaces_background_over_its_height() {
        let mut scene = street();
        scene
            .add_object(
                Object::new(
                    "vault",
                    ObjectType::Vault,
                    Geometry::Box {
                        half_x_m: 1.0,
                        half_y_m: 0.8,
                        half_z_m: 0.5,
                    },
                    Point3::new(5.0, 3.0, -1.5),
                    Latents::dry("air", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        let in_vault: f64 = crossings
            .iter()
            .filter(|t| t.matter == "vault")
            .map(|t| t.length_m)
            .sum();
        assert!(close(in_vault, 1.0));
        let in_fill: f64 = crossings
            .iter()
            .filter(|t| t.matter == "fill")
            .map(|t| t.length_m)
            .sum();
        assert!(close(in_fill, 1.62));
    }

    #[test]
    fn object_beside_path_changes_nothing() {
        let scene_without = street();
        let mut scene_with = street();
        scene_with
            .add_object(
                Object::new(
                    "vault-elsewhere",
                    ObjectType::Vault,
                    Geometry::Box {
                        half_x_m: 0.5,
                        half_y_m: 0.5,
                        half_z_m: 0.5,
                    },
                    Point3::new(15.0, 10.0, -1.5),
                    Latents::dry("air", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        let departure = Point3::new(5.0, 3.0, 0.0);
        let arrival = Point3::new(5.0, 3.0, -3.0);
        assert_eq!(
            split_path(&scene_without, &departure, &arrival).unwrap(),
            split_path(&scene_with, &departure, &arrival).unwrap()
        );
    }

    #[test]
    fn ellipsoid_crossed_through_center_measures_two_half_axes() {
        let mut scene = street();
        scene
            .add_object(
                Object::new(
                    "pit",
                    ObjectType::Pit,
                    Geometry::Ellipsoid {
                        half_x_m: 1.0,
                        half_y_m: 0.3,
                        half_z_m: 0.25,
                    },
                    Point3::new(5.0, 3.0, -1.5),
                    Latents::wet("urban_fill", 0.40, 0.45),
                )
                .unwrap(),
            )
            .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        let in_pit: f64 = crossings
            .iter()
            .filter(|t| t.matter == "pit")
            .map(|t| t.length_m)
            .sum();
        assert!(close(in_pit, 0.5), "{in_pit}");
    }

    #[test]
    fn pipe_crossed_through_measures_its_diameter() {
        let mut scene = street();
        scene
            .add_object(
                Object::new(
                    "aep",
                    ObjectType::Utility,
                    Geometry::Cylinder {
                        radius_m: 0.1,
                        length_m: 20.0,
                    },
                    Point3::new(5.0, 3.0, -0.9),
                    Latents::dry("cast_iron", 0.0),
                )
                .unwrap(),
            )
            .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        let in_pipe: f64 = crossings
            .iter()
            .filter(|t| t.matter == "aep")
            .map(|t| t.length_m)
            .sum();
        assert!(close(in_pipe, 0.2), "{in_pipe}");
    }

    #[test]
    fn utility_polyline_is_crossed_like_a_tube() {
        let mut scene = street();
        scene
            .add_object(
                Object::new(
                    "sewerage",
                    ObjectType::Utility,
                    Geometry::Polyline {
                        points: vec![Point3::new(0.0, 3.0, -1.2), Point3::new(20.0, 3.0, -1.2)],
                        radius_m: 0.15,
                    },
                    Point3::new(10.0, 3.0, -1.2),
                    Latents::dry("concrete", 0.12),
                )
                .unwrap(),
            )
            .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        let in_tube: f64 = crossings
            .iter()
            .filter(|t| t.matter == "sewerage")
            .map(|t| t.length_m)
            .sum();
        assert!(close(in_tube, 0.3), "{in_tube}");
    }

    #[test]
    fn last_object_in_list_wins_on_overlap() {
        let mut scene = street();
        for (name, material) in [("below", "urban_fill"), ("above", "air")] {
            scene
                .add_object(
                    Object::new(
                        name,
                        ObjectType::Unknown,
                        Geometry::Box {
                            half_x_m: 1.0,
                            half_y_m: 1.0,
                            half_z_m: 0.5,
                        },
                        Point3::new(5.0, 3.0, -1.5),
                        if material == "air" {
                            Latents::dry("air", 0.0)
                        } else {
                            Latents::wet(material, 0.4, 0.5)
                        },
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -3.0),
        )
        .unwrap();
        assert!(crossings.iter().any(|t| t.matter == "above"));
        assert!(!crossings.iter().any(|t| t.matter == "below"));
    }

    #[test]
    fn path_starting_above_roadway_crosses_air() {
        let scene = street();
        let crossings = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.05),
            &Point3::new(5.0, 3.0, -1.0),
        )
        .unwrap();
        assert!(crossings[0].matter.contains("air"));
        assert!(close(crossings[0].length_m, 0.05));
        assert_eq!(crossings[1].matter, "asphalt");
    }

    #[test]
    fn path_deeper_than_described_background_is_rejected() {
        let scene = street();
        let error_est = split_path(
            &scene,
            &Point3::new(5.0, 3.0, 0.0),
            &Point3::new(5.0, 3.0, -6.0),
        )
        .unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("incomplete scene"), "{text}");
    }

    #[test]
    fn zero_length_path_is_rejected() {
        let scene = street();
        let point = Point3::new(5.0, 3.0, -1.0);
        assert!(split_path(&scene, &point, &point).is_err());
    }

    #[test]
    fn wall_splits_like_soil() {
        let scene = Scene::new(
            "wall-rays",
            Frame::france_example(),
            InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
            Extent::new(Point3::new(0.0, -5.0, -1.0), Point3::new(2.0, 5.0, 4.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("facing", 0.15, Latents::dry("building_limestone", 0.20)).unwrap(),
                Layer::new("rubble", 1.05, Latents::dry("lime_mortar", 0.30)).unwrap(),
            ]),
        )
        .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(0.0, 0.0, 1.5),
            &Point3::new(1.2, 0.0, 1.5),
        )
        .unwrap();
        assert_eq!(crossings.len(), 2);
        assert_eq!(crossings[0].matter, "facing");
        assert!(close(crossings[0].length_m, 0.15));
        assert_eq!(crossings[1].matter, "rubble");
        assert!(close(crossings[1].length_m, 1.05));
    }

    #[test]
    fn fresnel_zone_is_thirty_five_centimeters_in_clay_at_four_hundred_mhz() {
        let wavelength = (base::units::VACUUM_SPEED / 20.0_f64.sqrt()) / 400e6;
        let ray = fresnel_radius_m(wavelength, 3.0).unwrap();
        assert!((ray - 0.35).abs() < 0.01, "{ray}");
    }

    #[test]
    fn fresnel_zone_rejects_absurd_inputs() {
        assert!(fresnel_radius_m(0.0, 3.0).is_err());
        assert!(fresnel_radius_m(0.1, -1.0).is_err());
    }

    #[test]
    fn point_in_box_is_recognized() {
        let object = Object::new(
            "bbox",
            ObjectType::Unknown,
            Geometry::Box {
                half_x_m: 1.0,
                half_y_m: 0.5,
                half_z_m: 0.25,
            },
            Point3::new(5.0, 3.0, -1.5),
            Latents::dry("air", 0.0),
        )
        .unwrap();
        assert!(object_contains(&object, &Point3::new(5.0, 3.0, -1.5)));
        assert!(object_contains(&object, &Point3::new(5.9, 3.4, -1.3)));
        assert!(!object_contains(&object, &Point3::new(6.5, 3.0, -1.5)));
        assert!(!object_contains(&object, &Point3::new(5.0, 3.0, -2.0)));
    }

    #[test]
    fn rotated_box_is_crossed_over_right_length() {
        let mut scene = street();
        scene
            .add_object(Object {
                id: "rotated".to_string(),
                object_type: ObjectType::Coffin,
                geometry: Geometry::Box {
                    half_x_m: 1.0,
                    half_y_m: 0.25,
                    half_z_m: 0.2,
                },
                center: Point3::new(5.0, 3.0, -1.5),
                rotation_rad: std::f64::consts::FRAC_PI_2,
                latents: Latents::dry("air", 0.0),
                prior_confidence: 0.5,
            })
            .unwrap();
        let crossings = split_path(
            &scene,
            &Point3::new(2.0, 3.0, -1.5),
            &Point3::new(8.0, 3.0, -1.5),
        )
        .unwrap();
        let inside: f64 = crossings
            .iter()
            .filter(|t| t.matter == "rotated")
            .map(|t| t.length_m)
            .sum();
        assert!(close(inside, 0.5), "{inside}");
    }
}
