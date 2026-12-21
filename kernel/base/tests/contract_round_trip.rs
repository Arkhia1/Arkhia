use base::frames::{Exposure, Extent, Frame, Point3, Vector3};
use base::likelihood::{fuse, Likelihood, NoiseLikelihood};
use base::materials::MaterialTable;
use base::measurement::{Axis, Data, Measurement, Noise, Sensor};
use base::petrophysics::{properties, Latents};
use base::scene::{Background, Geometry, InspectedSurface, Layer, Object, ObjectType, Scene};
use base::simulator::{Fidelity, Prediction};
use base::storage::{read_json, read_zarr, write_json, write_zarr, Array};
use base::traceability::Origin;

fn temp_folder(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("gpr2077-contract-{name}"));
    if path.exists() {
        let _ = std::fs::remove_dir_all(&path);
    }
    std::fs::create_dir_all(&path).expect("temporary folder");
    path
}

fn material_table() -> MaterialTable {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../configurations/materials/materials.toml");
    MaterialTable::load(&path).expect("material table of the repository")
}

fn virtual_street() -> Scene {
    let mut scene = Scene::new(
        "cemetery-street",
        Frame::france_example()
            .with_local_frame(Point3::new(652_143.21, 6_862_456.78, 34.56), 0.37),
        InspectedSurface::soil(),
        Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0)).unwrap(),
        Background::from_layers(vec![
            Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05)).unwrap(),
            Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20)).unwrap(),
            Layer::new(
                "fill",
                3.62,
                Latents::wet("urban_fill", 0.301_234_567_891_234_5, 0.498_765_4),
            )
            .unwrap(),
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
                "aep-12",
                ObjectType::Utility,
                Geometry::Polyline {
                    points: vec![Point3::new(0.0, 1.5, -0.9), Point3::new(20.0, 1.5, -0.9)],
                    radius_m: 0.1,
                },
                Point3::new(10.0, 1.5, -0.9),
                Latents::dry("cast_iron", 0.0),
            )
            .unwrap(),
        )
        .unwrap();

    scene
}

fn radar_profile() -> Measurement {
    let values = vec![
        0.0,
        -1.0 / 3.0,
        1e-300,
        std::f64::consts::PI,
        0.123_456_789_012_345_67,
        -0.000_000_123_456_789,
        1.0,
        -1.0,
        0.5,
    ];
    Measurement::new(
        "north-profile-400mhz",
        Sensor::radar_reflection(400e6),
        Frame::france_example(),
        (0..3)
            .map(|i| Exposure::from_position(Point3::new(f64::from(i) * 0.5, 3.0, 0.0)))
            .collect(),
        (0..3)
            .map(|i| Exposure::from_position(Point3::new(f64::from(i) * 0.5 + 0.2, 3.0, 0.0)))
            .collect(),
        Axis::regular_time(3, 1e-10).unwrap(),
        Data::new(3, 3, "V", values, Origin::Simulation).unwrap(),
        Noise::robust(0.01).unwrap(),
    )
    .unwrap()
}

#[test]
fn scene_file_round_trips_bit_exact() {
    let folder = temp_folder("scene");
    let first_item = folder.join("scene-1.json");
    let second = folder.join("scene-2.json");

    let departure = virtual_street();
    write_json(&first_item, &departure).unwrap();
    let reread_one: Scene = read_json(&first_item).unwrap();
    write_json(&second, &reread_one).unwrap();

    assert_eq!(
        departure, reread_one,
        "the scene read back differs from the scene written"
    );
    assert_eq!(
        std::fs::read(&first_item).unwrap(),
        std::fs::read(&second).unwrap(),
        "the bytes of the scene file changed"
    );
    assert!(reread_one.check().is_ok());
    assert_eq!(reread_one.object_count(), 2);
    assert_eq!(reread_one.funerary_objects().len(), 1);
}

#[test]
fn measurement_file_round_trips_bit_exact() {
    let folder = temp_folder("measurement");
    let first_item = folder.join("measurement-1.json");
    let second = folder.join("measurement-2.json");

    let departure = radar_profile();
    write_json(&first_item, &departure).unwrap();
    let reread_one: Measurement = read_json(&first_item).unwrap();
    write_json(&second, &reread_one).unwrap();

    assert_eq!(departure, reread_one);
    assert_eq!(
        std::fs::read(&first_item).unwrap(),
        std::fs::read(&second).unwrap()
    );
    for (a, b) in departure
        .data
        .values
        .iter()
        .zip(reread_one.data.values.iter())
    {
        assert_eq!(a.to_bits(), b.to_bits(), "{a} came back as {b}");
    }
}

#[test]
fn crypt_wall_uses_the_same_contract() {
    let folder = temp_folder("wall");
    let path = folder.join("wall.json");

    let mut scene = Scene::new(
        "crypt-north-wall",
        Frame::from_epsg(2154, 5720),
        InspectedSurface::wall(Vector3::new(1.0, 0.0, 0.0)).unwrap(),
        Extent::new(Point3::origin(), Point3::new(1.2, 4.0, 3.0)).unwrap(),
        Background::from_layers(vec![
            Layer::new("facing", 0.15, Latents::dry("building_limestone", 0.20)).unwrap(),
            Layer::new("rubble", 1.05, Latents::dry("lime_mortar", 0.30)).unwrap(),
        ]),
    )
    .unwrap();

    scene
        .add_object(
            Object::new(
                "walled-void-01",
                ObjectType::WalledVoid,
                Geometry::Box {
                    half_x_m: 0.3,
                    half_y_m: 0.5,
                    half_z_m: 0.9,
                },
                Point3::new(0.7, 2.0, 1.5),
                Latents::dry("air", 0.0),
            )
            .unwrap(),
        )
        .unwrap();

    write_json(&path, &scene).unwrap();
    let reread_one: Scene = read_json(&path).unwrap();
    assert_eq!(scene, reread_one);

    let depth = reread_one
        .inspected_surface
        .depth(&Point3::new(0.7, 2.0, 1.5))
        .unwrap();
    assert!((depth - 0.7).abs() < 1e-12, "{depth}");
}

#[test]
fn site_outside_france_uses_the_same_contract() {
    let folder = temp_folder("world");
    for (horizontal, vertical) in [(27700u32, 5701u32), (32633, 5773), (2154, 5720)] {
        let path = folder.join(format!("scene-{horizontal}.json"));
        let scene = Scene::new(
            "site",
            Frame::from_epsg(horizontal, vertical),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -3.0), Point3::new(10.0, 5.0, 0.0)).unwrap(),
            Background::from_layers(vec![Layer::new(
                "fill",
                3.0,
                Latents::wet("urban_fill", 0.3, 0.5),
            )
            .unwrap()]),
        )
        .unwrap();
        write_json(&path, &scene).unwrap();
        let reread_one: Scene = read_json(&path).unwrap();
        assert_eq!(reread_one.frame.epsg_horizontal, horizontal);
        assert_eq!(reread_one.frame.epsg_vertical, vertical);
    }
}

#[test]
fn trace_array_round_trips_zarr_bit_exact() {
    let folder = temp_folder("zarr").join("traces.zarr");
    let measurement = radar_profile();
    let departure = Array::new(
        measurement.data.shape.clone(),
        measurement.data.values.clone(),
        &measurement.data.unit,
        measurement.data.origin,
    )
    .unwrap();

    write_zarr(&folder, &departure).unwrap();
    let reread = read_zarr(&folder).unwrap();
    assert_eq!(departure, reread);
    for (a, b) in departure.values.iter().zip(reread.values.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn scene_to_likelihood_pipeline_chains() {
    let table = material_table();
    let scene = virtual_street();
    let measurement = radar_profile();

    let fill = &scene.background.layers[2].latents;
    let p = properties(fill, &table).unwrap();
    assert!(p.permittivity > 1.0);
    assert!(p.speed_m_per_s < base::units::VACUUM_SPEED);

    let prediction = Prediction::new(
        measurement.data.shape.clone(),
        &measurement.data.unit,
        measurement.data.values.clone(),
        Fidelity::Analytic,
    )
    .unwrap();
    assert_eq!(prediction.origin, Origin::Simulation);

    let likelihood = NoiseLikelihood::from_noise(measurement.noise.clone()).unwrap();
    let log_radar = likelihood
        .log_likelihood(&measurement, &prediction)
        .unwrap();
    assert!(log_radar.is_finite());

    let wrong = Prediction::new(
        measurement.data.shape.clone(),
        &measurement.data.unit,
        vec![10.0; measurement.data.values.len()],
        Fidelity::Analytic,
    )
    .unwrap();
    let log_false = likelihood.log_likelihood(&measurement, &wrong).unwrap();
    assert!(log_radar > log_false);

    let agreement = fuse(&[log_radar, log_radar]);
    let disagreement = fuse(&[log_radar, log_false]);
    assert!(agreement > disagreement);
}

#[test]
fn each_scene_material_exists_in_the_table() {
    let table = material_table();
    let scene = virtual_street();
    for layer in &scene.background.layers {
        assert!(
            properties(&layer.latents, &table).is_ok(),
            "layer \"{}\": material \"{}\" not found",
            layer.name,
            layer.latents.material
        );
    }
    for object in &scene.objects {
        assert!(
            properties(&object.latents, &table).is_ok(),
            "object \"{}\": material \"{}\" not found",
            object.id,
            object.latents.material
        );
    }
}

#[test]
fn hand_edited_scene_file_is_rejected() {
    let folder = temp_folder("tampered-scene");
    let path = folder.join("scene.json");
    write_json(&path, &virtual_street()).unwrap();

    let text = std::fs::read_to_string(&path).unwrap();
    let trafficked = text.replace("\"porosity\": 0.05", "\"porosity\": 1.5");
    assert_ne!(text, trafficked, "the substitution must have taken place");
    std::fs::write(&path, trafficked).unwrap();

    let reread_one: Scene = read_json(&path).unwrap();
    assert!(
        reread_one.check().is_err(),
        "a porosity of 1.5 must be rejected"
    );
}
