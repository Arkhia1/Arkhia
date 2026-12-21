use std::path::Path;

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::GprError;

pub fn to_text<T: Serialize>(value: &T) -> Result<String, GprError> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    Ok(text)
}

pub fn from_text<T: DeserializeOwned>(text: &str) -> Result<T, GprError> {
    Ok(serde_json::from_str(text)?)
}

pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), GprError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent).map_err(|e| GprError::input_output(parent, e))?;
        }
    }
    let text = to_text(value)?;
    std::fs::write(path, text.as_bytes()).map_err(|e| GprError::input_output(path, e))
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, GprError> {
    let text = std::fs::read_to_string(path).map_err(|e| GprError::input_output(path, e))?;
    from_text(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::{Exposure, Extent, Frame, Point3};
    use crate::measurement::{Axis, Data, Measurement, Noise, Sensor};
    use crate::petrophysics::Latents;
    use crate::scene::{Background, InspectedSurface, Layer, Scene};
    use crate::traceability::Origin;

    fn temp_folder(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("gpr2077-test-{name}"));
        if path.exists() {
            let _ = std::fs::remove_dir_all(&path);
        }
        std::fs::create_dir_all(&path).expect("temporary folder");
        path
    }

    fn street_scene() -> Scene {
        let mut scene = Scene::new(
            "test-street",
            Frame::france_example()
                .with_local_frame(Point3::new(652_143.21, 6_862_456.78, 34.56), 0.37),
            InspectedSurface::soil(),
            Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0)).unwrap(),
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05)).unwrap(),
                Layer::new(
                    "fill",
                    3.92,
                    Latents::wet("urban_fill", 0.301_234_567_891_234_5, 0.5),
                )
                .unwrap(),
            ]),
        )
        .unwrap();
        scene.traceability = scene.traceability.clone().with_seed(2077);
        scene
    }

    fn radar_measurement() -> Measurement {
        Measurement::new(
            "test-profile",
            Sensor::radar_reflection(400e6),
            Frame::france_example(),
            vec![Exposure::from_position(Point3::origin())],
            vec![Exposure::from_position(Point3::new(0.2, 0.0, 0.0))],
            Axis::regular_time(4, 1e-10).unwrap(),
            Data::new(
                1,
                4,
                "V",
                vec![0.0, 0.123_456_789_012_345_67, -1.0 / 3.0, 1e-300],
                Origin::Simulation,
            )
            .unwrap(),
            Noise::robust(0.01).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn scene_round_trips_losslessly() {
        let folder = temp_folder("json-scene");
        let path = folder.join("scene.json");
        let departure = street_scene();
        write_json(&path, &departure).unwrap();
        let reread_one: Scene = read_json(&path).unwrap();
        assert_eq!(departure, reread_one);
        assert!(reread_one.check().is_ok());
    }

    #[test]
    fn scene_round_trips_bit_exact() {
        let folder = temp_folder("json-scene-bits");
        let first_item = folder.join("scene-1.json");
        let second = folder.join("scene-2.json");
        let departure = street_scene();

        write_json(&first_item, &departure).unwrap();
        let reread_one: Scene = read_json(&first_item).unwrap();
        write_json(&second, &reread_one).unwrap();

        let bytes_1 = std::fs::read(&first_item).unwrap();
        let bytes_2 = std::fs::read(&second).unwrap();
        assert_eq!(bytes_1, bytes_2, "the bytes of the file changed");

        let porosity_start = departure.background.layers[1].latents.porosity;
        let reread_porosity = reread_one.background.layers[1].latents.porosity;
        assert_eq!(porosity_start.to_bits(), reread_porosity.to_bits());
    }

    #[test]
    fn measurement_round_trips_bit_exact() {
        let folder = temp_folder("json-measurement-bits");
        let first_item = folder.join("measurement-1.json");
        let second = folder.join("measurement-2.json");
        let departure = radar_measurement();

        write_json(&first_item, &departure).unwrap();
        let reread_one: Measurement = read_json(&first_item).unwrap();
        write_json(&second, &reread_one).unwrap();

        assert_eq!(
            std::fs::read(&first_item).unwrap(),
            std::fs::read(&second).unwrap()
        );
        assert_eq!(departure, reread_one);
        for (a, b) in departure
            .data
            .values
            .iter()
            .zip(reread_one.data.values.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn file_has_unix_line_endings() {
        let folder = temp_folder("json-line-endings");
        let path = folder.join("scene.json");
        write_json(&path, &street_scene()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(
            !bytes.contains(&b'\r'),
            "the file contains carriage returns"
        );
        assert_eq!(*bytes.last().unwrap(), b'\n');
    }

    #[test]
    fn parent_folder_is_created_if_needed() {
        let folder = temp_folder("json-folder");
        let path = folder.join("sub/folder/scene.json");
        write_json(&path, &street_scene()).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn missing_file_gives_error_naming_the_path() {
        let outcome: Result<Scene, GprError> =
            read_json(Path::new("path/that/does/not-exist/scene.json"));
        let error_est = outcome.unwrap_err();
        assert!(error_est.to_string().contains("scene.json"), "{error_est}");
    }

    #[test]
    fn malformed_json_gives_json_error() {
        let outcome: Result<Scene, GprError> = from_text("{ this is not json }");
        assert!(outcome.is_err());
    }

    #[test]
    fn valid_but_incomplete_json_is_rejected() {
        let outcome: Result<Scene, GprError> = from_text("{\"id\": \"x\"}");
        assert!(outcome.is_err());
    }

    #[test]
    fn sixteen_digit_float_reads_back_bit_exact() {
        let text = "0.9188580127069649";
        let value: f64 = from_text(text).unwrap();
        assert_eq!(value.to_bits(), 4_606_451_556_752_543_379_u64);
        assert_eq!(to_text(&value).unwrap().trim(), text);
    }

    #[test]
    fn hard_floats_cross_the_file_without_losing_a_bit() {
        let folder = temp_folder("json-hard-floats");
        let path = folder.join("floats.json");
        let departure: Vec<f64> = vec![
            -1.0 / 3.0,
            1e-300,
            1.797_693e308,
            std::f64::consts::PI,
            0.918_858_012_706_964_9,
            0.123_456_789_012_345_67,
            f64::MIN_POSITIVE,
            f64::EPSILON,
        ];
        write_json(&path, &departure).unwrap();
        let reread_all: Vec<f64> = read_json(&path).unwrap();
        for (a, b) in departure.iter().zip(reread_all.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "{a} came back as {b}");
        }
    }

    #[test]
    fn json_text_is_human_readable() {
        let text = to_text(&street_scene()).unwrap();
        assert!(text.contains("\n  \"id\""), "{text}");
        assert!(text.contains("\"epsg_horizontal\": 2154"));
        assert!(text.contains("\"epsg_vertical\": 5720"));
    }
}
