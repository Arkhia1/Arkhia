use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::GprError;
use crate::traceability::Origin;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub unit: String,
    pub origin: Origin,
}

impl Array {
    pub fn new(
        shape: Vec<usize>,
        values: Vec<f64>,
        unit: &str,
        origin: Origin,
    ) -> Result<Self, GprError> {
        let array = Array {
            shape,
            values,
            unit: unit.to_string(),
            origin,
        };
        array.check()?;
        Ok(array)
    }

    pub fn expected_size(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.shape.is_empty() || self.shape.contains(&0) {
            return Err(GprError::InconsistentShape {
                shape: self.shape.clone(),
                values: self.values.len(),
            });
        }
        if self.expected_size() != self.values.len() {
            return Err(GprError::InconsistentShape {
                shape: self.shape.clone(),
                values: self.values.len(),
            });
        }
        if self.unit.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "an array without a unit cannot be used".to_string(),
            ));
        }
        Ok(())
    }
}

fn chunk_path(folder: &Path, dimensions: usize) -> PathBuf {
    let mut path = folder.join("c");
    for _ in 0..dimensions {
        path = path.join("0");
    }
    path
}

pub fn write_zarr(folder: &Path, array: &Array) -> Result<(), GprError> {
    array.check()?;

    std::fs::create_dir_all(folder).map_err(|e| GprError::input_output(folder, e))?;

    let metadata = serde_json::json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": array.shape,
        "data_type": "float64",
        "chunk_grid": {
            "name": "regular",
            "configuration": { "chunk_shape": array.shape }
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": { "separator": "/" }
        },
        "fill_value": 0.0,
        "codecs": [
            { "name": "bytes", "configuration": { "endian": "little" } }
        ],
        "attributes": {
            "unit": array.unit,
            "origin": array.origin,
            "produced_by": format!("GPR-2077 base {}", env!("CARGO_PKG_VERSION")),
            "contract_version": crate::CONTRACT_VERSION,
        }
    });

    let metadata_path = folder.join("zarr.json");
    super::json::write_json(&metadata_path, &metadata)?;

    let mut bytes = Vec::with_capacity(array.values.len() * 8);
    for value in &array.values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let chunk_path = chunk_path(folder, array.shape.len());
    if let Some(parent) = chunk_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| GprError::input_output(parent, e))?;
    }
    std::fs::write(&chunk_path, &bytes).map_err(|e| GprError::input_output(&chunk_path, e))?;

    Ok(())
}

pub fn read_zarr(folder: &Path) -> Result<Array, GprError> {
    let metadata_path = folder.join("zarr.json");
    let metadata: serde_json::Value = super::json::read_json(&metadata_path)?;

    let format = metadata.get("zarr_format").and_then(|v| v.as_u64());
    if format != Some(3) {
        return Err(GprError::MalformedFile(format!(
            "zarr_format expected 3, read {format:?}"
        )));
    }
    let data_type = metadata.get("data_type").and_then(|v| v.as_str());
    if data_type != Some("float64") {
        return Err(GprError::MalformedFile(format!(
            "data_type expected float64, read {data_type:?}"
        )));
    }

    let shape: Vec<usize> = metadata
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| GprError::MalformedFile("shape field missing".to_string()))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();

    let chunk_shape: Vec<usize> = metadata
        .get("chunk_grid")
        .and_then(|v| v.get("configuration"))
        .and_then(|v| v.get("chunk_shape"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| GprError::MalformedFile("chunk_shape field missing".to_string()))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    if chunk_shape != shape {
        return Err(GprError::MalformedFile(
            "several chunks: not supported in phase 1".to_string(),
        ));
    }

    let endianness = metadata
        .get("codecs")
        .and_then(|v| v.as_array())
        .and_then(|list| list.first())
        .and_then(|codec| codec.get("configuration"))
        .and_then(|config| config.get("endian"))
        .and_then(|v| v.as_str());
    if endianness != Some("little") {
        return Err(GprError::MalformedFile(format!(
            "only little-endian is supported, read {endianness:?}"
        )));
    }

    let unit = metadata
        .get("attributes")
        .and_then(|v| v.get("unit"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let origin: Origin = metadata
        .get("attributes")
        .and_then(|v| v.get("origin"))
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(Origin::Simulation);

    let chunk_path = chunk_path(folder, shape.len());
    let bytes = std::fs::read(&chunk_path).map_err(|e| GprError::input_output(&chunk_path, e))?;
    if bytes.len() % 8 != 0 {
        return Err(GprError::MalformedFile(format!(
            "the chunk is {} bytes long, not a multiple of 8",
            bytes.len()
        )));
    }
    let mut values = Vec::with_capacity(bytes.len() / 8);
    for group in bytes.chunks_exact(8) {
        let mut eight = [0u8; 8];
        eight.copy_from_slice(group);
        values.push(f64::from_le_bytes(eight));
    }

    let array = Array {
        shape,
        values,
        unit,
        origin,
    };
    array.check()?;
    Ok(array)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("gpr2077-test-{name}"));
        if path.exists() {
            let _ = std::fs::remove_dir_all(&path);
        }
        std::fs::create_dir_all(&path).expect("temporary folder");
        path
    }

    fn test_array() -> Array {
        Array::new(
            vec![2, 3],
            vec![
                0.0,
                -1.0 / 3.0,
                1e-300,
                std::f64::consts::PI,
                -0.000_000_123_456_789,
                1.797_693e308,
            ],
            "V",
            Origin::Simulation,
        )
        .unwrap()
    }

    #[test]
    fn array_round_trips_bit_exact() {
        let folder = temp_folder("zarr-round-trip").join("profile.zarr");
        let departure = test_array();
        write_zarr(&folder, &departure).unwrap();
        let reread = read_zarr(&folder).unwrap();
        assert_eq!(departure, reread);
        for (a, b) in departure.values.iter().zip(reread.values.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "{a} read back as {b}");
        }
    }

    #[test]
    fn disk_layout_is_zarr_v3() {
        let folder = temp_folder("zarr-layout").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        assert!(folder.join("zarr.json").exists());
        assert!(folder.join("c").join("0").join("0").exists());
        let bytes = std::fs::read(folder.join("c").join("0").join("0")).unwrap();
        assert_eq!(bytes.len(), 48);
    }

    #[test]
    fn metadata_state_format_and_origin() {
        let folder = temp_folder("zarr-metadata").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        let text = std::fs::read_to_string(folder.join("zarr.json")).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["zarr_format"], 3);
        assert_eq!(value["data_type"], "float64");
        assert_eq!(value["node_type"], "array");
        assert_eq!(value["attributes"]["unit"], "V");
        assert_eq!(value["attributes"]["origin"], "Simulation");
        assert_eq!(value["attributes"]["contract_version"], "1.0");
    }

    #[test]
    fn one_dimensional_array_works_too() {
        let folder = temp_folder("zarr-one-dimension").join("trace.zarr");
        let departure = Array::new(
            vec![4],
            vec![0.0, 1.0, 2.0, 3.0],
            "counts",
            Origin::Measurement,
        )
        .unwrap();
        write_zarr(&folder, &departure).unwrap();
        assert!(folder.join("c").join("0").exists());
        assert_eq!(read_zarr(&folder).unwrap(), departure);
    }

    #[test]
    fn three_dimensional_volume_works_too() {
        let folder = temp_folder("zarr-volume").join("volume.zarr");
        let departure = Array::new(
            vec![2, 2, 2],
            (0..8).map(f64::from).collect(),
            "permittivity",
            Origin::Reconstruction,
        )
        .unwrap();
        write_zarr(&folder, &departure).unwrap();
        assert!(folder.join("c").join("0").join("0").join("0").exists());
        assert_eq!(read_zarr(&folder).unwrap(), departure);
    }

    #[test]
    fn shape_not_matching_values_is_rejected() {
        assert!(Array::new(vec![2, 3], vec![0.0; 5], "V", Origin::Measurement).is_err());
        assert!(Array::new(Vec::new(), Vec::new(), "V", Origin::Measurement).is_err());
        assert!(Array::new(vec![0, 3], Vec::new(), "V", Origin::Measurement).is_err());
    }

    #[test]
    fn array_without_unit_is_rejected() {
        assert!(Array::new(vec![2], vec![0.0, 1.0], "  ", Origin::Measurement).is_err());
    }

    #[test]
    fn missing_folder_gives_an_error() {
        assert!(read_zarr(Path::new("folder/that/does-not-exist.zarr")).is_err());
    }

    #[test]
    fn another_zarr_version_is_rejected_not_guessed() {
        let folder = temp_folder("zarr-version").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        let path = folder.join("zarr.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(
            &path,
            text.replace("\"zarr_format\": 3", "\"zarr_format\": 2"),
        )
        .unwrap();
        let error_est = read_zarr(&folder).unwrap_err();
        assert!(error_est.to_string().contains("zarr_format"), "{error_est}");
    }

    #[test]
    fn another_data_type_is_rejected() {
        let folder = temp_folder("zarr-type").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        let path = folder.join("zarr.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("float64", "float32")).unwrap();
        assert!(read_zarr(&folder).is_err());
    }

    #[test]
    fn big_endian_is_rejected() {
        let folder = temp_folder("zarr-endianness").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        let path = folder.join("zarr.json");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("\"little\"", "\"big\"")).unwrap();
        assert!(read_zarr(&folder).is_err());
    }

    #[test]
    fn truncated_chunk_is_rejected() {
        let folder = temp_folder("zarr-truncated").join("profile.zarr");
        write_zarr(&folder, &test_array()).unwrap();
        let path = folder.join("c").join("0").join("0");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 8]).unwrap();
        assert!(read_zarr(&folder).is_err());
    }

    #[test]
    fn rewriting_gives_same_bytes() {
        let folder = temp_folder("zarr-rewrite");
        let first_item = folder.join("one.zarr");
        let second = folder.join("two.zarr");
        let departure = test_array();
        write_zarr(&first_item, &departure).unwrap();
        let reread = read_zarr(&first_item).unwrap();
        write_zarr(&second, &reread).unwrap();
        assert_eq!(
            std::fs::read(first_item.join("c").join("0").join("0")).unwrap(),
            std::fs::read(second.join("c").join("0").join("0")).unwrap()
        );
    }
}
