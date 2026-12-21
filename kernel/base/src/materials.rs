use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::GprError;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Setting {
    pub version: String,
    pub archie_with_defaults: f64,
    pub archie_m_default: f64,
    pub archie_n_default: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub label: String,
    pub solid_permittivity: f64,
    pub solid_density: f64,
    pub solid_conductivity: f64,
    #[serde(default)]
    pub typical_porosity: f64,
    #[serde(default)]
    pub archie_a: Option<f64>,
    #[serde(default)]
    pub archie_m: Option<f64>,
    #[serde(default)]
    pub archie_n: Option<f64>,
    #[serde(default)]
    pub conductor: bool,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialTable {
    pub setting: Setting,
    pub materials: BTreeMap<String, Material>,
}

impl MaterialTable {
    pub fn load(path: &Path) -> Result<Self, GprError> {
        let text = std::fs::read_to_string(path).map_err(|e| GprError::input_output(path, e))?;
        let table: MaterialTable = toml::from_str(&text)?;
        table.check()?;
        Ok(table)
    }

    pub fn material(&self, key: &str) -> Result<&Material, GprError> {
        self.materials
            .get(key)
            .ok_or_else(|| GprError::UnknownMaterial(key.to_string()))
    }

    pub fn count(&self) -> usize {
        self.materials.len()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.materials.is_empty() {
            return Err(GprError::MalformedFile("empty material table".to_string()));
        }
        for (key, material) in &self.materials {
            if key.chars().any(|c| c.is_uppercase() || !c.is_ascii()) {
                return Err(GprError::MalformedFile(format!(
                    "material key \"{key}\": lower case and ASCII only"
                )));
            }
            if material.solid_permittivity < 1.0 {
                return Err(GprError::out_of_domain(
                    &format!("{key}.solid_permittivity"),
                    material.solid_permittivity,
                    ">= 1",
                ));
            }
            if !(material.solid_density > 0.0 && material.solid_density.is_finite()) {
                return Err(GprError::out_of_domain(
                    &format!("{key}.solid_density"),
                    material.solid_density,
                    "finite and > 0",
                ));
            }
            if material.solid_conductivity < 0.0 {
                return Err(GprError::out_of_domain(
                    &format!("{key}.solid_conductivity"),
                    material.solid_conductivity,
                    ">= 0",
                ));
            }
            crate::error::check_fraction(
                &format!("{key}.typical_porosity"),
                material.typical_porosity,
            )?;
        }
        Ok(())
    }

    pub fn archie_exponents(&self, material: &Material) -> (f64, f64, f64) {
        (
            material
                .archie_a
                .unwrap_or(self.setting.archie_with_defaults),
            material.archie_m.unwrap_or(self.setting.archie_m_default),
            material.archie_n.unwrap_or(self.setting.archie_n_default),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml")
    }

    fn table() -> MaterialTable {
        MaterialTable::load(&table_path()).expect("the repository table must be readable")
    }

    #[test]
    fn repository_table_reads_and_checks() {
        let table = table();
        assert!(table.count() >= 19, "{} materials", table.count());
        assert!(table.check().is_ok());
    }

    #[test]
    fn requested_materials_are_all_present() {
        let table = table();
        for key in [
            "air",
            "water",
            "sand",
            "silt",
            "clay",
            "topsoil",
            "urban_fill",
            "gravel",
            "asphalt",
            "concrete",
            "brick",
            "building_limestone",
            "limestone",
            "lime_mortar",
            "wood",
            "bone",
            "pvc",
            "cast_iron",
            "steel",
        ] {
            assert!(table.material(key).is_ok(), "missing material: {key}");
        }
    }

    #[test]
    fn unknown_material_gives_explicit_error() {
        let error_est = table().material("adamantium").unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("adamantium"), "{text}");
        assert!(text.contains("materials.toml"), "{text}");
    }

    #[test]
    fn concrete_carries_nist_density() {
        let table = table();
        let concrete = table.material("concrete").unwrap();
        assert_eq!(concrete.solid_density, 2300.0);
        assert!(concrete.source.contains("NIST"), "{}", concrete.source);
    }

    #[test]
    fn asphalt_and_gravel_carry_project_calculation_densities() {
        let table = table();
        assert_eq!(table.material("asphalt").unwrap().solid_density, 2350.0);
        assert!(table.material("gravel").unwrap().solid_density > 2000.0);
    }

    #[test]
    fn water_carries_crc_values() {
        let table = table();
        let water = table.material("water").unwrap();
        assert_eq!(water.solid_permittivity, 80.1);
        assert_eq!(water.solid_density, 998.2);
    }

    #[test]
    fn air_has_permittivity_one() {
        assert_eq!(table().material("air").unwrap().solid_permittivity, 1.0);
    }

    #[test]
    fn metals_are_marked_conductive() {
        let table = table();
        assert!(table.material("cast_iron").unwrap().conductor);
        assert!(table.material("steel").unwrap().conductor);
        assert!(!table.material("pvc").unwrap().conductor);
    }

    #[test]
    fn each_material_cites_its_source() {
        for (key, material) in &table().materials {
            assert!(
                !material.source.trim().is_empty(),
                "material {key} has no source"
            );
        }
    }

    #[test]
    fn sand_has_its_own_archie_exponents() {
        let table = table();
        let sand = table.material("sand").unwrap();
        let (a, m, n) = table.archie_exponents(sand);
        assert_eq!(a, 1.0);
        assert_eq!(m, 1.4);
        assert_eq!(n, 2.0);
    }

    #[test]
    fn material_without_exponents_gets_defaults() {
        let table = table();
        let concrete = table.material("concrete").unwrap();
        let (a, m, n) = table.archie_exponents(concrete);
        assert_eq!((a, m, n), (1.0, 2.0, 2.0));
    }

    #[test]
    fn empty_table_is_rejected() {
        let table = MaterialTable {
            setting: Setting {
                version: "1.0".to_string(),
                archie_with_defaults: 1.0,
                archie_m_default: 2.0,
                archie_n_default: 2.0,
            },
            materials: BTreeMap::new(),
        };
        assert!(table.check().is_err());
    }

    #[test]
    fn permittivity_below_one_is_rejected() {
        let mut table = table();
        table.materials.get_mut("sand").unwrap().solid_permittivity = 0.5;
        assert!(table.check().is_err());
    }

    #[test]
    fn missing_file_gives_io_error() {
        let error_est = MaterialTable::load(std::path::Path::new("does-not-exist.toml"));
        assert!(error_est.is_err());
    }
}
