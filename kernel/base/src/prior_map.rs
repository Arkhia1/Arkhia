use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{check_fraction, check_positive, check_strictly_positive, GprError};
use crate::frames::{Frame, Point3};
use crate::scene::ObjectType;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnownUtility {
    pub id: String,
    pub nature: String,
    pub points: Vec<Point3>,
    pub diameter_m: f64,
    pub position_uncertainty_m: f64,
    pub source: String,
}

impl KnownUtility {
    pub fn check(&self) -> Result<(), GprError> {
        if self.points.len() < 2 {
            return Err(GprError::MalformedFile(format!(
                "utility \"{}\" has fewer than two points",
                self.id
            )));
        }
        check_strictly_positive("diameter_m", self.diameter_m)?;
        check_positive("position_uncertainty_m", self.position_uncertainty_m)?;
        Ok(())
    }

    pub fn length_m(&self) -> f64 {
        self.points
            .windows(2)
            .map(|pair| pair[0].distance(&pair[1]))
            .sum()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Polygon {
    pub vertices: Vec<Point3>,
}

impl Polygon {
    pub fn check(&self) -> Result<(), GprError> {
        if self.vertices.len() < 3 {
            return Err(GprError::MalformedFile(
                "a polygon needs at least three vertices".to_string(),
            ));
        }
        Ok(())
    }

    pub fn area_m2(&self) -> f64 {
        let n = self.vertices.len();
        if n < 3 {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 0..n {
            let a = &self.vertices[i];
            let b = &self.vertices[(i + 1) % n];
            sum += a.x * b.y - b.x * a.y;
        }
        sum.abs() / 2.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoilClass {
    pub material: String,
    pub min_porosity: f64,
    pub max_porosity: f64,
    pub zone: Polygon,
}

impl SoilClass {
    pub fn check(&self) -> Result<(), GprError> {
        check_fraction("min_porosity", self.min_porosity)?;
        check_fraction("max_porosity", self.max_porosity)?;
        let ordinate = self.min_porosity <= self.max_porosity;
        if !ordinate {
            return Err(GprError::out_of_domain(
                "min_porosity",
                self.min_porosity,
                "less than or equal to max_porosity",
            ));
        }
        self.zone.check()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorMap {
    pub id: String,
    pub contract_version: String,
    pub frame: Frame,
    pub densities_per_m2: BTreeMap<String, f64>,
    #[serde(default)]
    pub known_utilities: Vec<KnownUtility>,
    #[serde(default)]
    pub soil_classes: Vec<SoilClass>,
    #[serde(default)]
    pub excluded_zones: Vec<Polygon>,
    pub source: String,
    pub date: String,
    pub confidence_level: f64,
}

impl PriorMap {
    pub fn empty(id: &str, frame: Frame) -> Self {
        PriorMap {
            id: id.to_string(),
            contract_version: crate::CONTRACT_VERSION.to_string(),
            frame,
            densities_per_m2: BTreeMap::new(),
            known_utilities: Vec::new(),
            soil_classes: Vec::new(),
            excluded_zones: Vec::new(),
            source: "no map provided".to_string(),
            date: "1970-01-01".to_string(),
            confidence_level: 0.0,
        }
    }

    pub fn with_density(mut self, object_type: ObjectType, density_per_m2: f64) -> Self {
        self.densities_per_m2
            .insert(object_type.label().to_string(), density_per_m2);
        self
    }

    pub fn density(&self, object_type: ObjectType) -> f64 {
        self.densities_per_m2
            .get(object_type.label())
            .copied()
            .unwrap_or(0.0)
    }

    pub fn expected_count(&self, object_type: ObjectType, area_m2: f64) -> f64 {
        self.density(object_type) * area_m2
    }

    pub fn is_empty(&self) -> bool {
        self.densities_per_m2.is_empty()
            && self.known_utilities.is_empty()
            && self.soil_classes.is_empty()
            && self.excluded_zones.is_empty()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.contract_version != crate::CONTRACT_VERSION {
            return Err(GprError::ContractVersion {
                read_back: self.contract_version.clone(),
                expected_value: crate::CONTRACT_VERSION.to_string(),
            });
        }
        self.frame.check()?;
        for (object_type, density) in &self.densities_per_m2 {
            check_positive(&format!("density of {object_type}"), *density)?;
        }
        for utility in &self.known_utilities {
            utility.check()?;
        }
        for class in &self.soil_classes {
            class.check()?;
        }
        for zone in &self.excluded_zones {
            zone.check()?;
        }
        check_fraction("confidence_level", self.confidence_level)?;
        if self.source.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "a prior map without a source is not usable".to_string(),
            ));
        }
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

    fn cemetery_map() -> PriorMap {
        let mut site_map = PriorMap::empty("old-cemetery", Frame::france_example())
            .with_density(ObjectType::Pit, 0.5)
            .with_density(ObjectType::Vault, 0.02);
        site_map.source = "parish archives + Napoleonic cadastre".to_string();
        site_map.date = "2026-10-19".to_string();
        site_map.confidence_level = 0.6;
        site_map
    }

    #[test]
    fn empty_map_is_valid_and_brings_nothing() {
        let site_map = PriorMap::empty("no-archives", Frame::france_example());
        assert!(site_map.check().is_ok());
        assert!(site_map.is_empty());
        assert_eq!(site_map.density(ObjectType::Pit), 0.0);
    }

    #[test]
    fn cemetery_map_gives_expected_pit_count() {
        let site_map = cemetery_map();
        assert!(site_map.check().is_ok());
        assert!(!site_map.is_empty());
        assert!(close(site_map.expected_count(ObjectType::Pit, 120.0), 60.0));
        assert!(close(
            site_map.expected_count(ObjectType::Vault, 120.0),
            2.4
        ));
        assert!(close(
            site_map.expected_count(ObjectType::Pillar, 120.0),
            0.0
        ));
    }

    #[test]
    fn negative_density_is_rejected() {
        let mut site_map = cemetery_map();
        site_map.densities_per_m2.insert("pit".to_string(), -1.0);
        assert!(site_map.check().is_err());
    }

    #[test]
    fn known_utility_has_length_and_uncertainty() {
        let utility = KnownUtility {
            id: "AEP-12".to_string(),
            nature: "drinking water".to_string(),
            points: vec![Point3::new(0.0, 1.5, -0.9), Point3::new(20.0, 1.5, -0.9)],
            diameter_m: 0.2,
            position_uncertainty_m: 0.4,
            source: "DT-DICT".to_string(),
        };
        assert!(utility.check().is_ok());
        assert!(close(utility.length_m(), 20.0));
    }

    #[test]
    fn single_point_utility_is_rejected() {
        let utility = KnownUtility {
            id: "AEP-12".to_string(),
            nature: "drinking water".to_string(),
            points: vec![Point3::origin()],
            diameter_m: 0.2,
            position_uncertainty_m: 0.4,
            source: "DT-DICT".to_string(),
        };
        assert!(utility.check().is_err());
    }

    #[test]
    fn street_polygon_has_right_area() {
        let zone = Polygon {
            vertices: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(20.0, 0.0, 0.0),
                Point3::new(20.0, 6.0, 0.0),
                Point3::new(0.0, 6.0, 0.0),
            ],
        };
        assert!(zone.check().is_ok());
        assert!(close(zone.area_m2(), 120.0));
    }

    #[test]
    fn two_point_polygon_is_rejected() {
        let zone = Polygon {
            vertices: vec![Point3::origin(), Point3::new(1.0, 0.0, 0.0)],
        };
        assert!(zone.check().is_err());
        assert_eq!(zone.area_m2(), 0.0);
    }

    #[test]
    fn soil_class_must_have_ordered_bounds() {
        let zone = Polygon {
            vertices: vec![
                Point3::origin(),
                Point3::new(10.0, 0.0, 0.0),
                Point3::new(10.0, 10.0, 0.0),
            ],
        };
        let mut class = SoilClass {
            material: "urban_fill".to_string(),
            min_porosity: 0.25,
            max_porosity: 0.40,
            zone,
        };
        assert!(class.check().is_ok());
        class.min_porosity = 0.60;
        assert!(class.check().is_err());
    }

    #[test]
    fn map_without_source_is_rejected() {
        let mut site_map = cemetery_map();
        site_map.source = "  ".to_string();
        assert!(site_map.check().is_err());
    }

    #[test]
    fn confidence_outside_zero_one_is_rejected() {
        let mut site_map = cemetery_map();
        site_map.confidence_level = 1.3;
        assert!(site_map.check().is_err());
    }

    #[test]
    fn map_works_outside_france() {
        let site_map = PriorMap::empty("london-site", Frame::from_epsg(27700, 5701));
        assert!(site_map.check().is_ok());
    }
}
