use serde::{Deserialize, Serialize};

use crate::error::GprError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Origin {
    Measurement,
    Reconstruction,
    Simulation,
}

impl Origin {
    pub fn note(&self) -> &'static str {
        match self {
            Origin::Measurement => "measurement",
            Origin::Reconstruction => "reconstruction (computed, not measured)",
            Origin::Simulation => "simulation (no measurement)",
        }
    }

    pub fn is_a_measurement(&self) -> bool {
        matches!(self, Origin::Measurement)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VerificationLevel {
    V0Hypothesis,
    V1PhysicallyConsistent,
    V2BlindCalibrated,
    V3FieldConfirmed,
}

impl VerificationLevel {
    pub fn code(&self) -> &'static str {
        match self {
            VerificationLevel::V0Hypothesis => "V0",
            VerificationLevel::V1PhysicallyConsistent => "V1",
            VerificationLevel::V2BlindCalibrated => "V2",
            VerificationLevel::V3FieldConfirmed => "V3",
        }
    }

    pub fn explanation(&self) -> &'static str {
        match self {
            VerificationLevel::V0Hypothesis => "hypothesis: plausible, not checked",
            VerificationLevel::V1PhysicallyConsistent => {
                "consistent with physics and with a second implementation"
            }
            VerificationLevel::V2BlindCalibrated => "blind-calibrated on hidden truth",
            VerificationLevel::V3FieldConfirmed => "confirmed in the field",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataOutput {
    pub timestamp: String,
    pub destination: String,
    pub level: String,
    pub content: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Traceability {
    pub core_version: String,
    pub contract_version: String,
    pub seeds: Vec<u64>,
    pub origin: Origin,
    pub level: VerificationLevel,
    pub checked_perimeter: String,
    pub timestamp: String,
    #[serde(default)]
    pub data_outputs: Vec<DataOutput>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl Traceability {
    pub fn manual_entry(perimeter: &str) -> Self {
        Traceability {
            core_version: env!("CARGO_PKG_VERSION").to_string(),
            contract_version: crate::CONTRACT_VERSION.to_string(),
            seeds: Vec::new(),
            origin: Origin::Simulation,
            level: VerificationLevel::V0Hypothesis,
            checked_perimeter: perimeter.to_string(),
            timestamp: "1970-01-01T00:00:00Z".to_string(),
            data_outputs: Vec::new(),
            warnings: Vec::new(),
        }
    }

    pub fn from_measurement(perimeter: &str) -> Self {
        Traceability {
            origin: Origin::Measurement,
            level: VerificationLevel::V1PhysicallyConsistent,
            ..Traceability::manual_entry(perimeter)
        }
    }

    pub fn with_timestamp(mut self, timestamp: &str) -> Self {
        self.timestamp = timestamp.to_string();
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seeds.push(seed);
        self
    }

    pub fn with_warning(mut self, text: &str) -> Self {
        self.warnings.push(text.to_string());
        self
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.checked_perimeter.trim().is_empty() {
            return Err(GprError::MalformedFile(
                "empty checked_perimeter: saying what was checked is mandatory".to_string(),
            ));
        }
        if self.contract_version != crate::CONTRACT_VERSION {
            return Err(GprError::ContractVersion {
                read_back: self.contract_version.clone(),
                expected_value: crate::CONTRACT_VERSION.to_string(),
            });
        }
        if self.level >= VerificationLevel::V2BlindCalibrated && self.origin == Origin::Simulation {
            return Err(GprError::MalformedFile(
                "a V2 or V3 level cannot come from a simulation alone".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reconstruction_is_not_a_measurement() {
        assert!(Origin::Measurement.is_a_measurement());
        assert!(!Origin::Reconstruction.is_a_measurement());
        assert!(!Origin::Simulation.is_a_measurement());
    }

    #[test]
    fn origin_note_is_explicit_for_a_reader() {
        assert!(Origin::Reconstruction.note().contains("not measured"));
        assert!(Origin::Simulation.note().contains("no measurement"));
    }

    #[test]
    fn levels_are_ordered() {
        assert!(VerificationLevel::V0Hypothesis < VerificationLevel::V1PhysicallyConsistent);
        assert!(VerificationLevel::V1PhysicallyConsistent < VerificationLevel::V2BlindCalibrated);
        assert!(VerificationLevel::V2BlindCalibrated < VerificationLevel::V3FieldConfirmed);
    }

    #[test]
    fn each_level_has_its_code_and_explanation() {
        for level in [
            VerificationLevel::V0Hypothesis,
            VerificationLevel::V1PhysicallyConsistent,
            VerificationLevel::V2BlindCalibrated,
            VerificationLevel::V3FieldConfirmed,
        ] {
            assert_eq!(level.code().len(), 2);
            assert!(!level.explanation().is_empty());
        }
    }

    #[test]
    fn hand_entered_traceability_is_a_hypothesis() {
        let traceability = Traceability::manual_entry("hand-written example scene");
        assert_eq!(traceability.level, VerificationLevel::V0Hypothesis);
        assert_eq!(traceability.origin, Origin::Simulation);
        assert!(traceability.check().is_ok());
    }

    #[test]
    fn empty_perimeter_is_rejected() {
        let traceability = Traceability::manual_entry("   ");
        assert!(traceability.check().is_err());
    }

    #[test]
    fn foreign_contract_version_is_rejected() {
        let mut traceability = Traceability::manual_entry("test");
        traceability.contract_version = "0.9".to_string();
        let error_est = traceability.check().unwrap_err();
        assert!(error_est.to_string().contains("0.9"));
    }

    #[test]
    fn high_level_on_simulation_is_rejected() {
        let mut traceability = Traceability::manual_entry("test");
        traceability.level = VerificationLevel::V2BlindCalibrated;
        assert!(traceability.check().is_err());
    }

    #[test]
    fn measurement_can_reach_level_one() {
        let traceability = Traceability::from_measurement("radar trace read from a GSSI file");
        assert_eq!(traceability.origin, Origin::Measurement);
        assert_eq!(
            traceability.level,
            VerificationLevel::V1PhysicallyConsistent
        );
        assert!(traceability.check().is_ok());
    }

    #[test]
    fn seeds_and_warnings_stack() {
        let traceability = Traceability::manual_entry("test")
            .with_seed(2077)
            .with_seed(42)
            .with_warning("virtual scene, no real measurement")
            .with_timestamp("2026-10-19T12:00:00Z");
        assert_eq!(traceability.seeds, vec![2077, 42]);
        assert_eq!(traceability.warnings.len(), 1);
        assert_eq!(traceability.timestamp, "2026-10-19T12:00:00Z");
    }

    #[test]
    fn data_output_is_logged() {
        let mut traceability = Traceability::manual_entry("test");
        traceability.data_outputs.push(DataOutput {
            timestamp: "2026-10-19T12:00:00Z".to_string(),
            destination: "Claude API".to_string(),
            level: "summaries".to_string(),
            content: "summary of 3 objects, relative coordinates".to_string(),
            bytes: 1024,
        });
        assert_eq!(traceability.data_outputs.len(), 1);
        assert!(traceability.check().is_ok());
    }
}
