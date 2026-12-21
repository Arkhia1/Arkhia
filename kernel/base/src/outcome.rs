use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{check_fraction, GprError};
use crate::scene::ArrayKey;
use crate::traceability::{Origin, Traceability, VerificationLevel};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectProbabilities {
    pub object_id: String,
    pub per_type: BTreeMap<String, f64>,
}

impl ObjectProbabilities {
    pub fn check(&self) -> Result<(), GprError> {
        if self.per_type.is_empty() {
            return Err(GprError::MalformedFile(format!(
                "object \"{}\" has no probability",
                self.object_id
            )));
        }
        let mut sum = 0.0;
        for (object_type, probability) in &self.per_type {
            check_fraction(&format!("P({object_type})"), *probability)?;
            sum += probability;
        }
        if (sum - 1.0).abs() > 1e-6 {
            return Err(GprError::out_of_domain(
                "sum of the probabilities",
                sum,
                "equal to 1 within 1e-6",
            ));
        }
        Ok(())
    }

    pub fn most_likely(&self) -> Option<(&String, f64)> {
        self.per_type
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(name, probability)| (name, *probability))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneProbability {
    pub zone_id: String,
    pub probability: f64,
    pub credible_low: f64,
    pub credible_high: f64,
}

impl ZoneProbability {
    pub fn check(&self) -> Result<(), GprError> {
        check_fraction("probability", self.probability)?;
        check_fraction("credible_low", self.credible_low)?;
        check_fraction("credible_high", self.credible_high)?;
        let brackets = (self.credible_low..=self.credible_high).contains(&self.probability);
        if !brackets {
            return Err(GprError::out_of_domain(
                "probability",
                self.probability,
                "within its credible interval",
            ));
        }
        Ok(())
    }

    pub fn width(&self) -> f64 {
        self.credible_high - self.credible_low
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagnostics {
    pub samples: usize,
    pub convergence: Option<f64>,
    pub log_evidence: Option<f64>,
    pub unexplained_share: Option<f64>,
}

impl Diagnostics {
    pub fn empties() -> Self {
        Diagnostics {
            samples: 0,
            convergence: None,
            log_evidence: None,
            unexplained_share: None,
        }
    }

    pub fn are_empty(&self) -> bool {
        self.samples == 0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub id: String,
    pub contract_version: String,
    pub scene_id: String,
    pub measured_ids: Vec<String>,
    #[serde(default)]
    pub samples: Option<ArrayKey>,
    #[serde(default)]
    pub reconstructed_volume: Option<ArrayKey>,
    #[serde(default)]
    pub probabilities_per_object: Vec<ObjectProbabilities>,
    #[serde(default)]
    pub probabilities_per_zone: Vec<ZoneProbability>,
    #[serde(default)]
    pub residual: Option<ArrayKey>,
    pub diagnostics: Diagnostics,
    #[serde(default)]
    pub agent_log: Vec<String>,
    pub traceability: Traceability,
}

impl Outcome {
    pub fn empty(id: &str, scene_id: &str) -> Self {
        Outcome {
            id: id.to_string(),
            contract_version: crate::CONTRACT_VERSION.to_string(),
            scene_id: scene_id.to_string(),
            measured_ids: Vec::new(),
            samples: None,
            reconstructed_volume: None,
            probabilities_per_object: Vec::new(),
            probabilities_per_zone: Vec::new(),
            residual: None,
            diagnostics: Diagnostics::empties(),
            agent_log: Vec::new(),
            traceability: Traceability::manual_entry("no computation: structure only"),
        }
    }

    pub fn announced_probabilities(&self) -> bool {
        !self.probabilities_per_object.is_empty() || !self.probabilities_per_zone.is_empty()
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.contract_version != crate::CONTRACT_VERSION {
            return Err(GprError::ContractVersion {
                read_back: self.contract_version.clone(),
                expected_value: crate::CONTRACT_VERSION.to_string(),
            });
        }
        for object in &self.probabilities_per_object {
            object.check()?;
        }
        for zone in &self.probabilities_per_zone {
            zone.check()?;
        }
        self.traceability.check()?;

        if self.announced_probabilities() {
            if self.traceability.origin != Origin::Reconstruction {
                return Err(GprError::MalformedFile(
                    "probabilities are stated without being marked as reconstructed: \
                     no probability without computation"
                        .to_string(),
                ));
            }
            if self.diagnostics.are_empty() {
                return Err(GprError::MalformedFile(
                    "probabilities are stated while no sample was drawn".to_string(),
                ));
            }
            if self.traceability.level < VerificationLevel::V1PhysicallyConsistent {
                return Err(GprError::MalformedFile(
                    "level V0 probabilities must not be published".to_string(),
                ));
            }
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

    fn pit_probabilities() -> ObjectProbabilities {
        let mut per_type = BTreeMap::new();
        per_type.insert("pit".to_string(), 0.7);
        per_type.insert("buried utility".to_string(), 0.2);
        per_type.insert("unknown".to_string(), 0.1);
        ObjectProbabilities {
            object_id: "anomaly-01".to_string(),
            per_type,
        }
    }

    fn computed_outcome() -> Outcome {
        let mut outcome = Outcome::empty("test", "test-street");
        outcome.probabilities_per_object.push(pit_probabilities());
        outcome.diagnostics = Diagnostics {
            samples: 4000,
            convergence: Some(1.01),
            log_evidence: Some(-1234.5),
            unexplained_share: Some(0.08),
        };
        outcome.traceability.origin = Origin::Reconstruction;
        outcome.traceability.level = VerificationLevel::V1PhysicallyConsistent;
        outcome.traceability.checked_perimeter =
            "virtual scene, radar + croque-monsieur fusion".to_string();
        outcome
    }

    #[test]
    fn empty_outcome_is_valid_and_states_nothing() {
        let outcome = Outcome::empty("test", "test-street");
        assert!(outcome.check().is_ok());
        assert!(!outcome.announced_probabilities());
        assert!(outcome.diagnostics.are_empty());
    }

    #[test]
    fn computed_probabilities_pass_verification() {
        assert!(computed_outcome().check().is_ok());
    }

    #[test]
    fn probabilities_without_computation_are_rejected() {
        let mut outcome = Outcome::empty("test", "test-street");
        outcome.probabilities_per_object.push(pit_probabilities());
        let error_est = outcome.check().unwrap_err();
        assert!(
            error_est
                .to_string()
                .contains("no probability without computation"),
            "{error_est}"
        );
    }

    #[test]
    fn probabilities_without_samples_are_rejected() {
        let mut outcome = computed_outcome();
        outcome.diagnostics.samples = 0;
        assert!(outcome.check().is_err());
    }

    #[test]
    fn level_v0_probabilities_are_not_publishable() {
        let mut outcome = computed_outcome();
        outcome.traceability.level = VerificationLevel::V0Hypothesis;
        assert!(outcome.check().is_err());
    }

    #[test]
    fn probabilities_not_summing_to_one_are_rejected() {
        let mut outcome = computed_outcome();
        outcome.probabilities_per_object[0]
            .per_type
            .insert("pit".to_string(), 0.9);
        assert!(outcome.check().is_err());
    }

    #[test]
    fn most_likely_type_is_read() {
        let (name, probability) = {
            let probabilities = pit_probabilities();
            let (name, value) = probabilities.most_likely().unwrap();
            (name.clone(), value)
        };
        assert_eq!(name, "pit");
        assert!(close(probability, 0.7));
    }

    #[test]
    fn object_without_any_probability_is_rejected() {
        let probabilities = ObjectProbabilities {
            object_id: "empty".to_string(),
            per_type: BTreeMap::new(),
        };
        assert!(probabilities.check().is_err());
    }

    #[test]
    fn zone_carries_its_probability_and_uncertainty() {
        let zone = ZoneProbability {
            zone_id: "north-sector".to_string(),
            probability: 0.7,
            credible_low: 0.55,
            credible_high: 0.82,
        };
        assert!(zone.check().is_ok());
        assert!(close(zone.width(), 0.27));
    }

    #[test]
    fn probability_outside_its_interval_is_rejected() {
        let zone = ZoneProbability {
            zone_id: "north-sector".to_string(),
            probability: 0.9,
            credible_low: 0.55,
            credible_high: 0.82,
        };
        assert!(zone.check().is_err());
    }

    #[test]
    fn interval_outside_zero_one_is_rejected() {
        let zone = ZoneProbability {
            zone_id: "north-sector".to_string(),
            probability: 0.7,
            credible_low: -0.1,
            credible_high: 1.2,
        };
        assert!(zone.check().is_err());
    }

    #[test]
    fn agent_log_fills_up() {
        let mut outcome = computed_outcome();
        outcome
            .agent_log
            .push("choose_sensors: 400 MHz radar then croque-monsieur".to_string());
        outcome
            .agent_log
            .push("recommend_next_measurement: muons, expected gain 0.8 bit".to_string());
        assert_eq!(outcome.agent_log.len(), 2);
        assert!(outcome.check().is_ok());
    }
}
