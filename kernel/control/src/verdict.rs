use serde::{Deserialize, Serialize};

use crate::calibration::{radar_factor, Dispersion, Reliability};

pub const TOLERATED_GAP: f64 = 0.10;

pub const TOLERATED_FACTOR: (f64, f64) = (0.80, 1.25);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Level {
    V0,
    V1,
    V2,
    V3,
}

impl Level {
    pub fn label(&self) -> &'static str {
        match self {
            Level::V0 => "V0: hypothesis",
            Level::V1 => "V1: physically consistent",
            Level::V2 => "V2: blind-calibrated",
            Level::V3 => "V3: field-confirmed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Alarm {
    TooGood { factor: f64 },
    PoorlyExplained { factor: f64 },
    Uncalibrated { gap: f64 },
}

impl Alarm {
    pub fn conclusion(&self) -> String {
        match self {
            Alarm::TooGood { factor } => format!(
                "TOO GOOD: residuals are {factor:.2} times the declared noise. Either the \
                 error budget is overestimated, or the data come out of the model that \
                 inverts them."
            ),
            Alarm::PoorlyExplained { factor } => format!(
                "POORLY EXPLAINED: residuals are {factor:.2} times the declared noise. Something \
                 is missing from the model, or the error budget is underestimated."
            ),
            Alarm::Uncalibrated { gap } => format!(
                "UNCALIBRATED: the reliability curve departs by {:.0} points from the \
                 diagonal, beyond the {:.0} tolerated points. The stated probabilities are not \
                 worth what they say.",
                gap * 100.0,
                TOLERATED_GAP * 100.0
            ),
        }
    }
}

pub fn raise_alarms(dispersions: &[Dispersion], reliability: &Reliability) -> Vec<Alarm> {
    let mut alarms = Vec::new();
    let factor = radar_factor(dispersions);
    if factor.is_finite() {
        if factor < TOLERATED_FACTOR.0 {
            alarms.push(Alarm::TooGood { factor });
        } else if factor > TOLERATED_FACTOR.1 {
            alarms.push(Alarm::PoorlyExplained { factor });
        }
    }
    let gap = reliability.max_gap();
    if gap > TOLERATED_GAP {
        alarms.push(Alarm::Uncalibrated { gap });
    }
    alarms
}

pub fn assign_level(
    dispersions: &[Dispersion],
    reliability: &Reliability,
    checked_physics: bool,
    field_confirmed: bool,
) -> Level {
    if field_confirmed {
        return Level::V3;
    }
    if !checked_physics {
        return Level::V0;
    }
    if raise_alarms(dispersions, reliability).is_empty() {
        Level::V2
    } else {
        Level::V1
    }
}

pub fn verdict_report(
    dispersions: &[Dispersion],
    reliability: &Reliability,
    level: Level,
) -> String {
    let alarms = raise_alarms(dispersions, reliability);
    let mut text = format!("CONTROL VERDICT\n\n  assigned level: {}\n", level.label());
    if alarms.is_empty() {
        text.push_str("  no alarm.\n");
    } else {
        for alarm in &alarms {
            text.push_str(&format!("  {}\n", alarm.conclusion()));
        }
    }
    text.push_str(
        "\n  V3 stays out of reach: it requires an excavation or a field measurement, and \
         this project\n  has no hardware. No computation can grant it.\n",
    );
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::ReliabilityPoint;

    fn dispersion(factor: f64) -> Vec<Dispersion> {
        vec![Dispersion {
            sensor: "reflection ground-penetrating radar".to_string(),
            points: 1000,
            chi2_per_point: factor * factor,
        }]
    }

    fn reliability(gap: f64) -> Reliability {
        Reliability {
            scenes: 100,
            points: vec![ReliabilityPoint {
                level: 0.9,
                depth_coverage: 0.9 + gap,
                position_coverage: 0.9,
            }],
            pit_mean: 0.5,
            pit_std_dev: 0.289,
        }
    }

    #[test]
    fn calibrated_engine_reaches_v2_without_alarm() {
        let level = assign_level(&dispersion(1.0), &reliability(0.02), true, false);
        assert_eq!(level, Level::V2);
        assert!(raise_alarms(&dispersion(1.0), &reliability(0.02)).is_empty());
    }

    #[test]
    fn too_small_residuals_raise_too_good_alarm() {
        let alarms = raise_alarms(&dispersion(0.5), &reliability(0.02));
        assert!(matches!(alarms[0], Alarm::TooGood { .. }));
        assert!(alarms[0].conclusion().contains("TOO GOOD"));
        assert_eq!(
            assign_level(&dispersion(0.5), &reliability(0.02), true, false),
            Level::V1
        );
    }

    #[test]
    fn too_large_residuals_raise_poorly_explained_alarm() {
        let alarms = raise_alarms(&dispersion(3.0), &reliability(0.02));
        assert!(matches!(alarms[0], Alarm::PoorlyExplained { .. }));
    }

    #[test]
    fn too_distant_curve_raises_uncalibrated_alarm() {
        let alarms = raise_alarms(&dispersion(1.0), &reliability(0.40));
        assert!(matches!(alarms[0], Alarm::Uncalibrated { .. }));
        assert!(alarms[0].conclusion().contains("40 points"));
    }

    #[test]
    fn without_checked_physics_level_stays_v0() {
        assert_eq!(
            assign_level(&dispersion(1.0), &reliability(0.0), false, false),
            Level::V0
        );
    }

    #[test]
    fn v3_is_only_granted_in_the_field() {
        assert_eq!(
            assign_level(&dispersion(1.0), &reliability(0.0), true, false),
            Level::V2
        );
        assert_eq!(
            assign_level(&dispersion(9.0), &reliability(0.9), true, true),
            Level::V3
        );
        let text = verdict_report(&dispersion(1.0), &reliability(0.0), Level::V2);
        assert!(text.contains("V3 stays out of reach"));
    }

    #[test]
    fn levels_are_ordered() {
        assert!(Level::V0 < Level::V1);
        assert!(Level::V1 < Level::V2);
        assert!(Level::V2 < Level::V3);
    }
}
