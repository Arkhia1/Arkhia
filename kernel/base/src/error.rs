use thiserror::Error;

#[derive(Debug, Error)]
pub enum GprError {
    #[error("{name} = {value} is outside the expected domain ({expected})")]
    OutOfDomain {
        name: String,
        value: f64,
        expected: String,
    },

    #[error("input/output on \"{path}\": {source}")]
    InputOutput {
        path: String,
        source: std::io::Error,
    },

    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid TOML configuration: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("malformed file: {0}")]
    MalformedFile(String),

    #[error("unknown material: \"{0}\" (see configurations/materials/materials.toml)")]
    UnknownMaterial(String),

    #[error("contract version \"{read_back}\" while this kernel implements \"{expected_value}\"")]
    ContractVersion {
        read_back: String,
        expected_value: String,
    },

    #[error(
        "out of range: {attenuation_db:.0} dB over {distance_m:.2} m, budget {budget_db:.0} dB"
    )]
    OutOfRange {
        attenuation_db: f64,
        budget_db: f64,
        distance_m: f64,
    },

    #[error("a conductor blocks the path: \"{matter}\" at {distance_m:.2} m")]
    ConductorOnPath { matter: String, distance_m: f64 },

    #[error("exposure too long: {days:.1} days needed, maximum {max_days:.1} days")]
    ExposureTooLong { days: f64, max_days: f64 },

    #[error("shape {shape:?} incompatible with {values} values")]
    InconsistentShape { shape: Vec<usize>, values: usize },
}

impl GprError {
    pub fn out_of_domain(name: &str, value: f64, expected: &str) -> Self {
        GprError::OutOfDomain {
            name: name.to_string(),
            value,
            expected: expected.to_string(),
        }
    }

    pub fn input_output(path: &std::path::Path, source: std::io::Error) -> Self {
        GprError::InputOutput {
            path: path.display().to_string(),
            source,
        }
    }
}

pub fn check_fraction(name: &str, value: f64) -> Result<(), GprError> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(GprError::out_of_domain(name, value, "[0, 1]"))
    }
}

pub fn check_positive(name: &str, value: f64) -> Result<(), GprError> {
    if value >= 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(GprError::out_of_domain(name, value, "finite and >= 0"))
    }
}

pub fn check_strictly_positive(name: &str, value: f64) -> Result<(), GprError> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(GprError::out_of_domain(name, value, "finite and > 0"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_fraction_passes() {
        assert!(check_fraction("porosity", 0.0).is_ok());
        assert!(check_fraction("porosity", 0.5).is_ok());
        assert!(check_fraction("porosity", 1.0).is_ok());
    }

    #[test]
    fn out_of_bounds_fraction_is_rejected() {
        assert!(check_fraction("porosity", -0.01).is_err());
        assert!(check_fraction("porosity", 1.01).is_err());
        assert!(check_fraction("porosity", f64::NAN).is_err());
    }

    #[test]
    fn error_message_names_quantity_and_value() {
        let error_est = check_fraction("water_saturation", 1.5).unwrap_err();
        let text = error_est.to_string();
        assert!(text.contains("water_saturation"), "{text}");
        assert!(text.contains("1.5"), "{text}");
        assert!(text.contains("[0, 1]"), "{text}");
    }

    #[test]
    fn positive_rejects_negative_and_infinity() {
        assert!(check_positive("salinity", 0.0).is_ok());
        assert!(check_positive("salinity", 35.0).is_ok());
        assert!(check_positive("salinity", -1.0).is_err());
        assert!(check_positive("salinity", f64::INFINITY).is_err());
    }

    #[test]
    fn strictly_positive_rejects_zero() {
        assert!(check_strictly_positive("density", 1.0).is_ok());
        assert!(check_strictly_positive("density", 0.0).is_err());
    }
}
