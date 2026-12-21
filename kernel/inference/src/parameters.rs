use base::error::GprError;
use serde::{Deserialize, Serialize};

pub const HOW_MANY: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Parameters {
    pub x_m: f64,
    pub depth_m: f64,
    pub porosity: f64,
    pub asphalt_thickness_m: f64,
    #[serde(default)]
    pub reflection_common_share: f64,
    #[serde(default)]
    pub transmission_common_share: f64,
    #[serde(default)]
    pub bedrock_depth_m: f64,
}

impl Parameters {
    pub fn new(x_m: f64, depth_m: f64, porosity: f64, asphalt_thickness_m: f64) -> Self {
        Parameters {
            x_m,
            depth_m,
            porosity,
            asphalt_thickness_m,
            reflection_common_share: 0.0,
            transmission_common_share: 0.0,
            bedrock_depth_m: 0.0,
        }
    }

    pub fn with_bedrock(self, bedrock_depth_m: f64) -> Self {
        Parameters {
            bedrock_depth_m,
            ..self
        }
    }

    pub fn with_common_shares(self, reflection: f64, transmission: f64) -> Self {
        Parameters {
            reflection_common_share: reflection,
            transmission_common_share: transmission,
            ..self
        }
    }

    pub fn components(&self) -> [f64; HOW_MANY] {
        [
            self.x_m,
            self.depth_m,
            self.porosity,
            self.asphalt_thickness_m,
            self.reflection_common_share,
            self.transmission_common_share,
            self.bedrock_depth_m,
        ]
    }

    pub fn from_components(components: [f64; HOW_MANY]) -> Self {
        Parameters {
            x_m: components[0],
            depth_m: components[1],
            porosity: components[2],
            asphalt_thickness_m: components[3],
            reflection_common_share: components[4],
            transmission_common_share: components[5],
            bedrock_depth_m: components[6],
        }
    }

    pub fn component_name(rank: usize) -> &'static str {
        match rank {
            0 => "position",
            1 => "depth",
            2 => "porosity",
            3 => "asphalt thickness",
            4 => "common share of the reflection radar",
            5 => "common share of the croque-monsieur",
            _ => "bedrock depth",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub low: Parameters,
    pub high: Parameters,
}

impl Bounds {
    pub fn de_reference() -> Self {
        Bounds {
            low: Parameters::new(1.0, 0.40, 0.15, 0.06).with_bedrock(2.30),
            high: Parameters::new(19.0, 2.50, 0.55, 0.20)
                .with_common_shares(1.0, 1.0)
                .with_bedrock(2.90),
        }
    }

    pub fn contains(&self, point: &Parameters) -> bool {
        let (low, high, value) = (
            self.low.components(),
            self.high.components(),
            point.components(),
        );
        (0..HOW_MANY).all(|rank| value[rank] >= low[rank] && value[rank] <= high[rank])
    }

    pub fn center(&self) -> Parameters {
        let (low, high) = (self.low.components(), self.high.components());
        let mut center = [0.0; HOW_MANY];
        for rank in 0..HOW_MANY {
            center[rank] = 0.5 * (low[rank] + high[rank]);
        }
        Parameters::from_components(center)
    }

    pub fn span(&self) -> [f64; HOW_MANY] {
        let (low, high) = (self.low.components(), self.high.components());
        let mut span = [0.0; HOW_MANY];
        for rank in 0..HOW_MANY {
            span[rank] = high[rank] - low[rank];
        }
        span
    }

    pub fn check(&self) -> Result<(), GprError> {
        for rank in 0..HOW_MANY {
            let (low, high) = (self.low.components()[rank], self.high.components()[rank]);
            if high < low {
                return Err(GprError::OutOfDomain {
                    name: Parameters::component_name(rank).to_string(),
                    value: high,
                    expected: format!("a high bound at least equal to {low}"),
                });
            }
        }
        base::error::check_fraction("low porosity", self.low.porosity)?;
        base::error::check_strictly_positive("low bedrock depth", self.low.bedrock_depth_m)?;
        for (name, value) in [
            ("low common share", self.low.reflection_common_share),
            ("low common share", self.low.transmission_common_share),
            ("high common share", self.high.reflection_common_share),
            ("high common share", self.high.transmission_common_share),
        ] {
            base::error::check_fraction(name, value)?;
        }
        base::error::check_fraction("high porosity", self.high.porosity)?;
        base::error::check_strictly_positive(
            "low asphalt thickness",
            self.low.asphalt_thickness_m,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_bounds_are_valid() {
        let bounds = Bounds::de_reference();
        assert!(bounds.check().is_ok());
        assert!(bounds.contains(&bounds.center()));
    }

    #[test]
    fn point_outside_bounds_is_seen_as_such() {
        let bounds = Bounds::de_reference();
        assert!(!bounds.contains(&Parameters::new(0.0, 1.0, 0.3, 0.12)));
        assert!(!bounds.contains(&Parameters::new(10.0, 9.0, 0.3, 0.12)));
        assert!(!bounds.contains(&Parameters::new(10.0, 1.0, 0.9, 0.12)));
        assert!(!bounds.contains(&Parameters::new(10.0, 1.0, 0.3, 0.50)));
    }

    #[test]
    fn components_round_trip() {
        let point = Parameters::new(7.0, 1.2, 0.33, 0.11).with_common_shares(0.2, 0.05);
        assert_eq!(Parameters::from_components(point.components()), point);
        assert_eq!(point.components().len(), HOW_MANY);
    }

    #[test]
    fn reversed_bounds_are_rejected() {
        let bounds = Bounds {
            low: Parameters::new(10.0, 1.0, 0.3, 0.10),
            high: Parameters::new(2.0, 2.0, 0.4, 0.15).with_common_shares(1.0, 1.0),
        };
        assert!(bounds.check().is_err());
    }

    #[test]
    fn zero_thickness_asphalt_is_rejected() {
        let bounds = Bounds {
            low: Parameters::new(1.0, 0.4, 0.15, 0.0),
            ..Bounds::de_reference()
        };
        assert!(bounds.check().is_err());
    }
}
