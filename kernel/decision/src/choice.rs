use base::error::GprError;
use base::measurement::Measurement;
use inference::direct::FastModel;
use inference::jumps::{explore_objects, JumpSettings, ObjectsChain};
use inference::objects::{Prior, State};
use scenes::measurements::{measure_a_lane, Lane, MeasurementSettings};
use scenes::sampler::Sampler;
use serde::{Deserialize, Serialize};

use crate::doubt::{report, Report};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Candidate {
    Lane(NamedLane),
    Borehole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NamedLane {
    RadarReflection,
    RadarAmplitude,
    CroqueMonsieur,
    XRays,
    Muons,
}

impl NamedLane {
    pub fn lane(&self) -> Lane {
        match self {
            NamedLane::RadarReflection => Lane::RadarReflection,
            NamedLane::RadarAmplitude => Lane::RadarAmplitude,
            NamedLane::CroqueMonsieur => Lane::CroqueMonsieur,
            NamedLane::XRays => Lane::XRays,
            NamedLane::Muons => Lane::Muons,
        }
    }

    pub fn every() -> [NamedLane; 5] {
        [
            NamedLane::RadarReflection,
            NamedLane::RadarAmplitude,
            NamedLane::CroqueMonsieur,
            NamedLane::XRays,
            NamedLane::Muons,
        ]
    }
}

impl Candidate {
    pub fn label(&self) -> &'static str {
        match self {
            Candidate::Lane(lane) => lane.lane().label(),
            Candidate::Borehole => "borehole",
        }
    }

    pub fn all_of() -> Vec<Candidate> {
        let mut all_of: Vec<Candidate> = NamedLane::every()
            .into_iter()
            .map(Candidate::Lane)
            .collect();
        all_of.push(Candidate::Borehole);
        all_of
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Costs {
    pub radar_reflection: f64,
    pub radar_amplitude: f64,
    pub croque_monsieur: f64,
    pub xrays: f64,
    pub muons: f64,
    pub borehole: f64,
}

impl Costs {
    pub fn de_reference() -> Self {
        Costs {
            radar_reflection: 1.0,
            radar_amplitude: 0.1,
            croque_monsieur: 3.0,
            xrays: 20.0,
            muons: 40.0,
            borehole: 100.0,
        }
    }

    pub fn of(&self, candidate: Candidate) -> f64 {
        match candidate {
            Candidate::Lane(NamedLane::RadarReflection) => self.radar_reflection,
            Candidate::Lane(NamedLane::RadarAmplitude) => self.radar_amplitude,
            Candidate::Lane(NamedLane::CroqueMonsieur) => self.croque_monsieur,
            Candidate::Lane(NamedLane::XRays) => self.xrays,
            Candidate::Lane(NamedLane::Muons) => self.muons,
            Candidate::Borehole => self.borehole,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChoiceSettings {
    pub draws: usize,
    pub iterations: usize,
    pub seed: u64,
}

impl ChoiceSettings {
    pub fn de_reference(seed: u64) -> Self {
        ChoiceSettings {
            draws: 3,
            iterations: 1_500,
            seed,
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.draws == 0 || self.iterations < 100 {
            return Err(GprError::MalformedFile(
                "at least one draw and one hundred iterations are needed to estimate a gain"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recommendation {
    pub candidate: Candidate,
    pub gain_bits: f64,
    pub gain_gap_bits: f64,
    pub cost: f64,
}

impl Recommendation {
    pub fn ratio(&self) -> f64 {
        if self.cost <= 0.0 {
            return f64::INFINITY;
        }
        self.gain_bits / self.cost
    }

    pub fn established_gain(&self) -> bool {
        self.gain_bits > 2.0 * self.gain_gap_bits.max(1e-12)
    }
}

pub struct Context<'a> {
    pub model: &'a FastModel,
    pub prior: &'a Prior,
    pub measurement_settings: &'a MeasurementSettings,
    pub already: Vec<&'a Measurement>,
    pub chain: &'a ObjectsChain,
    pub length_m: f64,
    pub margin_m: f64,
}

impl Context<'_> {
    pub fn ratio(&self) -> Result<Report, GprError> {
        report(self.chain, self.length_m, self.margin_m)
    }

    pub fn doubt_bits(&self) -> Result<f64, GprError> {
        Ok(self.ratio()?.doubt_bits())
    }
}

fn candidate_gain(
    context: &Context,
    candidate: Candidate,
    settings: &ChoiceSettings,
) -> Result<(f64, f64), GprError> {
    let ratio = context.ratio()?;
    let doubt = ratio.doubt_bits();

    if candidate == Candidate::Borehole {
        let gain = ratio
            .most_doubtful_zone()
            .map(|zone| zone.doubt_bits())
            .unwrap_or(0.0);
        return Ok((gain, 0.0));
    }
    let Candidate::Lane(lane) = candidate else {
        return Ok((0.0, 0.0));
    };

    let mut sampler = Sampler::from_seed(settings.seed ^ 0x4341_4E44_4944_4154);
    let mut gains = Vec::with_capacity(settings.draws);
    for rank in 0..settings.draws {
        let index = sampler.integer_between(0, context.chain.samples.len() - 1);
        let assumed: State = context.chain.samples[index].clone();
        let scene = context.model.state_scene(&assumed)?;
        let seed = settings.seed ^ (rank as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let (simulated, _) =
            measure_a_lane(&scene, context.measurement_settings, seed, lane.lane())?;
        let Some(simulated) = simulated else {
            gains.push(0.0);
            continue;
        };
        let mut measurements = context.already.clone();
        measurements.push(&simulated);
        let chain = explore_objects(
            context.model,
            context.prior,
            &measurements,
            &JumpSettings {
                iterations: settings.iterations,
                burn_in: settings.iterations / 4,
                seed,
                ..JumpSettings::de_reference(seed)
            },
        )?;
        let after = report(&chain, context.length_m, context.margin_m)?.doubt_bits();
        gains.push(doubt - after);
    }

    let average = gains.iter().sum::<f64>() / gains.len() as f64;
    let variance = if gains.len() < 2 {
        0.0
    } else {
        gains
            .iter()
            .map(|gain| (gain - average).powi(2))
            .sum::<f64>()
            / (gains.len() - 1) as f64
    };
    Ok((average, (variance / gains.len() as f64).sqrt()))
}

pub fn recommend(
    context: &Context,
    candidates: &[Candidate],
    costs: &Costs,
    settings: &ChoiceSettings,
) -> Result<Vec<Recommendation>, GprError> {
    settings.check()?;
    let mut recommendations = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let (gain_bits, gain_gap_bits) = candidate_gain(context, *candidate, settings)?;
        recommendations.push(Recommendation {
            candidate: *candidate,
            gain_bits,
            gain_gap_bits,
            cost: costs.of(*candidate),
        });
    }
    recommendations.sort_by(|one, two| two.ratio().total_cmp(&one.ratio()));
    Ok(recommendations)
}

pub fn recommendations_report(recommendations: &[Recommendation]) -> String {
    let mut text = String::from(
        "NEXT MEASUREMENT — information gain divided by cost\n\n\
         candidate           | gain (bits) | std dev | cost | gain / cost | established\n",
    );
    for recommendation in recommendations {
        text.push_str(&format!(
            "{:<19} | {:>11.3} | {:>5.3} | {:>4.1} | {:>11.4} | {}\n",
            recommendation.candidate.label(),
            recommendation.gain_bits,
            recommendation.gain_gap_bits,
            recommendation.cost,
            recommendation.ratio(),
            if recommendation.established_gain() {
                "yes"
            } else {
                "no"
            }
        ));
    }
    text.push_str(
        "\n\"established\" means the gain exceeds twice its standard deviation. A gain that is \
         not established\nis an estimate too noisy to decide on: more draws are needed.\n\
         Costs are DECLARED, not measured: to be replaced by those of the site.\n",
    );
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn costs_rank_sensors_in_right_order() {
        let costs = Costs::de_reference();
        assert!(costs.of(Candidate::Lane(NamedLane::RadarAmplitude)) < costs.radar_reflection);
        assert!(costs.radar_reflection < costs.croque_monsieur);
        assert!(costs.croque_monsieur < costs.xrays);
        assert!(costs.xrays < costs.muons);
        assert!(costs.muons < costs.borehole);
        assert_eq!(Candidate::all_of().len(), 6);
    }

    #[test]
    fn gain_within_noise_is_not_established() {
        let weak = Recommendation {
            candidate: Candidate::Borehole,
            gain_bits: 0.10,
            gain_gap_bits: 0.20,
            cost: 100.0,
        };
        assert!(!weak.established_gain());
        let net = Recommendation {
            candidate: Candidate::Lane(NamedLane::RadarReflection),
            gain_bits: 1.0,
            gain_gap_bits: 0.05,
            cost: 1.0,
        };
        assert!(net.established_gain());
        assert!(net.ratio() > weak.ratio());
    }

    #[test]
    fn absurd_settings_are_rejected() {
        assert!(ChoiceSettings {
            draws: 0,
            ..ChoiceSettings::de_reference(1)
        }
        .check()
        .is_err());
        assert!(ChoiceSettings {
            iterations: 10,
            ..ChoiceSettings::de_reference(1)
        }
        .check()
        .is_err());
    }

    #[test]
    fn report_says_what_is_declared() {
        let text = recommendations_report(&[Recommendation {
            candidate: Candidate::Borehole,
            gain_bits: 0.5,
            gain_gap_bits: 0.1,
            cost: 100.0,
        }]);
        assert!(text.contains("DECLARED"));
        assert!(text.contains("borehole"));
    }
}
