use base::error::GprError;
use base::materials::MaterialTable;
use base::measurement::Measurement;
use inference::jumps::{explore_objects, JumpSettings};
use inference::objects_bench::{
    generate_objects_bench, true_scene, ObjectsBenchSettings, ObjectsCase,
};
use inference::score::{sign_test, PairedTest};
use scenes::measurements::{measure_a_lane, Lane};
use scenes::sampler::Sampler;

use crate::choice::{recommend, Candidate, ChoiceSettings, Context, Costs, NamedLane};
use crate::doubt::report;

pub fn remaining_candidates() -> Vec<Candidate> {
    vec![
        Candidate::Lane(NamedLane::RadarAmplitude),
        Candidate::Lane(NamedLane::CroqueMonsieur),
        Candidate::Lane(NamedLane::XRays),
        Candidate::Lane(NamedLane::Muons),
        Candidate::Borehole,
    ]
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecisionRun {
    pub index: usize,
    pub initial_doubt: f64,
    pub recommended: String,
    pub recommended_doubt: f64,
    pub recommended_cost: f64,
    pub at_random: String,
    pub random_doubt: f64,
    pub random_cost: f64,
}

impl DecisionRun {
    pub fn recommended_yield(&self) -> f64 {
        (self.initial_doubt - self.recommended_doubt) / self.recommended_cost.max(1e-9)
    }

    pub fn random_yield(&self) -> f64 {
        (self.initial_doubt - self.random_doubt) / self.random_cost.max(1e-9)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecisionSummary {
    pub experiments: Vec<DecisionRun>,
    pub test: PairedTest,
}

impl DecisionSummary {
    pub fn median_recommended_yield(&self) -> f64 {
        inference::score::median(
            &self
                .experiments
                .iter()
                .map(|run| run.recommended_yield())
                .collect::<Vec<_>>(),
        )
    }

    pub fn median_random_yield(&self) -> f64 {
        inference::score::median(
            &self
                .experiments
                .iter()
                .map(|run| run.random_yield())
                .collect::<Vec<_>>(),
        )
    }

    pub fn criterion_met(&self) -> bool {
        self.test.established_gain()
    }

    pub fn ratio(&self) -> String {
        let mut text = format!(
            "DECISION — following the recommendation versus measuring at random, {} scenes\n\n\
             scene | initial doubt | recommended         | doubt after | random              \
             | doubt after\n",
            self.experiments.len()
        );
        for run in &self.experiments {
            text.push_str(&format!(
                "{:>5} | {:>11.2} b | {:<19} | {:>9.2} b | {:<19} | {:>9.2} b\n",
                run.index,
                run.initial_doubt,
                run.recommended,
                run.recommended_doubt,
                run.at_random,
                run.random_doubt
            ));
        }
        text.push_str(&format!(
            "\nMedian yield (bits of doubt lifted per unit of cost):\n\
             \x20 recommended: {:.4}\n\
             \x20 random     : {:.4}\n\n\
             Paired sign test (negative = the recommendation wins):\n\
             \x20 {}\n\n\
             Phase 7 \"done when\" criterion: {}\n",
            self.median_recommended_yield(),
            self.median_random_yield(),
            self.test.conclusion(),
            if self.criterion_met() {
                "MET"
            } else {
                "NOT MET"
            }
        ));
        text
    }
}

fn deploy(
    settings: &ObjectsBenchSettings,
    case: &ObjectsCase,
    lane: Lane,
    seed: u64,
) -> Result<Option<Measurement>, GprError> {
    let scene = true_scene(
        settings,
        &case.truth,
        case.bedrock_gap_m,
        &format!("decision-{}", case.index),
    )?;
    let (measurement, _) = measure_a_lane(&scene, &settings.measurements, seed, lane)?;
    Ok(measurement)
}

fn doubt_with(
    settings: &ObjectsBenchSettings,
    measurements: &[&Measurement],
    seed: u64,
    iterations: usize,
) -> Result<f64, GprError> {
    let chain = explore_objects(
        &settings.model()?,
        &settings.prior(),
        measurements,
        &JumpSettings {
            iterations,
            burn_in: iterations / 4,
            ..JumpSettings::de_reference(seed)
        },
    )?;
    Ok(report(
        &chain,
        settings.template.length_m,
        settings.prior().margin_m,
    )?
    .doubt_bits())
}

pub fn test_recommendation(
    table: MaterialTable,
    master_seed: u64,
    scenes: usize,
    iterations: usize,
    candidates: &[Candidate],
) -> Result<DecisionSummary, GprError> {
    if candidates.is_empty() {
        return Err(GprError::MalformedFile(
            "without a candidate, there is nothing to recommend".to_string(),
        ));
    }
    let settings = ObjectsBenchSettings::de_reference(scenes, master_seed, table);
    let bench = generate_objects_bench(&settings)?;
    let model = settings.model()?;
    let prior = settings.prior();
    let costs = Costs::de_reference();
    let mut experiments = Vec::with_capacity(bench.len());

    for case in &bench {
        let Some(radar) = case.measurements.radar_reflection.clone() else {
            continue;
        };
        let departure: Vec<&Measurement> = vec![&radar];
        let chain = explore_objects(
            &model,
            &prior,
            &departure,
            &JumpSettings {
                iterations,
                burn_in: iterations / 4,
                ..JumpSettings::de_reference(master_seed ^ case.seed)
            },
        )?;
        let context = Context {
            model: &model,
            prior: &prior,
            measurement_settings: &settings.measurements,
            already: departure.clone(),
            chain: &chain,
            length_m: settings.template.length_m,
            margin_m: prior.margin_m,
        };
        let initial_doubt = context.doubt_bits()?;
        let ranking = recommend(
            &context,
            candidates,
            &costs,
            &ChoiceSettings {
                draws: 2,
                iterations: iterations / 2,
                seed: master_seed ^ case.seed,
            },
        )?;
        let best = ranking[0].candidate;

        let mut sampler = Sampler::from_seed(master_seed ^ case.seed ^ 0x4841_5341_5244);
        let picked = candidates[sampler.integer_between(0, candidates.len() - 1)];

        let mut doubts = Vec::with_capacity(2);
        for candidate in [best, picked] {
            let doubt = match candidate {
                Candidate::Borehole => {
                    let ratio = report(&chain, settings.template.length_m, prior.margin_m)?;
                    initial_doubt
                        - ratio
                            .most_doubtful_zone()
                            .map(|zone| zone.doubt_bits())
                            .unwrap_or(0.0)
                }
                Candidate::Lane(lane) => match deploy(&settings, case, lane.lane(), case.seed)? {
                    Some(measurement) => {
                        let mut with = departure.clone();
                        with.push(&measurement);
                        doubt_with(&settings, &with, master_seed ^ case.seed, iterations)?
                    }
                    None => initial_doubt,
                },
            };
            doubts.push(doubt);
        }

        experiments.push(DecisionRun {
            index: case.index,
            initial_doubt,
            recommended: best.label().to_string(),
            recommended_doubt: doubts[0],
            recommended_cost: costs.of(best),
            at_random: picked.label().to_string(),
            random_doubt: doubts[1],
            random_cost: costs.of(picked),
        });
    }

    if experiments.is_empty() {
        return Err(GprError::MalformedFile(
            "no usable scene: nothing to compare".to_string(),
        ));
    }
    let random: Vec<f64> = experiments.iter().map(|run| -run.random_yield()).collect();
    let recommended: Vec<f64> = experiments
        .iter()
        .map(|run| -run.recommended_yield())
        .collect();
    let test = sign_test(&random, &recommended)?;
    Ok(DecisionSummary { experiments, test })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> MaterialTable {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    #[test]
    fn remaining_candidates_exclude_already_deployed_radar() {
        let remaining_ones = remaining_candidates();
        assert_eq!(remaining_ones.len(), 5);
        assert!(!remaining_ones.contains(&Candidate::Lane(NamedLane::RadarReflection)));
        assert!(remaining_ones.contains(&Candidate::Borehole));
    }

    #[test]
    fn yield_divides_by_cost() {
        let run = DecisionRun {
            index: 0,
            initial_doubt: 4.0,
            recommended: "amplitude radar".to_string(),
            recommended_doubt: 3.0,
            recommended_cost: 0.1,
            at_random: "muons".to_string(),
            random_doubt: 2.0,
            random_cost: 40.0,
        };
        assert!((run.recommended_yield() - 10.0).abs() < 1e-9);
        assert!((run.random_yield() - 0.05).abs() < 1e-9);
    }

    #[test]
    fn tiny_bench_runs_to_the_end() {
        let summary = test_recommendation(
            table(),
            2077,
            2,
            300,
            &[
                Candidate::Lane(NamedLane::RadarAmplitude),
                Candidate::Borehole,
            ],
        )
        .unwrap();
        assert!(!summary.experiments.is_empty());
        assert_eq!(summary.test.pairs, summary.experiments.len());
        for run in &summary.experiments {
            assert!(run.initial_doubt >= 0.0);
            assert!(run.recommended_cost > 0.0);
        }
        assert!(summary.ratio().contains("criterion"));
    }

    #[test]
    fn bench_without_candidate_is_rejected() {
        assert!(test_recommendation(table(), 2077, 1, 300, &[]).is_err());
    }
}
