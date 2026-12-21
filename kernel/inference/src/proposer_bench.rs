use base::error::GprError;
use base::materials::MaterialTable;
use base::measurement::Measurement;

use crate::jumps::{explore_objects, JumpSettings};
use crate::objects_bench::{generate_objects_bench, ObjectsBenchSettings};
use crate::proposer::Proposer;
use crate::reading::{read, Thresholds};
use crate::score::{median, sign_test, PairedTest};

#[derive(Debug, Clone, PartialEq)]
pub struct ProposerRun {
    pub index: usize,
    pub true_count: usize,
    pub count_without: usize,
    pub count_with: usize,
    pub reached_without: Option<usize>,
    pub reached_with: Option<usize>,
    pub births_without: f64,
    pub births_with: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProposerSummary {
    pub experiments: Vec<ProposerRun>,
    pub iterations: usize,
    pub test: PairedTest,
}

impl ProposerSummary {
    fn reached(&self, value: Option<usize>) -> f64 {
        value.unwrap_or(self.iterations) as f64
    }

    pub fn median_reached_without(&self) -> f64 {
        median(
            &self
                .experiments
                .iter()
                .map(|run| self.reached(run.reached_without))
                .collect::<Vec<_>>(),
        )
    }

    pub fn median_reached_with(&self) -> f64 {
        median(
            &self
                .experiments
                .iter()
                .map(|run| self.reached(run.reached_with))
                .collect::<Vec<_>>(),
        )
    }

    pub fn median_births(&self) -> (f64, f64) {
        (
            median(
                &self
                    .experiments
                    .iter()
                    .map(|run| run.births_without)
                    .collect::<Vec<_>>(),
            ),
            median(
                &self
                    .experiments
                    .iter()
                    .map(|run| run.births_with)
                    .collect::<Vec<_>>(),
            ),
        )
    }

    pub fn same_answers(&self) -> usize {
        self.experiments
            .iter()
            .filter(|run| run.count_without == run.count_with)
            .count()
    }

    pub fn criterion_met(&self) -> bool {
        self.test.established_gain() && self.same_answers() == self.experiments.len()
    }

    pub fn ratio(&self) -> String {
        let (without, with) = self.median_births();
        let mut text = format!(
            "GUIDED PROPOSER — {} scenes, {} iterations per chain\n\n\
             scene | true K | K without | K with | reach without | reach with\n",
            self.experiments.len(),
            self.iterations
        );
        for run in &self.experiments {
            let say = |value: Option<usize>| match value {
                Some(iteration) => format!("{iteration}"),
                None => "never".to_string(),
            };
            text.push_str(&format!(
                "{:>5} | {:>6} | {:>6} | {:>6} | {:>13} | {:>13}\n",
                run.index,
                run.true_count,
                run.count_without,
                run.count_with,
                say(run.reached_without),
                say(run.reached_with)
            ));
        }
        text.push_str(&format!(
            "\nFirst reach of the right count (median, smaller is better):\n\
             \x20 without proposer: {:.0} iterations\n\
             \x20 with proposer   : {:.0} iterations\n\n\
             Birth acceptance (median): {:.2} % without, {:.2} % with\n\n\
             Same answers on both sides: {} out of {}\n\n\
             Paired sign test on the reach (negative = the proposer wins):\n\
             \x20 {}\n\n\
             Phase 8 \"done when\" criterion: {}\n",
            self.median_reached_without(),
            self.median_reached_with(),
            without * 100.0,
            with * 100.0,
            self.same_answers(),
            self.experiments.len(),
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

pub fn compare_proposers(
    table: MaterialTable,
    master_seed: u64,
    scenes: usize,
    iterations: usize,
) -> Result<ProposerSummary, GprError> {
    let settings = ObjectsBenchSettings::de_reference(scenes, master_seed, table);
    let bench = generate_objects_bench(&settings)?;
    let model = settings.model()?;
    let prior = settings.prior();
    let thresholds = Thresholds::de_reference();
    let mut experiments = Vec::with_capacity(bench.len());

    for case in &bench {
        let measurements: Vec<&Measurement> = case.useful_measurements();
        if measurements.is_empty() {
            continue;
        }
        let seed = master_seed ^ case.seed;
        let mut outcomes = Vec::with_capacity(2);
        for proposer in [Proposer::off(), Proposer::de_reference()] {
            let chain = explore_objects(
                &model,
                &prior,
                &measurements,
                &JumpSettings {
                    iterations,
                    burn_in: iterations / 4,
                    proposer,
                    ..JumpSettings::de_reference(seed)
                },
            )?;
            let reading = read(&chain, &model, &measurements, &thresholds);
            outcomes.push((
                reading.kept_count,
                chain.reached(case.truth.count()),
                chain.rate("birth"),
            ));
        }
        experiments.push(ProposerRun {
            index: case.index,
            true_count: case.truth.count(),
            count_without: outcomes[0].0,
            count_with: outcomes[1].0,
            reached_without: outcomes[0].1,
            reached_with: outcomes[1].1,
            births_without: outcomes[0].2,
            births_with: outcomes[1].2,
        });
    }

    if experiments.is_empty() {
        return Err(GprError::MalformedFile(
            "no usable scene: nothing to compare".to_string(),
        ));
    }
    let budget = iterations as f64;
    let without: Vec<f64> = experiments
        .iter()
        .map(|run| run.reached_without.unwrap_or(iterations) as f64)
        .collect();
    let with: Vec<f64> = experiments
        .iter()
        .map(|run| run.reached_with.unwrap_or(iterations) as f64)
        .collect();
    assert!(budget > 0.0);
    let test = sign_test(&without, &with)?;
    Ok(ProposerSummary {
        experiments,
        iterations,
        test,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    #[test]
    fn tiny_bench_compares_the_two_proposers() {
        let summary = compare_proposers(table(), 2077, 3, 600).unwrap();
        assert_eq!(summary.experiments.len(), 3);
        assert_eq!(summary.test.pairs, 3);
        for run in &summary.experiments {
            if let Some(reached) = run.reached_with {
                assert!(reached < 600);
            }
            assert!(run.births_with >= 0.0);
        }
        assert!(summary.ratio().contains("criterion"));
    }

    #[test]
    fn missed_reach_counts_as_whole_budget() {
        let summary = ProposerSummary {
            experiments: vec![ProposerRun {
                index: 0,
                true_count: 2,
                count_without: 1,
                count_with: 2,
                reached_without: None,
                reached_with: Some(120),
                births_without: 0.01,
                births_with: 0.20,
            }],
            iterations: 1000,
            test: sign_test(&[1000.0], &[120.0]).unwrap(),
        };
        assert_eq!(summary.median_reached_without(), 1000.0);
        assert_eq!(summary.median_reached_with(), 120.0);
        assert_eq!(summary.same_answers(), 0);
        assert!(!summary.criterion_met());
    }
}
