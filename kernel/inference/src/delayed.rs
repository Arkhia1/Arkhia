use std::collections::BTreeMap;

use base::error::GprError;
use base::materials::MaterialTable;
use base::measurement::{Data, Measurement};

use crate::direct::FastModel;
use crate::fusion::state_log_posterior;
use crate::jumps::{
    explore_a_density, explore_objects_from, explore_with_delayed_acceptance, JumpSettings,
    ObjectsChain,
};
use crate::objects::{Prior, State};
use crate::objects_bench::{generate_objects_bench, ObjectsBenchSettings};
use crate::score::{median, sign_test, PairedTest};

pub fn reduce(measurement: &Measurement, step: usize) -> Result<Measurement, GprError> {
    if step == 0 {
        return Err(GprError::MalformedFile(
            "a zero reduction step keeps nothing".to_string(),
        ));
    }
    let traces = measurement.data.trace_count();
    let kept_ones: Vec<usize> = (0..traces).step_by(step).collect();
    let values: Vec<f64> = kept_ones
        .iter()
        .filter_map(|index| measurement.data.trace(*index))
        .flatten()
        .copied()
        .collect();
    let poses = |list: &[base::frames::Exposure]| {
        if list.len() == traces {
            kept_ones.iter().map(|index| list[*index].clone()).collect()
        } else {
            list.to_vec()
        }
    };
    let reduced = Measurement {
        id: format!("{}-one-trace-out-of-{step}", measurement.id),
        transmitter_poses: poses(&measurement.transmitter_poses),
        receiver_poses: poses(&measurement.receiver_poses),
        data: Data::new(
            kept_ones.len(),
            measurement.data.sample_count(),
            &measurement.data.unit,
            values,
            measurement.data.origin,
        )?,
        ..measurement.clone()
    };
    reduced.check()?;
    Ok(reduced)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Approximation {
    pub measurements: Vec<Measurement>,
    pub step: usize,
}

impl Approximation {
    pub fn one_trace_on(measurements: &[&Measurement], step: usize) -> Result<Self, GprError> {
        Ok(Approximation {
            measurements: measurements
                .iter()
                .map(|measurement| reduce(measurement, step))
                .collect::<Result<_, _>>()?,
            step,
        })
    }

    pub fn log_density(&self, model: &FastModel, prior: &Prior, state: &State) -> f64 {
        let measurements: Vec<&Measurement> = self.measurements.iter().collect();
        state_log_posterior(model, prior, state, &measurements)
    }
}

pub fn total_variation(single: &BTreeMap<usize, f64>, other: &BTreeMap<usize, f64>) -> f64 {
    let numbers: std::collections::BTreeSet<usize> =
        single.keys().chain(other.keys()).copied().collect();
    0.5 * numbers
        .iter()
        .map(|count| (single.get(count).unwrap_or(&0.0) - other.get(count).unwrap_or(&0.0)).abs())
        .sum::<f64>()
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmulatorRun {
    pub index: usize,
    pub noise_gap: f64,
    pub delayed_gap: f64,
    pub alone_gap: f64,
    pub exact_evaluations: usize,
    pub delayed_evaluations: usize,
    pub approximate_calls: usize,
    pub profiles: (usize, usize),
    pub numbers: [usize; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmulatorSummary {
    pub experiments: Vec<EmulatorRun>,
    pub step: usize,
    pub iterations: usize,
    pub delayed_test: PairedTest,
    pub alone_test: PairedTest,
}

impl EmulatorSummary {
    fn median_of(&self, choose: impl Fn(&EmulatorRun) -> f64) -> f64 {
        median(&self.experiments.iter().map(choose).collect::<Vec<_>>())
    }

    pub fn saved_share(&self) -> f64 {
        let exact_values: usize = self.experiments.iter().map(|e| e.exact_evaluations).sum();
        let delayed_ones: usize = self.experiments.iter().map(|e| e.delayed_evaluations).sum();
        1.0 - delayed_ones as f64 / exact_values.max(1) as f64
    }

    pub fn saved_share_including_cost(&self) -> f64 {
        let exact_values: usize = self
            .experiments
            .iter()
            .map(|e| e.exact_evaluations + e.profiles.0)
            .sum();
        let cost: f64 = self
            .experiments
            .iter()
            .map(|e| {
                (e.delayed_evaluations + e.profiles.1) as f64
                    + e.approximate_calls as f64 / self.step as f64
            })
            .sum();
        1.0 - cost / exact_values.max(1) as f64
    }

    pub fn powerful_enough(&self) -> bool {
        self.alone_test.losses > self.alone_test.gains && self.alone_test.p_value < 0.05
    }

    pub fn criterion_met(&self) -> bool {
        let worst_established =
            self.delayed_test.losses > self.delayed_test.gains && self.delayed_test.p_value < 0.05;
        self.powerful_enough()
            && !worst_established
            && self.median_of(|e| e.delayed_gap) <= self.median_of(|e| e.noise_gap) + 0.05
    }

    pub fn ratio(&self) -> String {
        let mut text = format!(
            "EMULATOR WITH DELAYED ACCEPTANCE — {} scenes, {} iterations, one trace out of {}\n\n\
             scene | noise gap | delayed gap | alone gap | K exact/delayed/alone | exact calls / delayed\n",
            self.experiments.len(),
            self.iterations,
            self.step
        );
        for run in &self.experiments {
            text.push_str(&format!(
                "{:>5} | {:>11.3} | {:>14.3} | {:>11.3} | {:>8} / {} / {} | {} / {}\n",
                run.index,
                run.noise_gap,
                run.delayed_gap,
                run.alone_gap,
                run.numbers[0],
                run.numbers[1],
                run.numbers[2],
                run.exact_evaluations,
                run.delayed_evaluations
            ));
        }
        let same = |rank: usize| {
            self.experiments
                .iter()
                .filter(|e| e.numbers[rank] == e.numbers[0])
                .count()
        };
        text.push_str(&format!(
            "\nGap of the count law to the exact chain (total variation, median):\n\
             \x20 Monte Carlo noise alone     : {:.3}\n\
             \x20 delayed acceptance          : {:.3}\n\
             \x20 approximation alone         : {:.3}\n\
             Same most likely count as the exact one: delayed {} out of {}, alone {} out of {}\n\
             Exact physics calls saved: {:.0} % ({:.0} % of the computation, approximation included)\n\n\
             Sign test, gap to the exact chain, against noise alone:\n\
             \x20 delayed acceptance   : {}\n\
             \x20 approximation alone  : {}\n\n\
             \"Done when\" criterion (emulator): {}\n",
            self.median_of(|e| e.noise_gap),
            self.median_of(|e| e.delayed_gap),
            self.median_of(|e| e.alone_gap),
            same(1),
            self.experiments.len(),
            same(2),
            self.experiments.len(),
            100.0 * self.saved_share(),
            100.0 * self.saved_share_including_cost(),
            sentence(&self.delayed_test),
            sentence(&self.alone_test),
            if self.criterion_met() {
                "MET"
            } else if self.powerful_enough() {
                "NOT MET"
            } else {
                "NOT MET (bench without power: the gap of the approximation alone is not established)"
            }
        ));
        text
    }
}

fn sentence(test: &PairedTest) -> String {
    let direction = if test.losses > test.gains && test.p_value < 0.05 {
        "departs more than the noise, in an established way"
    } else {
        "no gap established beyond the noise"
    };
    format!(
        "{direction} ({} scenes farther, {} closer, {} ties; median {:+.3}, p = {:.4})",
        test.losses, test.gains, test.ties, test.median_of_difference, test.p_value
    )
}

pub fn compare_with_emulator(
    table: MaterialTable,
    master_seed: u64,
    scenes: usize,
    iterations: usize,
    step: usize,
) -> Result<EmulatorSummary, GprError> {
    let bench_settings = ObjectsBenchSettings::de_reference(
        scenes,
        scenes::dataset::bench_master_seed(master_seed),
        table,
    );
    let bench = generate_objects_bench(&bench_settings)?;
    let model = bench_settings.model()?;
    let prior = bench_settings.prior();
    let mut experiments = Vec::with_capacity(bench.len());

    for case in &bench {
        let measurements: Vec<&Measurement> = case.useful_measurements();
        if measurements.is_empty() {
            continue;
        }
        let approximation = Approximation::one_trace_on(&measurements, step)?;
        let calls = std::cell::Cell::new(0_usize);
        let approximate_with = |state: &State| {
            calls.set(calls.get() + 1);
            approximation.log_density(&model, &prior, state)
        };
        let settings = |seed: u64| JumpSettings {
            iterations,
            burn_in: iterations / 4,
            ..JumpSettings::de_reference(seed)
        };
        let seed = master_seed ^ case.seed;
        let other = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let departure = || State::empty(prior.central_background());
        let exact_value =
            explore_objects_from(&model, &prior, &measurements, &settings(seed), departure())?;
        let noise =
            explore_objects_from(&model, &prior, &measurements, &settings(other), departure())?;
        let delayed = explore_with_delayed_acceptance(
            &model,
            &prior,
            &measurements,
            &settings(other),
            departure(),
            &approximate_with,
        )?;
        let approximate_calls = calls.replace(0);
        let alone_one = explore_a_density(
            &model,
            &prior,
            &measurements,
            &settings(other),
            departure(),
            &approximate_with,
        )?;
        let law = |chain: &ObjectsChain| chain.count_law();
        let reference = law(&exact_value);
        experiments.push(EmulatorRun {
            index: case.index,
            noise_gap: total_variation(&reference, &law(&noise)),
            delayed_gap: total_variation(&reference, &law(&delayed)),
            alone_gap: total_variation(&reference, &law(&alone_one)),
            exact_evaluations: noise.exact_evaluations,
            delayed_evaluations: delayed.exact_evaluations,
            approximate_calls,
            profiles: (noise.computed_profiles, delayed.computed_profiles),
            numbers: [
                exact_value.most_likely_count().0,
                delayed.most_likely_count().0,
                alone_one.most_likely_count().0,
            ],
        });
    }

    if experiments.is_empty() {
        return Err(GprError::MalformedFile(
            "no usable scene: nothing to compare".to_string(),
        ));
    }
    let noise: Vec<f64> = experiments.iter().map(|e| e.noise_gap).collect();
    let delayed: Vec<f64> = experiments.iter().map(|e| e.delayed_gap).collect();
    let alone_one: Vec<f64> = experiments.iter().map(|e| e.alone_gap).collect();
    Ok(EmulatorSummary {
        delayed_test: sign_test(&noise, &delayed)?,
        alone_test: sign_test(&noise, &alone_one)?,
        experiments,
        step,
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    #[test]
    fn reduction_keeps_one_trace_per_step_and_their_poses() {
        let bench =
            generate_objects_bench(&ObjectsBenchSettings::de_reference(1, 2077, table())).unwrap();
        let measurement = bench[0].useful_measurements()[0].clone();
        let traces = measurement.data.trace_count();
        let reduced = reduce(&measurement, 3).unwrap();
        assert!(traces > 6);
        assert_eq!(reduced.data.trace_count(), traces.div_ceil(3));
        assert_eq!(reduced.data.trace(1), measurement.data.trace(3));
        if measurement.transmitter_poses.len() == traces {
            assert_eq!(
                reduced.transmitter_poses[1],
                measurement.transmitter_poses[3]
            );
        }
        assert_eq!(reduce(&measurement, 1).unwrap().data, measurement.data);
        assert!(reduce(&measurement, 0).is_err());
    }

    #[test]
    fn total_variation_ranges_from_zero_to_one() {
        let single: BTreeMap<usize, f64> = [(0, 0.5), (1, 0.5)].into();
        let other: BTreeMap<usize, f64> = [(2, 1.0)].into();
        assert_eq!(total_variation(&single, &single), 0.0);
        assert_eq!(total_variation(&single, &other), 1.0);
    }

    #[test]
    fn tiny_bench_compares_the_four_chains() {
        let summary = compare_with_emulator(table(), 2077, 2, 800, 4).unwrap();
        assert_eq!(summary.experiments.len(), 2);
        for run in &summary.experiments {
            assert!(run.delayed_evaluations < run.exact_evaluations);
            assert!((0.0..=1.0).contains(&run.delayed_gap));
        }
        assert!(summary.ratio().contains("criterion"));
    }
}
