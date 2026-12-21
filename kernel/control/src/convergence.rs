use base::error::GprError;
use inference::bench::EvidenceCase;
use inference::direct::FastModel;
use inference::mcmc::{explore_in_flux, McmcSettings};
use inference::parameters::{Bounds, HOW_MANY};
use serde::{Deserialize, Serialize};

use crate::calibration::{both_radars_measurements, Digest, SceneTrial};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvergenceTrial {
    pub trial: SceneTrial,
    pub depth_r_hat: Option<f64>,
    pub max_r_hat: Option<f64>,
    #[serde(default)]
    pub r_hat_per_unknown: Vec<Option<f64>>,
    #[serde(default)]
    pub swaps: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Moments {
    n: usize,
    average: f64,
    sum_of_gaps: f64,
}

impl Moments {
    pub fn add(&mut self, value: f64) {
        self.n += 1;
        let gap = value - self.average;
        self.average += gap / self.n as f64;
        self.sum_of_gaps += gap * (value - self.average);
    }

    fn variance(&self) -> f64 {
        self.sum_of_gaps / (self.n as f64 - 1.0)
    }
}

pub fn r_hat_of_halves(halves: &[Moments]) -> f64 {
    let Some(first_entry) = halves.first() else {
        return f64::NAN;
    };
    if halves.len() < 2 || first_entry.n < 2 || halves.iter().any(|m| m.n != first_entry.n) {
        return f64::NAN;
    }
    let n = first_entry.n as f64;
    let k = halves.len() as f64;
    let large_value = halves.iter().map(|m| m.average).sum::<f64>() / k;
    let between = n * halves
        .iter()
        .map(|m| (m.average - large_value).powi(2))
        .sum::<f64>()
        / (k - 1.0);
    let inside = halves.iter().map(Moments::variance).sum::<f64>() / k;
    if inside <= 0.0 || !inside.is_finite() {
        return f64::NAN;
    }
    (((n - 1.0) / n * inside + between / n) / inside).sqrt()
}

pub fn split_r_hat(sequences: &[Vec<f64>]) -> f64 {
    let length = sequences.iter().map(Vec::len).min().unwrap_or(0) / 2;
    let halves: Vec<Moments> = sequences
        .iter()
        .flat_map(|sequence| [&sequence[..length], &sequence[length..2 * length]])
        .map(|half_part| {
            let mut moments = Moments::default();
            half_part.iter().for_each(|v| moments.add(*v));
            moments
        })
        .collect();
    r_hat_of_halves(&halves)
}

fn chain_seed(settings: &McmcSettings, case: &EvidenceCase, rank: usize) -> u64 {
    (settings.seed ^ case.seed).wrapping_add(rank as u64 * 0x9e37_79b9_7f4a_7c15)
}

pub fn test_with_several_chains(
    case: &EvidenceCase,
    model: &FastModel,
    bounds: &Bounds,
    settings: &McmcSettings,
    levels: &[f64],
    chains: usize,
) -> Result<Option<ConvergenceTrial>, GprError> {
    let Some(measurements) = both_radars_measurements(case) else {
        return Ok(None);
    };
    let half_part = settings.iterations.saturating_sub(settings.burn_in) / 2;
    let mut digest = Digest::new(case.truth.x_m, case.truth.depth_m, bounds);
    let mut halves: Vec<[Moments; HOW_MANY]> = Vec::new();
    let (mut accepted_swaps, mut proposed_swaps) = (0, 0);
    for rank in 0..chains.max(1) {
        let mut first_entry = [Moments::default(); HOW_MANY];
        let mut second = [Moments::default(); HOW_MANY];
        let mut seen_ones = 0;
        let range = explore_in_flux(
            model,
            bounds,
            &measurements,
            &McmcSettings {
                seed: chain_seed(settings, case, rank),
                dispersed_start: rank > 0,
                ..*settings
            },
            |point| {
                digest.observe(point);
                let target = if seen_ones < half_part {
                    Some(&mut first_entry)
                } else if seen_ones < 2 * half_part {
                    Some(&mut second)
                } else {
                    None
                };
                if let Some(moments) = target {
                    for (m, value) in moments.iter_mut().zip(point.components()) {
                        m.add(value);
                    }
                }
                seen_ones += 1;
            },
        )?;
        digest.add_the_path(&range);
        accepted_swaps += range.accepted_swaps;
        proposed_swaps += range.proposed_swaps;
        halves.push(first_entry);
        halves.push(second);
    }
    let r_hat = |component: usize| {
        let sequences: Vec<Moments> = halves.iter().map(|m| m[component]).collect();
        r_hat_of_halves(&sequences)
    };
    let span = bounds.span();
    let finished = |value: f64| value.is_finite().then_some(value);
    let r_hat_per_unknown: Vec<Option<f64>> = (0..HOW_MANY)
        .map(|rank| (span[rank] > 0.0).then(|| finished(r_hat(rank))).flatten())
        .collect();
    let max_r_hat = (0..HOW_MANY)
        .filter(|rank| span[*rank] > 0.0)
        .map(|rank| r_hat_per_unknown[rank])
        .try_fold(1.0_f64, |largest, value| value.map(|v| largest.max(v)));
    Ok(Some(ConvergenceTrial {
        trial: digest.trial(case.index, levels),
        depth_r_hat: r_hat_per_unknown[1],
        max_r_hat,
        r_hat_per_unknown,
        swaps: (proposed_swaps > 0).then(|| accepted_swaps as f64 / proposed_swaps as f64),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scenes::noise::normal_law;
    use scenes::sampler::Sampler;

    fn sequences(offsets: &[f64]) -> Vec<Vec<f64>> {
        let mut sampler = Sampler::from_seed(3);
        offsets
            .iter()
            .map(|offset| {
                (0..4_000)
                    .map(|_| offset + normal_law(&mut sampler))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn agreeing_chains_give_r_hat_of_one() {
        let r = split_r_hat(&sequences(&[0.0, 0.0, 0.0, 0.0]));
        assert!((r - 1.0).abs() < 0.005, "{r}");
    }

    #[test]
    fn disagreeing_chains_give_r_hat_above_one() {
        let r = split_r_hat(&sequences(&[0.0, 0.0, 0.0, 1.0]));
        assert!(r > 1.08 && r < 1.12, "{r}");
    }

    #[test]
    fn drifting_chain_is_seen_by_its_two_halves() {
        let mut sequence = sequences(&[0.0]).remove(0);
        for value in sequence.iter_mut().skip(2_000) {
            *value += 2.0;
        }
        assert!(split_r_hat(&[sequence]) > 1.3);
    }

    #[test]
    fn streaming_moments_match_two_pass_computation() {
        let sequence = sequences(&[3.0]).remove(0);
        let mut moments = Moments::default();
        sequence.iter().for_each(|v| moments.add(*v));
        let average = sequence.iter().sum::<f64>() / sequence.len() as f64;
        let variance = sequence.iter().map(|v| (v - average).powi(2)).sum::<f64>()
            / (sequence.len() as f64 - 1.0);
        assert!((moments.average - average).abs() < 1e-12);
        assert!((moments.variance() - variance).abs() < 1e-12);
    }

    #[test]
    fn single_chain_gives_single_chain_trial_bit_exact() {
        use crate::calibration::{reference_levels, test_a_scene};
        use inference::bench::{generate_bench, BenchSettings};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        let table = base::materials::MaterialTable::load(&path).unwrap();
        let settings = BenchSettings::de_reference(4, 2077, table);
        let bench = generate_bench(&settings).unwrap();
        let model = settings.model().unwrap();
        let (bounds, chain) = (Bounds::de_reference(), McmcSettings::fast_ones(3));
        let levels = reference_levels();
        let mut tested_ones = 0;
        for case in &bench {
            let single = test_a_scene(case, &model, &bounds, &chain, &levels).unwrap();
            let several =
                test_with_several_chains(case, &model, &bounds, &chain, &levels, 1).unwrap();
            assert_eq!(single, several.as_ref().map(|p| p.trial.clone()));
            if let Some(several) = several {
                assert!(several.depth_r_hat.is_some());
                tested_ones += 1;
            }
        }
        assert!(tested_ones > 0);
    }

    #[test]
    fn too_short_or_constant_returns_nan() {
        assert!(split_r_hat(&[vec![1.0, 2.0]]).is_nan());
        assert!(split_r_hat(&[vec![1.0; 100], vec![1.0; 100]]).is_nan());
    }
}
