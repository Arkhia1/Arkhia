use base::error::GprError;
use base::likelihood::log_gamma;
use serde::{Deserialize, Serialize};

use crate::mcmc::Chain;
use crate::parameters::Parameters;

pub fn interval_score(low: f64, high: f64, truth: f64, level: f64) -> f64 {
    let alpha = (1.0 - level).max(1e-12);
    let mut score = high - low;
    if truth < low {
        score += 2.0 / alpha * (low - truth);
    }
    if truth > high {
        score += 2.0 / alpha * (truth - high);
    }
    score
}

pub fn crps(sorted: &[f64], truth: f64) -> f64 {
    let count = sorted.len();
    if count == 0 {
        return f64::NAN;
    }
    let n = count as f64;
    let gap_to_truth = sorted.iter().map(|x| (x - truth).abs()).sum::<f64>() / n;
    let dispersion = sorted
        .iter()
        .enumerate()
        .map(|(rank, x)| (2.0 * (rank as f64 + 1.0) - n - 1.0) * x)
        .sum::<f64>()
        * 2.0
        / (n * n);
    gap_to_truth - 0.5 * dispersion
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub position_error_m: f64,
    pub depth_error_m: f64,
    pub porosity_error: f64,
    pub asphalt_error_m: f64,
    pub covered_position: bool,
    pub covered_depth: bool,
    pub depth_width_m: f64,
    pub depth_interval_score_m: f64,
    pub crps_depth_m: f64,
    pub crps_position_m: f64,
    pub depth_bound_m: f64,
    pub degenerate_information: bool,
    pub acceptance_rate: f64,
}

pub fn grade(
    chain: &Chain,
    truth: &Parameters,
    level: f64,
    depth_bound_m: f64,
    degenerate_information: bool,
) -> Score {
    let estimation = chain.median();
    let (low_x, high_x) = chain.interval(0, level);
    let (low_z, high_z) = chain.interval(1, level);
    Score {
        position_error_m: (estimation.x_m - truth.x_m).abs(),
        depth_error_m: (estimation.depth_m - truth.depth_m).abs(),
        porosity_error: (estimation.porosity - truth.porosity).abs(),
        asphalt_error_m: (estimation.asphalt_thickness_m - truth.asphalt_thickness_m).abs(),
        covered_position: truth.x_m >= low_x && truth.x_m <= high_x,
        covered_depth: truth.depth_m >= low_z && truth.depth_m <= high_z,
        depth_width_m: high_z - low_z,
        depth_interval_score_m: interval_score(low_z, high_z, truth.depth_m, level),
        crps_depth_m: crps(&chain.sorted(1), truth.depth_m),
        crps_position_m: crps(&chain.sorted(0), truth.x_m),
        depth_bound_m,
        degenerate_information,
        acceptance_rate: chain.acceptance_rate(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Summary {
    pub count: usize,
    pub median_position_m: f64,
    pub median_depth_m: f64,
    pub mean_position_m: f64,
    pub mean_depth_m: f64,
    pub position_coverage: f64,
    pub depth_coverage: f64,
    pub median_depth_width_m: f64,
    pub median_interval_score_m: f64,
    pub median_crps_depth_m: f64,
    pub crps_position_median_m: f64,
    pub median_depth_bound_m: f64,
    pub degenerate_information_share: f64,
    pub ratio_to_bound: f64,
    pub median_acceptance_rate: f64,
}

pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|one, two| one.partial_cmp(two).unwrap_or(std::cmp::Ordering::Equal));
    let medium = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        0.5 * (sorted[medium - 1] + sorted[medium])
    } else {
        sorted[medium]
    }
}

fn average(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

pub fn digest_of(scores: &[Score]) -> Summary {
    let positions: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.position_error_m)
        .collect();
    let depths: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.depth_error_m)
        .collect();
    let widths: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.depth_width_m)
        .collect();
    let rate: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.acceptance_rate)
        .collect();
    let intervals: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.depth_interval_score_m)
        .collect();
    let crps_z: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.crps_depth_m)
        .collect();
    let crps_x: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.crps_position_m)
        .collect();
    let bounds: Vec<f64> = scores
        .iter()
        .map(|grade_value| grade_value.depth_bound_m)
        .filter(|bound| bound.is_finite())
        .collect();
    let median_bound = median(&bounds);
    let min_width = 2.0 * 1.6449 * median_bound;
    let share = |how_many: usize| {
        if scores.is_empty() {
            f64::NAN
        } else {
            how_many as f64 / scores.len() as f64
        }
    };
    Summary {
        count: scores.len(),
        median_position_m: median(&positions),
        median_depth_m: median(&depths),
        mean_position_m: average(&positions),
        mean_depth_m: average(&depths),
        position_coverage: share(
            scores
                .iter()
                .filter(|grade_value| grade_value.covered_position)
                .count(),
        ),
        depth_coverage: share(
            scores
                .iter()
                .filter(|grade_value| grade_value.covered_depth)
                .count(),
        ),
        median_depth_width_m: median(&widths),
        median_interval_score_m: median(&intervals),
        median_crps_depth_m: median(&crps_z),
        crps_position_median_m: median(&crps_x),
        median_depth_bound_m: median_bound,
        degenerate_information_share: share(
            scores
                .iter()
                .filter(|grade_value| grade_value.degenerate_information)
                .count(),
        ),
        ratio_to_bound: median(&widths) / min_width,
        median_acceptance_rate: median(&rate),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedTest {
    pub pairs: usize,
    pub gains: usize,
    pub losses: usize,
    pub ties: usize,
    pub median_of_difference: f64,
    pub p_value: f64,
}

impl PairedTest {
    pub fn established_gain(&self) -> bool {
        self.gains > self.losses && self.p_value < 0.05
    }

    pub fn conclusion(&self) -> String {
        if self.pairs == 0 {
            return "no comparable pair".to_string();
        }
        let direction = if self.gains > self.losses {
            "wins"
        } else if self.gains < self.losses {
            "LOSES"
        } else {
            "is a tie"
        };
        let verdict = if self.p_value < 0.05 {
            "significant gap"
        } else {
            "gap NOT significant: the luck of the scene draw would be enough to explain it"
        };
        format!(
            "{direction} on {} scenes versus {} ({} ties), median {:+.3} m, p = {:.4} — {verdict}",
            self.gains, self.losses, self.ties, self.median_of_difference, self.p_value
        )
    }
}

pub fn sign_test(reference: &[f64], candidate: &[f64]) -> Result<PairedTest, GprError> {
    if reference.len() != candidate.len() {
        return Err(GprError::InconsistentShape {
            shape: vec![reference.len()],
            values: candidate.len(),
        });
    }
    let mut gains = 0;
    let mut losses = 0;
    let mut ties = 0;
    let mut differences = Vec::with_capacity(reference.len());
    for (before, after) in reference.iter().zip(candidate.iter()) {
        differences.push(after - before);
        if after < before {
            gains += 1;
        } else if after > before {
            losses += 1;
        } else {
            ties += 1;
        }
    }
    Ok(PairedTest {
        pairs: reference.len(),
        gains,
        losses,
        ties,
        median_of_difference: median(&differences),
        p_value: two_sided_p_value(gains, losses),
    })
}

fn two_sided_p_value(gains: usize, losses: usize) -> f64 {
    let count = gains + losses;
    if count == 0 {
        return 1.0;
    }
    let extreme = gains.min(losses);
    let log_two = (count as f64) * std::f64::consts::LN_2;
    let tail: f64 = (0..=extreme)
        .map(|rank| {
            let log_combinations = log_gamma(count as f64 + 1.0)
                - log_gamma(rank as f64 + 1.0)
                - log_gamma((count - rank) as f64 + 1.0);
            (log_combinations - log_two).exp()
        })
        .sum();
    (2.0 * tail).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(obtained: f64, expected: f64) -> bool {
        (obtained - expected).abs() < 1e-9
    }

    #[test]
    fn median_handles_both_parities() {
        assert!(close(median(&[3.0, 1.0, 2.0]), 2.0));
        assert!(close(median(&[4.0, 1.0, 3.0, 2.0]), 2.5));
        assert!(median(&[]).is_nan());
    }

    #[test]
    fn sign_test_equals_binomial_law() {
        let reference = vec![1.0; 8];
        let candidate = vec![0.5; 8];
        let test = sign_test(&reference, &candidate).unwrap();
        assert_eq!((test.gains, test.losses, test.ties), (8, 0, 0));
        assert!(close(test.p_value, 2.0 * 0.5_f64.powi(8)));
        assert!(test.established_gain());
    }

    #[test]
    fn a_tie_proves_nothing() {
        let reference = vec![1.0, 2.0, 3.0, 4.0];
        let candidate = vec![0.5, 3.0, 2.0, 5.0];
        let test = sign_test(&reference, &candidate).unwrap();
        assert_eq!((test.gains, test.losses), (2, 2));
        assert!(close(test.p_value, 1.0));
        assert!(!test.established_gain());
        assert!(test.conclusion().contains("NOT significant"));
    }

    #[test]
    fn six_gains_out_of_seven_are_not_quite_enough() {
        let reference = vec![1.0; 7];
        let mut candidate = vec![0.5; 7];
        candidate[0] = 2.0;
        let test = sign_test(&reference, &candidate).unwrap();
        assert_eq!((test.gains, test.losses), (6, 1));
        assert!(close(test.p_value, 0.125));
        assert!(!test.established_gain());
    }

    #[test]
    fn ties_are_left_out_of_computation() {
        let reference = vec![1.0, 1.0, 1.0, 1.0];
        let candidate = vec![1.0, 1.0, 1.0, 0.5];
        let test = sign_test(&reference, &candidate).unwrap();
        assert_eq!((test.gains, test.losses, test.ties), (1, 0, 3));
        assert!(close(test.p_value, 1.0));
    }

    #[test]
    fn two_sequences_of_different_lengths_are_rejected() {
        assert!(sign_test(&[1.0, 2.0], &[1.0]).is_err());
    }

    #[test]
    fn an_empty_summary_claims_nothing() {
        let summary = digest_of(&[]);
        assert_eq!(summary.count, 0);
        assert!(summary.median_position_m.is_nan());
        assert!(summary.position_coverage.is_nan());
        assert!(summary.median_interval_score_m.is_nan());
        assert!(summary.median_depth_bound_m.is_nan());
    }

    #[test]
    fn interval_score_penalizes_width_then_error() {
        assert!(close(interval_score(1.0, 2.0, 1.5, 0.90), 1.0));
        assert!(close(interval_score(1.0, 2.0, 2.5, 0.90), 11.0));
        let narrow = interval_score(1.4, 1.5, 1.8, 0.90);
        let wide = interval_score(1.0, 2.0, 1.8, 0.90);
        assert!(narrow > wide, "{narrow} versus {wide}");
    }

    #[test]
    fn crps_of_certain_forecast_is_absolute_error() {
        let certain = vec![2.0; 50];
        assert!(close(crps(&certain, 2.5), 0.5));
        let dispersed: Vec<f64> = (0..101).map(|rank| 1.5 + rank as f64 * 0.01).collect();
        let correct_dispersed = crps(&dispersed, 2.0);
        assert!(correct_dispersed > 0.0 && correct_dispersed < 0.5);
        assert!(crps(&[], 1.0).is_nan());
    }

    #[test]
    fn coverage_is_a_share_of_scenes() {
        let model = Score {
            position_error_m: 0.2,
            depth_error_m: 0.1,
            porosity_error: 0.01,
            asphalt_error_m: 0.01,
            covered_position: true,
            covered_depth: false,
            depth_width_m: 0.4,
            depth_interval_score_m: 0.4,
            crps_depth_m: 0.1,
            crps_position_m: 0.2,
            depth_bound_m: 0.1,
            degenerate_information: true,
            acceptance_rate: 0.3,
        };
        let summary = digest_of(&[
            model,
            Score {
                covered_depth: true,
                ..model
            },
            Score {
                covered_position: false,
                ..model
            },
            model,
        ]);
        assert!(close(summary.position_coverage, 0.75));
        assert!(close(summary.depth_coverage, 0.25));
    }
}
