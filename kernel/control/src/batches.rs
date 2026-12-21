use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base::error::GprError;
use base::materials::MaterialTable;
use base::measurement::{NoiseModel, SensorPhysics};
use base::storage::{read_json, write_json};
use inference::bench::{generate_bench_between, BenchSettings};
use inference::budget::{Budget, Outliers};
use inference::mcmc::McmcSettings;
use serde::{Deserialize, Serialize};

use crate::calibration::{
    core_common_share, estimate_counting_error, estimate_heterogeneity, fit_the_mixture,
    fixed_share_bounds, measure_dispersion, overdispersed_budget, reference_levels,
    residuals_per_measurement, robust_corrected_budget, test_a_scene, trial_reliability,
    xray_counts, CountingError, Dispersion, EstimatedHeterogeneity, FittedMixture, Reliability,
    SceneTrial, XRayCount,
};
use crate::convergence::{test_with_several_chains, ConvergenceTrial};
use crate::threads::in_parallel;

const SCENES_PER_CONVERGENCE_BATCH: usize = 10;

#[derive(Debug, Clone, PartialEq)]
pub struct ConvergenceStudy {
    pub scenes: usize,
    pub chains: usize,
    pub iterations: Vec<usize>,
    pub steps: usize,
    pub max_temperature: f64,
    pub prior_common_share: f64,
}

impl ConvergenceStudy {
    fn batches(&self) -> usize {
        self.scenes.div_ceil(SCENES_PER_CONVERGENCE_BATCH)
    }

    pub fn stage(&self, iterations: usize) -> String {
        let tempering = if self.steps > 1 {
            format!("-tempering{}x{}", self.steps, self.max_temperature)
        } else {
            String::new()
        };
        let prior = if self.prior_common_share != 1.0 {
            format!("-beta1x{}", self.prior_common_share)
        } else {
            String::new()
        };
        format!(
            "convergence-{}scenes-{}chains{tempering}{prior}-{iterations:05}",
            self.scenes, self.chains
        )
    }

    pub fn evaluations(&self, iterations: usize) -> usize {
        iterations * self.steps.max(1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CampaignSettings {
    pub count: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub iterations: usize,
    #[serde(default = "one_step")]
    pub steps: usize,
    #[serde(default = "unit_temperature")]
    pub max_temperature: f64,
}

fn one_step() -> usize {
    1
}

fn unit_temperature() -> f64 {
    1.0
}

impl CampaignSettings {
    pub fn batches(&self) -> usize {
        self.count.div_ceil(self.batch_size.max(1))
    }

    fn batch_bounds(&self, batch: usize) -> (usize, usize) {
        let start = batch * self.batch_size;
        (start, (start + self.batch_size).min(self.count))
    }

    fn chain_settings(&self) -> McmcSettings {
        McmcSettings {
            iterations: self.iterations,
            burn_in: self.iterations / 4,
            steps: self.steps,
            max_temperature: self.max_temperature,
            ..McmcSettings::de_reference(self.seed)
        }
    }
}

pub const PROTOCOL: u32 = 6;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Identity {
    settings: CampaignSettings,
    bench_fingerprint: String,
    code_version: String,
    protocol: u32,
}

fn fingerprint(text: &str) -> String {
    let mut state: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{state:016x}")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Learning {
    pub dispersions: Vec<Dispersion>,
    pub muon_counts: Vec<(f64, f64)>,
    pub xray_counts: Vec<XRayCount>,
    pub reflection_residuals: Vec<Vec<f64>>,
    pub transmission_residuals: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchTrial {
    pub engine: Vec<SceneTrial>,
    pub control: Vec<SceneTrial>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Learned {
    pub budget: Budget,
    pub dispersions: Vec<Dispersion>,
    pub reflection_mixture: FittedMixture,
    pub transmission_mixture: FittedMixture,
    pub muons: CountingError,
    pub xrays: CountingError,
    pub xray_heterogeneity: EstimatedHeterogeneity,
    pub true_reflection_share: f64,
    pub true_transmission_share: f64,
}

pub struct Campaign {
    folder: PathBuf,
    settings: CampaignSettings,
    bench: BenchSettings,
}

impl Campaign {
    pub fn open(
        folder: &Path,
        settings: CampaignSettings,
        table: MaterialTable,
    ) -> Result<Self, GprError> {
        if settings.count == 0 || settings.batch_size == 0 {
            return Err(GprError::MalformedFile(
                "a campaign requires at least one scene and non-empty batches".to_string(),
            ));
        }
        let bench = BenchSettings::de_reference(settings.count, settings.seed, table);
        let identity = Identity {
            settings,
            bench_fingerprint: fingerprint(&format!("{bench:?}")),
            code_version: env!("CARGO_PKG_VERSION").to_string(),
            protocol: PROTOCOL,
        };
        let path = folder.join("settings.json");
        if path.exists() {
            let old_one: Identity = read_json(&path).map_err(|_| {
                GprError::MalformedFile(format!(
                    "folder {} carries a campaign of another format: choose another \
                     folder",
                    folder.display()
                ))
            })?;
            if old_one != identity {
                return Err(GprError::MalformedFile(format!(
                    "folder {} carries another campaign ({old_one:?}): choose another \
                     folder",
                    folder.display()
                )));
            }
        } else {
            write_json(&path, &identity)?;
        }
        Ok(Campaign {
            folder: folder.to_path_buf(),
            settings,
            bench,
        })
    }

    pub fn resume_run(folder: &Path, table: MaterialTable) -> Result<Self, GprError> {
        let identity: Identity = read_json(&folder.join("settings.json"))?;
        Campaign::open(folder, identity.settings, table)
    }

    pub fn settings(&self) -> CampaignSettings {
        self.settings
    }

    fn path(&self, stage: &str, batch: usize) -> PathBuf {
        self.folder.join(format!("{stage}-{batch:03}.json"))
    }

    pub fn completed(&self, stage: &str) -> usize {
        (0..self.settings.batches())
            .filter(|batch| self.path(stage, *batch).exists())
            .count()
    }

    fn save<T: Serialize>(&self, stage: &str, batch: usize, value: &T) -> Result<(), GprError> {
        let final_ = self.path(stage, batch);
        let provisional = final_.with_extension("json.provisional");
        write_json(&provisional, value)?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&provisional)
            .and_then(|file| file.sync_all())
            .map_err(|e| GprError::input_output(&provisional, e))?;
        std::fs::rename(&provisional, &final_).map_err(|e| GprError::input_output(&final_, e))
    }

    pub fn learn(&self, how_many: usize) -> Result<usize, GprError> {
        let model = self.bench.model()?;
        let mut completed = 0;
        for batch in 0..self.settings.batches() {
            if completed >= how_many || self.path("learning", batch).exists() {
                continue;
            }
            let (start, end) = self.settings.batch_bounds(batch);
            let case = generate_bench_between(&self.bench, start, end)?;
            let counts = |physics: SensorPhysics| {
                let mut pairs = Vec::new();
                for one in &case {
                    for measurement in one.measurements.every() {
                        if measurement.sensor.physics != physics
                            || measurement.noise.law != NoiseModel::Poisson
                        {
                            continue;
                        }
                        let Ok(prediction) = model.predict(&one.truth, measurement) else {
                            continue;
                        };
                        let duration = measurement.noise.counting_factor;
                        for (observed, predicted) in
                            measurement.data.values.iter().zip(prediction.values.iter())
                        {
                            pairs.push((
                                (observed * duration).max(0.0).round(),
                                predicted * duration,
                            ));
                        }
                    }
                }
                pairs
            };
            let learning = Learning {
                dispersions: measure_dispersion(&case, &model),
                muon_counts: counts(SensorPhysics::Muons),
                xray_counts: xray_counts(&case, &model),
                reflection_residuals: residuals_per_measurement(
                    &case,
                    &model,
                    SensorPhysics::RadarReflection,
                ),
                transmission_residuals: residuals_per_measurement(
                    &case,
                    &model,
                    SensorPhysics::RadarTransmission,
                ),
            };
            self.save("learning", batch, &learning)?;
            completed += 1;
        }
        Ok(completed)
    }

    pub fn learned(&self) -> Result<Learned, GprError> {
        let mut sums: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        let (mut muons, mut xrays, mut reflection, mut transmission) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for batch in 0..self.settings.batches() {
            let one: Learning = read_json(&self.path("learning", batch))?;
            for dispersion in one.dispersions {
                let input = sums.entry(dispersion.sensor).or_insert((0, 0.0));
                input.0 += dispersion.points;
                input.1 += dispersion.chi2_per_point * dispersion.points as f64;
            }
            muons.extend(one.muon_counts);
            xrays.extend(one.xray_counts);
            reflection.extend(one.reflection_residuals);
            transmission.extend(one.transmission_residuals);
        }
        let dispersions: Vec<Dispersion> = sums
            .into_iter()
            .map(|(sensor, (points, sum))| Dispersion {
                sensor,
                points,
                chi2_per_point: sum / points.max(1) as f64,
            })
            .collect();
        let muons = estimate_counting_error(&muons);
        let xray_heterogeneity = estimate_heterogeneity(&xrays, self.bench.model()?.xrays());
        let xrays = xray_heterogeneity.error_est;
        let declared = |error_est: &CountingError| {
            if error_est.declarable() {
                error_est.overdispersion
            } else {
                f64::NAN
            }
        };
        let (reflection_mixture, transmission_mixture) =
            (fit_the_mixture(&reflection), fit_the_mixture(&transmission));
        let outliers = |mixture: FittedMixture| {
            (mixture.share.is_finite() && mixture.factor.is_finite()).then_some(Outliers {
                share: mixture.share,
                factor: mixture.factor.max(1.0 + 1e-9),
            })
        };
        let budget = Budget {
            xray_heterogeneity: xray_heterogeneity.applied(),
            reflection_outliers: outliers(reflection_mixture),
            transmission_outliers: outliers(transmission_mixture),
            ..overdispersed_budget(
                robust_corrected_budget(
                    self.bench.model()?.budget(),
                    reflection_mixture.scale,
                    transmission_mixture.scale,
                ),
                declared(&muons),
                declared(&xrays),
            )
        };
        Ok(Learned {
            budget,
            dispersions,
            reflection_mixture,
            transmission_mixture,
            muons,
            xrays,
            xray_heterogeneity,
            true_reflection_share: core_common_share(&reflection),
            true_transmission_share: core_common_share(&transmission),
        })
    }

    pub fn run_trials(&self, how_many: usize, threads: usize) -> Result<usize, GprError> {
        let learned = self.learned()?;
        let model = self.bench.model()?.with_budget(learned.budget);
        let bounds = self.bench.prior_bounds();
        let levels = reference_levels();
        let settings = self.settings.chain_settings();
        let control_bounds = fixed_share_bounds(
            bounds,
            learned.true_reflection_share,
            learned.true_transmission_share,
        );
        let mut completed = 0;
        for batch in 0..self.settings.batches() {
            if completed >= how_many || self.path("trial", batch).exists() {
                continue;
            }
            let (start, end) = self.settings.batch_bounds(batch);
            let case = generate_bench_between(&self.bench, start, end)?;
            let pairs = in_parallel(&case, threads, |one| {
                Ok::<_, GprError>((
                    test_a_scene(one, &model, &bounds, &settings, &levels)?,
                    test_a_scene(one, &model, &control_bounds, &settings, &levels)?,
                ))
            });
            let mut trial = BatchTrial {
                engine: Vec::new(),
                control: Vec::new(),
            };
            for pair in pairs {
                let (engine, control) = pair?;
                trial.engine.extend(engine);
                trial.control.extend(control);
            }
            self.save("trial", batch, &trial)?;
            completed += 1;
        }
        Ok(completed)
    }

    pub fn test_convergence(
        &self,
        study: &ConvergenceStudy,
        how_many: usize,
        threads: usize,
    ) -> Result<Vec<String>, GprError> {
        let mut to_do: Vec<(usize, usize)> = Vec::new();
        for iterations in &study.iterations {
            for batch in 0..study.batches() {
                if !self.path(&study.stage(*iterations), batch).exists() {
                    to_do.push((*iterations, batch));
                }
            }
        }
        to_do.truncate(how_many);
        if to_do.is_empty() {
            return Ok(Vec::new());
        }
        let learned = self.learned()?;
        let model = self.bench.model()?.with_budget(Budget {
            prior_common_share: study.prior_common_share,
            ..learned.budget
        });
        let bounds = self.bench.prior_bounds();
        let levels = reference_levels();
        let mut retained = Vec::new();
        let mut start = 0;
        while retained.len() < study.scenes && start < self.settings.count {
            let end = (start + self.settings.batch_size).min(self.settings.count);
            retained.extend(
                generate_bench_between(&self.bench, start, end)?
                    .into_iter()
                    .filter(|case| case.carries_both_radars()),
            );
            start = end;
        }
        if retained.len() < study.scenes {
            return Err(GprError::MalformedFile(format!(
                "the bench only carries {} scenes with two radars, the study requires {}",
                retained.len(),
                study.scenes
            )));
        }
        retained.truncate(study.scenes);
        for (iterations, batch) in &to_do {
            let settings = McmcSettings {
                iterations: *iterations,
                burn_in: iterations / 4,
                steps: study.steps.max(1),
                max_temperature: study.max_temperature,
                ..McmcSettings::de_reference(self.settings.seed)
            };
            let start = batch * SCENES_PER_CONVERGENCE_BATCH;
            let end = (start + SCENES_PER_CONVERGENCE_BATCH).min(retained.len());
            let mut trials: Vec<ConvergenceTrial> = Vec::new();
            for outcome in in_parallel(retained.get(start..end).unwrap_or(&[]), threads, |case| {
                test_with_several_chains(case, &model, &bounds, &settings, &levels, study.chains)
            }) {
                trials.extend(outcome?);
            }
            self.save(&study.stage(*iterations), *batch, &trials)?;
        }
        Ok(to_do
            .iter()
            .map(|(iterations, batch)| format!("{}-{batch:03}", study.stage(*iterations)))
            .collect())
    }

    pub fn convergence_done(&self, study: &ConvergenceStudy) -> bool {
        study.iterations.iter().all(|iterations| {
            (0..study.batches()).all(|batch| self.path(&study.stage(*iterations), batch).exists())
        })
    }

    pub fn convergence_summary(
        &self,
        study: &ConvergenceStudy,
    ) -> Result<Vec<(usize, Vec<ConvergenceTrial>)>, GprError> {
        study
            .iterations
            .iter()
            .map(|iterations| {
                let mut every = Vec::new();
                for batch in 0..study.batches() {
                    let one: Vec<ConvergenceTrial> =
                        read_json(&self.path(&study.stage(*iterations), batch))?;
                    every.extend(one);
                }
                Ok((*iterations, every))
            })
            .collect()
    }

    pub fn summary(&self) -> Result<(Reliability, Reliability, Vec<SceneTrial>), GprError> {
        let (mut engine, mut control) = (Vec::new(), Vec::new());
        for batch in 0..self.settings.batches() {
            let one: BatchTrial = read_json(&self.path("trial", batch))?;
            engine.extend(one.engine);
            control.extend(one.control);
        }
        let levels = reference_levels();
        Ok((
            trial_reliability(&engine, &levels)?,
            trial_reliability(&control, &levels)?,
            engine,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> MaterialTable {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("gpr2077-batch-test-{name}"));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn settings(batch_size: usize) -> CampaignSettings {
        CampaignSettings {
            count: 4,
            batch_size,
            seed: 2077,
            iterations: 200,
            steps: 1,
            max_temperature: 1.0,
        }
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn interrupted_campaign_resumes_and_gives_same_summary() {
        let d1 = folder("cut");
        let campaign = Campaign::open(&d1, settings(2), table()).unwrap();
        assert_eq!(campaign.learn(1).unwrap(), 1);
        assert_eq!(campaign.completed("learning"), 1);
        assert!(
            campaign.learned().is_err(),
            "a batch is missing: nothing to conclude"
        );
        let resumption = Campaign::open(&d1, settings(2), table()).unwrap();
        assert_eq!(resumption.learn(10).unwrap(), 1);
        assert_eq!(resumption.run_trials(1, 3).unwrap(), 1);
        assert_eq!(resumption.run_trials(10, 2).unwrap(), 1);
        assert_eq!(
            resumption.run_trials(10, 3).unwrap(),
            0,
            "nothing is redone"
        );
        let cut = resumption.summary().unwrap();

        let d2 = folder("handled");
        let handled = Campaign::open(&d2, settings(2), table()).unwrap();
        handled.learn(10).unwrap();
        handled.run_trials(10, 1).unwrap();
        assert_eq!(handled.summary().unwrap(), cut);
        let _ = std::fs::remove_dir_all(&d1);
        let _ = std::fs::remove_dir_all(&d2);
    }

    #[test]
    fn small_interrupted_tempered_campaign_gives_same_summary() {
        let small_one = CampaignSettings {
            count: 3,
            batch_size: 2,
            iterations: 60,
            steps: 2,
            max_temperature: 4.0,
            ..settings(2)
        };
        let d1 = folder("small-interrupted");
        let campaign = Campaign::open(&d1, small_one, table()).unwrap();
        assert_eq!(campaign.learn(1).unwrap(), 1);
        let resumption = Campaign::open(&d1, small_one, table()).unwrap();
        assert_eq!(resumption.learn(10).unwrap(), 1);
        assert_eq!(resumption.run_trials(1, 2).unwrap(), 1);
        assert_eq!(resumption.run_trials(10, 1).unwrap(), 1);
        let cut = resumption.summary().unwrap();
        let d2 = folder("small-in-one-go");
        let handled = Campaign::open(&d2, small_one, table()).unwrap();
        handled.learn(10).unwrap();
        handled.run_trials(10, 3).unwrap();
        assert_eq!(handled.summary().unwrap(), cut);
        let _ = std::fs::remove_dir_all(&d1);
        let _ = std::fs::remove_dir_all(&d2);
    }

    #[test]
    fn fingerprint_distinguishes_two_texts_and_repeats_same_value() {
        assert_eq!(fingerprint("bench"), fingerprint("bench"));
        assert_ne!(fingerprint("bench"), fingerprint("bench "));
        assert_eq!(fingerprint(""), "cbf29ce484222325");
    }

    #[test]
    fn another_campaign_in_same_folder_is_rejected() {
        let d = folder("other");
        Campaign::open(&d, settings(2), table()).unwrap();
        assert!(Campaign::open(&d, settings(3), table()).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
