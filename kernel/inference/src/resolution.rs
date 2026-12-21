use base::error::GprError;
use base::materials::MaterialTable;
use base::measurement::Measurement;
use scenes::measurements::{measure, MeasurementSet, MeasurementSettings};

use crate::direct::FastModel;
use crate::fusion::state_log_posterior;
use crate::jumps::{explore_objects, JumpSettings};
use crate::objects::{Nature, Prior, State, UnknownBackground, UnknownObject};
use crate::objects_bench::{true_scene, ObjectsBenchSettings};
use crate::reading::{presence, read, Thresholds};

pub const GRAVE_SPACING_M: f64 = 1.60;

pub fn reference_spacings() -> [f64; 4] {
    [0.83, 0.40, 0.20, 0.05]
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolutionRun {
    pub spacing_m: f64,
    pub trace_count: usize,
    pub log_truth: f64,
    pub log_best: f64,
    pub best_count: usize,
    pub count_read: usize,
    pub share_of_two: f64,
    pub presences: (f64, f64),
    pub separation_rate: f64,
}

impl ResolutionRun {
    pub fn preferred_truth(&self) -> bool {
        self.log_truth >= self.log_best || self.best_count >= 2
    }

    pub fn separated_graves(&self) -> bool {
        self.count_read >= 2 && self.presences.0 >= 0.5 && self.presences.1 >= 0.5
    }
}

pub fn two_graves(center_m: f64, depth_m: f64) -> State {
    let half = 0.5 * GRAVE_SPACING_M;
    State {
        background: UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        },
        objects: vec![
            UnknownObject::new(center_m - half, depth_m, 0.75, Nature::Burial),
            UnknownObject::new(center_m + half, depth_m, 0.75, Nature::Burial),
        ],
    }
}

fn measure_at_spacing(
    settings: &ObjectsBenchSettings,
    truth: &State,
    spacing_m: f64,
    seed: u64,
) -> Result<(MeasurementSet, usize), GprError> {
    let trace_count = (settings.template.length_m / spacing_m).round() as usize;
    let measurements = MeasurementSettings {
        trace_count,
        ..settings.measurements.clone()
    };
    let scene = true_scene(settings, truth, 0.15, "resolution")?;
    Ok((measure(&scene, &measurements, seed)?, trace_count))
}

pub fn test_resolution(
    table: MaterialTable,
    seed: u64,
    iterations: usize,
    spacings: &[f64],
) -> Result<Vec<ResolutionRun>, GprError> {
    let settings = ObjectsBenchSettings::de_reference(1, seed, table);
    let model = settings.model()?;
    let prior = settings.prior();
    let thresholds = Thresholds::de_reference();
    let truth = two_graves(0.5 * settings.template.length_m, 1.20);

    let mut experiments = Vec::with_capacity(spacings.len());
    for spacing_m in spacings {
        let (dataset, trace_count) = measure_at_spacing(&settings, &truth, *spacing_m, seed)?;
        let measurements: Vec<&Measurement> = dataset
            .radar_reflection
            .iter()
            .chain(dataset.radar_amplitude.iter())
            .chain(dataset.croque_monsieur.iter())
            .collect();
        let chain = explore_objects(
            &model,
            &prior,
            &measurements,
            &JumpSettings {
                iterations,
                burn_in: iterations / 4,
                ..JumpSettings::de_reference(seed)
            },
        )?;
        let reading = read(&chain, &model, &measurements, &thresholds);
        let window = thresholds.window_m;
        experiments.push(ResolutionRun {
            spacing_m: *spacing_m,
            trace_count,
            log_truth: state_log_posterior(&model, &prior, &truth, &measurements),
            log_best: chain.best_log_density,
            best_count: chain.best.count(),
            count_read: reading.kept_count,
            share_of_two: *reading.count_law.get(&2).unwrap_or(&0.0),
            presences: (
                presence(&chain, truth.objects[0].x_m, window),
                presence(&chain, truth.objects[1].x_m, window),
            ),
            separation_rate: chain.rate("separation"),
        });
    }
    Ok(experiments)
}

pub fn resolution_report(experiments: &[ResolutionRun]) -> String {
    let mut text = format!(
        "RESOLUTION — two burials {:.2} m apart, 20 m profile\n\n\
         spacing    | traces | log(truth)  | log(best)     | K of best     | K read | \
         p(K=2) | presences | accept. split\n",
        GRAVE_SPACING_M
    );
    for run in experiments {
        text.push_str(&format!(
            "{:>7.2} m | {:>6} | {:>11.1} | {:>13.1} | {:>13} | {:>4} | {:>5.0} % | \
             {:>3.0} % {:>3.0} % | {:>11.1} %\n",
            run.spacing_m,
            run.trace_count,
            run.log_truth,
            run.log_best,
            run.best_count,
            run.count_read,
            run.share_of_two * 100.0,
            run.presences.0 * 100.0,
            run.presences.1 * 100.0,
            run.separation_rate * 100.0
        ));
    }
    let separated: Vec<String> = experiments
        .iter()
        .filter(|run| run.separated_graves())
        .map(|run| format!("{:.2} m", run.spacing_m))
        .collect();
    text.push_str(&format!(
        "\nGraves separated (two objects read, each present): {}\n",
        if separated.is_empty() {
            "no spacing".to_string()
        } else {
            separated.join(", ")
        }
    ));
    let preferred: Vec<String> = experiments
        .iter()
        .filter(|run| run.preferred_truth())
        .map(|run| format!("{:.2} m", run.spacing_m))
        .collect();
    text.push_str(&format!(
        "The truth stops being less likely than a single object from: {}\n",
        if preferred.is_empty() {
            "no spacing tested".to_string()
        } else {
            preferred.join(", ")
        }
    ));
    text
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contribution {
    pub object: UnknownObject,
    pub gain_nats: f64,
    pub prior_cost_nats: f64,
}

impl Contribution {
    pub fn likelihood_gain_nats(&self) -> f64 {
        self.gain_nats + self.prior_cost_nats
    }
}

pub fn ablation(
    model: &FastModel,
    prior: &Prior,
    state: &State,
    measurements: &[&Measurement],
) -> Vec<Contribution> {
    let complete = state_log_posterior(model, prior, state, measurements);
    (0..state.count())
        .map(|rank| {
            let mut without = state.clone();
            let object = without.objects.remove(rank);
            let density = prior.object_density(&object);
            Contribution {
                object,
                gain_nats: complete - state_log_posterior(model, prior, &without, measurements),
                prior_cost_nats: -(prior.intensity * density).ln(),
            }
        })
        .collect()
}

pub fn ablation_report(contributions: &[Contribution]) -> String {
    let mut text = String::from(
        "  object                                 | total gain | of which likelihood | \
         prior cost\n",
    );
    for contribution in contributions {
        text.push_str(&format!(
            "  {:<14} x = {:>5.2} m, z = {:>4.2} m | {:>8.1} n | {:>16.1} n | {:>11.1} n\n",
            contribution.object.nature.label(),
            contribution.object.x_m,
            contribution.object.depth_m,
            contribution.gain_nats,
            contribution.likelihood_gain_nats(),
            contribution.prior_cost_nats
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    #[test]
    fn both_graves_are_at_right_distance() {
        let truth = two_graves(10.0, 1.20);
        assert_eq!(truth.count(), 2);
        let gap = truth.objects[1].x_m - truth.objects[0].x_m;
        assert!((gap - GRAVE_SPACING_M).abs() < 1e-12);
        for object in &truth.objects {
            assert_eq!(object.nature, Nature::Burial);
        }
    }

    #[test]
    fn tightening_traces_increases_trace_count() {
        let settings = ObjectsBenchSettings::de_reference(1, 7, table());
        let truth = two_graves(10.0, 1.20);
        let (_, wide) = measure_at_spacing(&settings, &truth, 0.83, 7).unwrap();
        let (_, tight) = measure_at_spacing(&settings, &truth, 0.20, 7).unwrap();
        assert_eq!(wide, 24);
        assert_eq!(tight, 100);
    }

    #[test]
    fn ablation_quantifies_what_an_object_brings() {
        let settings = ObjectsBenchSettings::de_reference(1, 11, table());
        let model = settings.model().unwrap();
        let prior = settings.prior();
        let truth = two_graves(10.0, 1.20);
        let (dataset, _) = measure_at_spacing(&settings, &truth, 0.83, 11).unwrap();
        let measurements: Vec<&Measurement> = dataset
            .radar_reflection
            .iter()
            .chain(dataset.croque_monsieur.iter())
            .collect();
        let contributions = ablation(&model, &prior, &truth, &measurements);
        assert_eq!(contributions.len(), 2);
        for contribution in &contributions {
            assert!(contribution.prior_cost_nats > 0.0);
            assert!(contribution.likelihood_gain_nats().is_finite());
        }
        assert!(ablation_report(&contributions).contains("burial"));
    }

    #[test]
    fn short_run_is_readable() {
        let experiments = test_resolution(table(), 3, 400, &[0.83]).expect("a resolution run");
        assert_eq!(experiments.len(), 1);
        assert_eq!(experiments[0].trace_count, 24);
        assert!(experiments[0].log_truth.is_finite());
        let ratio = resolution_report(&experiments);
        assert!(ratio.contains("RESOLUTION"));
    }
}
