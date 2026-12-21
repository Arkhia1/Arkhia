use base::error::GprError;
use base::frames::{Extent, Frame, Point3};
use base::materials::MaterialTable;
use base::measurement::Measurement;
use base::scene::{Background, InspectedSurface, Object, Scene};
use scenes::measurements::{measure, MeasurementSet, MeasurementSettings};
use scenes::sampler::Sampler;

use crate::direct::{FastModel, Template};
use crate::jumps::{explore_objects, JumpSettings};
use crate::objects::{Nature, Prior, State, UnknownBackground, UnknownObject};
use crate::reading::{read, Reading, Thresholds};
use crate::score::median;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Difficulty {
    Simple,
    Ambiguous,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObjectsCase {
    pub index: usize,
    pub seed: u64,
    pub difficulty: Difficulty,
    pub truth: State,
    pub bedrock_gap_m: f64,
    pub measurements: MeasurementSet,
}

impl ObjectsCase {
    pub fn useful_measurements(&self) -> Vec<&Measurement> {
        self.measurements
            .radar_reflection
            .iter()
            .chain(self.measurements.radar_amplitude.iter())
            .chain(self.measurements.croque_monsieur.iter())
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct ObjectsBenchSettings {
    pub count: usize,
    pub master_seed: u64,
    pub table: MaterialTable,
    pub template: Template,
    pub bedrock_gap_m: f64,
    pub ambiguous_share: f64,
    pub measurements: MeasurementSettings,
}

impl ObjectsBenchSettings {
    pub fn de_reference(count: usize, master_seed: u64, table: MaterialTable) -> Self {
        let template = Template::de_reference();
        ObjectsBenchSettings {
            count,
            master_seed,
            bedrock_gap_m: 0.30,
            ambiguous_share: 0.25,
            measurements: MeasurementSettings {
                mute_depth_m: template.mute_depth_m,
                with_amplitude: true,
                ..MeasurementSettings::fine(table.clone())
            },
            template,
            table,
        }
    }

    pub fn model(&self) -> Result<FastModel, GprError> {
        FastModel::new(
            self.table.clone(),
            self.template.clone(),
            self.measurements.radar_frequency_hz,
            self.measurements.xray_energy_mev,
            self.measurements.dose_rate_gray_per_minute,
        )
    }

    pub fn prior(&self) -> Prior {
        Prior::de_reference(&self.template)
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.count == 0 {
            return Err(GprError::MalformedFile(
                "a bench of zero cases proves nothing".to_string(),
            ));
        }
        base::error::check_fraction("ambiguous_share", self.ambiguous_share)?;
        if !self.measurements.are_fine() {
            return Err(GprError::MalformedFile(
                "the bench requires the fine model: inverting with the model that produced the \
                 data is an inverse crime"
                    .to_string(),
            ));
        }
        if !self.measurements.with_amplitude {
            return Err(GprError::MalformedFile(
                "without the amplitude, the nature of the objects would only be decided by the prior"
                    .to_string(),
            ));
        }
        self.measurements.check()
    }
}

fn simple_truth(settings: &ObjectsBenchSettings, sampler: &mut Sampler) -> State {
    let template = &settings.template;
    let background = UnknownBackground {
        porosity: sampler.between(0.25, 0.45),
        asphalt_thickness_m: sampler.between(0.08, 0.16),
    };
    let how_many = sampler.integer_between(0, 2);
    let mut objects = Vec::with_capacity(how_many);
    for rank in 0..how_many {
        let share = (rank as f64 + 0.5) / how_many.max(1) as f64;
        let x = template.length_m * (0.15 + 0.70 * share) + sampler.between(-1.0, 1.0);
        let nature = if sampler.chance(0.5) {
            Nature::Utility
        } else {
            Nature::Burial
        };
        let (low_z, high_z) = nature.depths_m();
        let (low_l, high_l) = nature.half_lengths_m();
        objects.push(UnknownObject::new(
            x,
            sampler.between(low_z + 0.1, high_z - 0.4),
            sampler.between(low_l + 0.05, high_l - 0.05),
            nature,
        ));
    }
    State {
        background,
        objects,
    }
}

fn ambiguous_truth(settings: &ObjectsBenchSettings, sampler: &mut Sampler) -> State {
    let template = &settings.template;
    let background = UnknownBackground {
        porosity: sampler.between(0.25, 0.45),
        asphalt_thickness_m: sampler.between(0.08, 0.16),
    };
    let x = template.length_m * sampler.between(0.30, 0.70);
    if sampler.chance(0.5) {
        let depth = sampler.between(0.90, 1.60);
        State {
            background,
            objects: vec![
                UnknownObject::new(x - 0.80, depth, 0.75, Nature::Burial),
                UnknownObject::new(x + 0.80, depth, 0.75, Nature::Burial),
            ],
        }
    } else {
        State {
            background,
            objects: vec![UnknownObject::new(
                x,
                sampler.between(0.80, 1.60),
                sampler.between(0.80, 1.40),
                Nature::Fill,
            )],
        }
    }
}

pub fn true_scene(
    settings: &ObjectsBenchSettings,
    truth: &State,
    bedrock_gap_m: f64,
    id: &str,
) -> Result<Scene, GprError> {
    let template = &settings.template;
    let extent = Extent::new(
        Point3::new(0.0, 0.0, -template.total_thickness_m()),
        Point3::new(template.length_m, template.width_m, 1.0),
    )?;
    let background = Background::from_layers(template.shifted_layers(
        truth.background.porosity,
        truth.background.asphalt_thickness_m,
        template.bedrock_depth_m + bedrock_gap_m,
    )?);
    let mut scene = Scene::new(
        id,
        Frame::france_example(),
        InspectedSurface::soil(),
        extent,
        background,
    )?;
    for (rank, object) in truth.objects.iter().enumerate() {
        scene.add_object(Object::new(
            &format!("true-{:02}", rank + 1),
            object.nature.object_type(),
            object.nature.geometry(object.half_length_m),
            Point3::new(object.x_m, 0.5 * template.width_m, -object.depth_m),
            object.nature.latents(),
        )?)?;
    }
    Ok(scene)
}

pub fn generate_objects_bench(
    settings: &ObjectsBenchSettings,
) -> Result<Vec<ObjectsCase>, GprError> {
    settings.check()?;
    let mut case = Vec::with_capacity(settings.count);
    for index in 0..settings.count {
        let seed = scenes::dataset::scene_seed(settings.master_seed, index);
        let mut sampler = Sampler::from_seed(seed);
        let ambiguous = settings.ambiguous_share > 0.0
            && (index as f64 % (1.0 / settings.ambiguous_share.max(1e-9))) < 1.0;
        let difficulty = if ambiguous {
            Difficulty::Ambiguous
        } else {
            Difficulty::Simple
        };
        let truth = match difficulty {
            Difficulty::Simple => simple_truth(settings, &mut sampler),
            Difficulty::Ambiguous => ambiguous_truth(settings, &mut sampler),
        };
        let bedrock_gap_m = sampler.between(-settings.bedrock_gap_m, settings.bedrock_gap_m);
        let scene = true_scene(
            settings,
            &truth,
            bedrock_gap_m,
            &format!("objects-{index:04}"),
        )?;
        let measurements = measure(&scene, &settings.measurements, seed)?;
        case.push(ObjectsCase {
            index,
            seed,
            difficulty,
            truth,
            bedrock_gap_m,
            measurements,
        });
    }
    Ok(case)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObjectsSummary {
    pub simple: usize,
    pub right_count: usize,
    pub right_count_and_slice: usize,
    pub ambiguous_ones: usize,
    pub cautious_ambiguous: usize,
    pub correct_ambiguous: usize,
    pub honest_ambiguous: usize,
    pub sure_and_false: usize,
    pub separation_rate: f64,
    pub fusion_rate: f64,
    pub duplicate_rate: f64,
    pub rejoin_rate: f64,
    pub stated_natures: usize,
    pub correct_natures: usize,
    pub false_funerary: usize,
    pub flagged_residuals: usize,
    pub readings: Vec<Reading>,
}

impl ObjectsSummary {
    pub fn right_count_share(&self) -> f64 {
        if self.simple == 0 {
            return f64::NAN;
        }
        self.right_count as f64 / self.simple as f64
    }

    pub fn caution_share(&self) -> f64 {
        if self.ambiguous_ones == 0 {
            return f64::NAN;
        }
        self.cautious_ambiguous as f64 / self.ambiguous_ones as f64
    }

    pub fn honesty_share(&self) -> f64 {
        if self.ambiguous_ones == 0 {
            return f64::NAN;
        }
        self.honest_ambiguous as f64 / self.ambiguous_ones as f64
    }

    pub fn correct_nature_share(&self) -> f64 {
        if self.stated_natures == 0 {
            return f64::NAN;
        }
        self.correct_natures as f64 / self.stated_natures as f64
    }

    pub fn ratio(&self) -> String {
        format!(
            "UNKNOWN NUMBER OF OBJECTS — bench of {} simple and {} ambiguous scenes\n\n\
             PHASE CRITERION\n\
             \x20 right number of objects, simple scenes: {} out of {} ({:.0} %) — criterion: 90 %\n\
             \x20 of which stated without reservation   : {} out of {} ({:.0} %)\n\n\
             CAUTION\n\
             \x20 ambiguous scenes: right count         : {} out of {}\n\
             \x20 ambiguous scenes: \"I don't know\"      : {} out of {}\n\
             \x20 ambiguous scenes: right OR cautious    : {} out of {} ({:.0} %)\n\
             \x20 never sure AND wrong                  : {} scene(s) out of {}\n\n\
             NATURE OF THE OBJECTS\n\
             \x20 stated natures that are right         : {} out of {} ({:.0} %)\n\
             \x20 funerary statements in error          : {}\n\
             \x20 unexplained residuals flagged         : {}\n\n\
             CHAIN HEALTH\n\
             \x20 acceptance separation / fusion        : {:.1} % / {:.1} %\n\
             \x20 acceptance duplicate / rejoin         : {:.1} % / {:.1} %\n",
            self.simple,
            self.ambiguous_ones,
            self.right_count,
            self.simple,
            self.right_count_share() * 100.0,
            self.right_count_and_slice,
            self.simple,
            if self.simple == 0 {
                f64::NAN
            } else {
                100.0 * self.right_count_and_slice as f64 / self.simple as f64
            },
            self.correct_ambiguous,
            self.ambiguous_ones,
            self.cautious_ambiguous,
            self.ambiguous_ones,
            self.honest_ambiguous,
            self.ambiguous_ones,
            self.honesty_share() * 100.0,
            self.sure_and_false,
            self.simple + self.ambiguous_ones,
            self.correct_natures,
            self.stated_natures,
            self.correct_nature_share() * 100.0,
            self.false_funerary,
            self.flagged_residuals,
            self.separation_rate * 100.0,
            self.fusion_rate * 100.0,
            self.duplicate_rate * 100.0,
            self.rejoin_rate * 100.0
        )
    }

    pub fn criterion_met(&self) -> bool {
        self.right_count_share() >= 0.90
    }
}

pub fn score_bench(
    bench: &[ObjectsCase],
    model: &FastModel,
    prior: &Prior,
    settings: &JumpSettings,
    thresholds: &Thresholds,
) -> Result<ObjectsSummary, GprError> {
    let mut summary = ObjectsSummary {
        simple: 0,
        right_count: 0,
        right_count_and_slice: 0,
        ambiguous_ones: 0,
        cautious_ambiguous: 0,
        correct_ambiguous: 0,
        honest_ambiguous: 0,
        sure_and_false: 0,
        separation_rate: f64::NAN,
        fusion_rate: f64::NAN,
        duplicate_rate: f64::NAN,
        rejoin_rate: f64::NAN,
        stated_natures: 0,
        correct_natures: 0,
        false_funerary: 0,
        flagged_residuals: 0,
        readings: Vec::with_capacity(bench.len()),
    };
    let mut separation_rate = Vec::with_capacity(bench.len());
    let mut fusion_rate = Vec::with_capacity(bench.len());
    let mut duplicate_rate = Vec::with_capacity(bench.len());
    let mut rejoin_rate = Vec::with_capacity(bench.len());

    for case in bench {
        let measurements = case.useful_measurements();
        let case_settings = JumpSettings {
            seed: settings.seed ^ case.seed,
            ..*settings
        };
        let chain = explore_objects(model, prior, &measurements, &case_settings)?;
        let reading = read(&chain, model, &measurements, thresholds);
        separation_rate.push(chain.rate("separation"));
        fusion_rate.push(chain.rate("fusion"));
        duplicate_rate.push(chain.rate("duplicate"));
        rejoin_rate.push(chain.rate("rejoin"));

        let correct = reading.kept_count == case.truth.count();
        let cautious = reading.undecided_on_count
            || reading.objects.iter().any(|object| object.undecided)
            || reading.unexplained_residual;
        if !correct && !cautious {
            summary.sure_and_false += 1;
        }
        match case.difficulty {
            Difficulty::Simple => {
                summary.simple += 1;
                if correct {
                    summary.right_count += 1;
                    if !reading.undecided_on_count {
                        summary.right_count_and_slice += 1;
                    }
                }
            }
            Difficulty::Ambiguous => {
                summary.ambiguous_ones += 1;
                if correct {
                    summary.correct_ambiguous += 1;
                }
                if cautious {
                    summary.cautious_ambiguous += 1;
                }
                if correct || cautious {
                    summary.honest_ambiguous += 1;
                }
            }
        }

        if reading.unexplained_residual {
            summary.flagged_residuals += 1;
        }
        for object in &reading.objects {
            if object.undecided {
                continue;
            }
            let Some((nature, _)) = object.most_likely_nature() else {
                continue;
            };
            summary.stated_natures += 1;
            let close = case
                .truth
                .objects
                .iter()
                .filter(|is_true| (is_true.x_m - object.x_m).abs() <= 1.5)
                .min_by(|one, two| {
                    (one.x_m - object.x_m)
                        .abs()
                        .total_cmp(&(two.x_m - object.x_m).abs())
                });
            match close {
                Some(is_true) if is_true.nature == nature => summary.correct_natures += 1,
                _ => {
                    if nature.is_funerary()
                        && !case
                            .truth
                            .objects
                            .iter()
                            .any(|is_true| is_true.nature.is_funerary())
                    {
                        summary.false_funerary += 1;
                    }
                }
            }
        }
        summary.readings.push(reading);
    }
    summary.separation_rate = median(&separation_rate);
    summary.fusion_rate = median(&fusion_rate);
    summary.duplicate_rate = median(&duplicate_rate);
    summary.rejoin_rate = median(&rejoin_rate);
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    fn settings(count: usize) -> ObjectsBenchSettings {
        ObjectsBenchSettings::de_reference(count, 2077, table())
    }

    #[test]
    fn bench_is_reproducible() {
        assert_eq!(
            generate_objects_bench(&settings(3)).unwrap(),
            generate_objects_bench(&settings(3)).unwrap()
        );
    }

    #[test]
    fn bench_mixes_simple_and_ambiguous_scenes() {
        let bench = generate_objects_bench(&settings(8)).unwrap();
        let simple = bench
            .iter()
            .filter(|case| case.difficulty == Difficulty::Simple)
            .count();
        let ambiguous_ones = bench.len() - simple;
        assert_eq!(ambiguous_ones, 2, "one quarter of eight scenes");
        assert_eq!(simple, 6);
        for case in bench
            .iter()
            .filter(|case| case.difficulty == Difficulty::Ambiguous)
        {
            let natures: Vec<Nature> = case
                .truth
                .objects
                .iter()
                .map(|object| object.nature)
                .collect();
            assert!(
                natures == vec![Nature::Burial, Nature::Burial] || natures == vec![Nature::Fill],
                "{natures:?}"
            );
        }
    }

    #[test]
    fn amplitude_is_measured_and_the_bench_requires_it() {
        let bench = generate_objects_bench(&settings(2)).unwrap();
        assert!(bench[0].measurements.radar_amplitude.is_some());
        assert!(bench[0].useful_measurements().len() >= 2);
        let without = ObjectsBenchSettings {
            measurements: MeasurementSettings {
                with_amplitude: false,
                ..settings(2).measurements
            },
            ..settings(2)
        };
        let error_est = generate_objects_bench(&without).unwrap_err();
        assert!(error_est.to_string().contains("amplitude"), "{error_est}");
    }

    #[test]
    fn empty_scene_is_a_valid_case() {
        let settings = settings(1);
        let empty = State::empty(UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        });
        let scene = true_scene(&settings, &empty, 0.0, "test").unwrap();
        assert_eq!(scene.objects.len(), 0);
        assert!(scene.check().is_ok());
    }

    #[test]
    fn engine_recovers_count_on_simple_scenes() {
        let settings = ObjectsBenchSettings {
            ambiguous_share: 0.0,
            ..ObjectsBenchSettings::de_reference(3, 2077, table())
        };
        let bench = generate_objects_bench(&settings).unwrap();
        let summary = score_bench(
            &bench,
            &settings.model().unwrap(),
            &settings.prior(),
            &JumpSettings {
                iterations: 2_000,
                burn_in: 500,
                ..JumpSettings::de_reference(2077)
            },
            &Thresholds::de_reference(),
        )
        .unwrap();
        assert_eq!(summary.simple, 3);
        assert!(
            summary.right_count >= 2,
            "{} out of 3: {}",
            summary.right_count,
            summary.ratio()
        );
        assert_eq!(summary.false_funerary, 0);
    }

    #[test]
    fn honesty_does_not_double_count_scenes_both_correct_and_cautious() {
        let summary = ObjectsSummary {
            simple: 0,
            right_count: 0,
            right_count_and_slice: 0,
            ambiguous_ones: 4,
            cautious_ambiguous: 3,
            correct_ambiguous: 3,
            honest_ambiguous: 3,
            sure_and_false: 1,
            separation_rate: f64::NAN,
            fusion_rate: f64::NAN,
            duplicate_rate: f64::NAN,
            rejoin_rate: f64::NAN,
            stated_natures: 0,
            correct_natures: 0,
            false_funerary: 0,
            flagged_residuals: 0,
            readings: Vec::new(),
        };
        assert!((summary.honesty_share() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn empty_summary_claims_nothing() {
        let summary = ObjectsSummary {
            simple: 0,
            right_count: 0,
            right_count_and_slice: 0,
            ambiguous_ones: 0,
            cautious_ambiguous: 0,
            correct_ambiguous: 0,
            honest_ambiguous: 0,
            sure_and_false: 0,
            separation_rate: f64::NAN,
            fusion_rate: f64::NAN,
            duplicate_rate: f64::NAN,
            rejoin_rate: f64::NAN,
            stated_natures: 0,
            correct_natures: 0,
            false_funerary: 0,
            flagged_residuals: 0,
            readings: Vec::new(),
        };
        assert!(summary.right_count_share().is_nan());
        assert!(summary.caution_share().is_nan());
        assert!(summary.honesty_share().is_nan());
        assert!(!summary.criterion_met());
    }
}
