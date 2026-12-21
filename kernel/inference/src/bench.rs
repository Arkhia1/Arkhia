use base::error::GprError;
use base::frames::{Extent, Frame, Point3};
use base::materials::MaterialTable;
use base::scene::{Background, InspectedSurface, Scene};
use scenes::measurements::{measure, MeasurementSet, MeasurementSettings};
use scenes::sampler::Sampler;

use crate::direct::{FastModel, Template};
use crate::parameters::{Bounds, Parameters};

#[derive(Debug, Clone)]
pub struct BenchSettings {
    pub count: usize,
    pub master_seed: u64,
    pub table: MaterialTable,
    pub template: Template,
    pub bedrock_gap_m: f64,
    pub asphalt_gap_m: f64,
    pub measurements: MeasurementSettings,
}

impl BenchSettings {
    pub fn de_reference(count: usize, master_seed: u64, table: MaterialTable) -> Self {
        BenchSettings {
            count,
            master_seed,
            bedrock_gap_m: 0.30,
            asphalt_gap_m: 0.04,
            measurements: MeasurementSettings {
                mute_depth_m: Template::de_reference().mute_depth_m,
                ..MeasurementSettings::fine(table.clone())
            },
            template: Template::de_reference(),
            table,
        }
    }

    pub fn prior_bounds(&self) -> Bounds {
        let length = self.template.length_m;
        Bounds {
            low: Parameters::new(0.25 * length, 0.60, 0.25, 0.12 - self.asphalt_gap_m)
                .with_bedrock(self.template.bedrock_depth_m - self.bedrock_gap_m),
            high: Parameters::new(0.75 * length, 2.00, 0.45, 0.12 + self.asphalt_gap_m)
                .with_common_shares(1.0, 1.0)
                .with_bedrock(self.template.bedrock_depth_m + self.bedrock_gap_m),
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

    pub fn check(&self) -> Result<(), GprError> {
        if self.count == 0 {
            return Err(GprError::MalformedFile(
                "a bench of zero cases proves nothing".to_string(),
            ));
        }
        base::error::check_strictly_positive("bedrock_gap_m", self.bedrock_gap_m)?;
        base::error::check_strictly_positive("asphalt_gap_m", self.asphalt_gap_m)?;
        if self.measurements.mute_depth_m != self.template.mute_depth_m {
            return Err(GprError::MalformedFile(
                "the window under the roadway must be the same on the data and in the \
                 model"
                    .to_string(),
            ));
        }
        if !self.measurements.are_fine() {
            return Err(GprError::MalformedFile(
                "the bench requires the fine model: inverting with the model that produced the \
                 data is an inverse crime"
                    .to_string(),
            ));
        }
        self.measurements.check()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceCase {
    pub index: usize,
    pub seed: u64,
    pub truth: Parameters,
    pub bedrock_gap_m: f64,
    pub measurements: MeasurementSet,
}

impl EvidenceCase {
    pub fn carries_both_radars(&self) -> bool {
        self.measurements.radar_reflection.is_some() && self.measurements.croque_monsieur.is_some()
    }
}

pub fn drawn_truth(settings: &BenchSettings, sampler: &mut Sampler) -> Parameters {
    let template = &settings.template;
    Parameters::new(
        sampler.between(0.25 * template.length_m, 0.75 * template.length_m),
        sampler.between(0.60, 2.00),
        sampler.between(0.25, 0.45),
        sampler.between(0.12 - settings.asphalt_gap_m, 0.12 + settings.asphalt_gap_m),
    )
}

pub fn true_scene(
    settings: &BenchSettings,
    truth: &Parameters,
    bedrock_gap_m: f64,
    id: &str,
) -> Result<Scene, GprError> {
    let template = &settings.template;
    let extent = Extent::new(
        Point3::new(0.0, 0.0, -template.total_thickness_m()),
        Point3::new(template.length_m, template.width_m, 1.0),
    )?;
    let background = Background::from_layers(template.shifted_layers(
        truth.porosity,
        truth.asphalt_thickness_m,
        template.bedrock_depth_m + bedrock_gap_m,
    )?);
    let mut scene = Scene::new(
        id,
        Frame::france_example(),
        InspectedSurface::soil(),
        extent,
        background,
    )?;
    scene.add_object(template.target(truth)?)?;
    Ok(scene)
}

pub fn generate_bench(settings: &BenchSettings) -> Result<Vec<EvidenceCase>, GprError> {
    generate_bench_between(settings, 0, settings.count)
}

pub fn generate_bench_between(
    settings: &BenchSettings,
    start: usize,
    end: usize,
) -> Result<Vec<EvidenceCase>, GprError> {
    settings.check()?;
    let end = end.min(settings.count);
    let mut case = Vec::with_capacity(end.saturating_sub(start));
    for index in start..end {
        let seed = scenes::dataset::scene_seed(settings.master_seed, index);
        let mut sampler = Sampler::from_seed(seed);
        let truth = drawn_truth(settings, &mut sampler);
        let bedrock_gap_m = sampler.between(-settings.bedrock_gap_m, settings.bedrock_gap_m);
        let scene = true_scene(
            settings,
            &truth,
            bedrock_gap_m,
            &format!("evidence-{index:04}"),
        )?;
        let measurements = measure(&scene, &settings.measurements, seed)?;
        let bedrock = settings.template.bedrock_depth_m + bedrock_gap_m;
        case.push(EvidenceCase {
            index,
            seed,
            truth: truth.with_bedrock(bedrock),
            bedrock_gap_m,
            measurements,
        });
    }
    Ok(case)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::table;

    fn settings(count: usize) -> BenchSettings {
        BenchSettings::de_reference(count, 2077, table())
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn bench_truth_is_drawn_from_its_prior() {
        let settings = settings(200);
        let bounds = settings.prior_bounds();
        bounds.check().unwrap();
        for case in generate_bench_between(&settings, 0, 200).unwrap() {
            assert!(bounds.contains(&case.truth), "{:?}", case.truth);
        }
    }

    #[test]
    fn bench_cut_into_slices_gives_whole_bench() {
        let integer = generate_bench(&settings(5)).unwrap();
        let mut slices = generate_bench_between(&settings(5), 0, 2).unwrap();
        slices.extend(generate_bench_between(&settings(5), 2, 9).unwrap());
        assert_eq!(slices, integer);
    }

    #[test]
    fn bench_is_reproducible() {
        assert_eq!(
            generate_bench(&settings(3)).unwrap(),
            generate_bench(&settings(3)).unwrap()
        );
    }

    #[test]
    fn true_scene_places_bedrock_elsewhere_than_fast_model() {
        let settings = settings(1);
        let truth = Parameters::new(10.0, 1.2, 0.35, 0.12);
        let true_value = true_scene(&settings, &truth, 0.25, "test").unwrap();
        let fast = settings.model().unwrap().scene(&truth).unwrap();
        assert_eq!(true_value.background.layers.len(), 4);
        assert_eq!(fast.background.layers.len(), 4);
        assert!(
            (true_value.background.layers[2].thickness_m
                - fast.background.layers[2].thickness_m
                - 0.25)
                .abs()
                < 1e-12
        );
        assert_eq!(true_value.background.layers[0].thickness_m, 0.12);
        assert!(
            (true_value.background.total_thickness_m() - fast.background.total_thickness_m()).abs()
                < 1e-12
        );
        assert_eq!(true_value.objects[0].center, fast.objects[0].center);
    }

    #[test]
    fn bedrock_gap_changes_from_scene_to_scene() {
        let bench = generate_bench(&settings(6)).unwrap();
        let gaps: Vec<f64> = bench.iter().map(|case| case.bedrock_gap_m).collect();
        assert!(gaps.iter().any(|gap| gap.abs() > 0.05));
        assert!(gaps.iter().all(|gap| gap.abs() <= 0.30));
        assert!(gaps.windows(2).any(|pair| pair[0] != pair[1]));
    }

    #[test]
    fn window_must_be_same_on_both_sides() {
        let bad = BenchSettings {
            measurements: MeasurementSettings {
                mute_depth_m: 0.0,
                ..MeasurementSettings::fine(table())
            },
            ..settings(1)
        };
        let error_est = generate_bench(&bad).unwrap_err();
        assert!(error_est.to_string().contains("the same"), "{error_est}");
    }

    #[test]
    fn bench_data_are_not_fast_model_data() {
        let settings = settings(1);
        let case = generate_bench(&settings).unwrap();
        let model = settings.model().unwrap();
        let measurement = case[0]
            .measurements
            .radar_reflection
            .as_ref()
            .expect("the reflection radar must see something");
        let predicted = model.predict(&case[0].truth, measurement).unwrap();
        assert_ne!(measurement.data.values, predicted.values);
    }

    #[test]
    fn bench_with_fast_model_is_rejected() {
        let settings = settings(2);
        let bad = BenchSettings {
            measurements: MeasurementSettings {
                mute_depth_m: settings.template.mute_depth_m,
                ..MeasurementSettings::defaults(table())
            },
            ..settings
        };
        let error_est = generate_bench(&bad).unwrap_err();
        assert!(
            error_est.to_string().contains("inverse crime"),
            "{error_est}"
        );
    }

    #[test]
    fn bench_without_case_is_rejected() {
        assert!(generate_bench(&settings(0)).is_err());
    }

    #[test]
    fn drawn_truths_stay_within_prior_bounds() {
        let bounds = crate::parameters::Bounds::de_reference();
        for case in generate_bench(&settings(6)).unwrap() {
            assert!(bounds.contains(&case.truth), "{:?}", case.truth);
        }
    }
}
