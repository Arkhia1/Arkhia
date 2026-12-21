use std::collections::BTreeMap;

use base::likelihood::NoiseLikelihood;
use base::measurement::Measurement;
use serde::{Deserialize, Serialize};

use crate::direct::FastModel;
use crate::jumps::ObjectsChain;
use crate::objects::{Nature, State};
use crate::score::median;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    pub count_share: f64,
    pub nature_probability: f64,
    pub stated_presence: f64,
    pub noted_presence: f64,
    pub median_residual: f64,
    pub level: f64,
    pub window_m: f64,
}

impl Thresholds {
    pub fn de_reference() -> Self {
        Thresholds {
            count_share: 0.50,
            nature_probability: 0.60,
            stated_presence: 0.50,
            noted_presence: 0.20,
            median_residual: 2.0,
            level: 0.90,
            window_m: 0.50,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundObject {
    pub x_m: f64,
    pub x_interval_m: (f64, f64),
    pub depth_m: f64,
    pub depth_interval_m: (f64, f64),
    pub half_length_m: f64,
    pub presence: f64,
    pub natures: Vec<(Nature, f64)>,
    pub undecided: bool,
}

impl FoundObject {
    pub fn most_likely_nature(&self) -> Option<(Nature, f64)> {
        self.natures.first().copied()
    }

    pub fn conclusion(&self) -> String {
        let position = format!(
            "x = {:.2} m [{:.2} ; {:.2}], depth {:.2} m [{:.2} ; {:.2}], presence {:.0} %",
            self.x_m,
            self.x_interval_m.0,
            self.x_interval_m.1,
            self.depth_m,
            self.depth_interval_m.0,
            self.depth_interval_m.1,
            self.presence * 100.0
        );
        match self.most_likely_nature() {
            Some((nature, share)) if !self.undecided => {
                format!("{position} — {} ({:.0} %)", nature.label(), share * 100.0)
            }
            Some((nature, share)) => format!(
                "{position} — I DON'T KNOW: at best {} at {:.0} %",
                nature.label(),
                share * 100.0
            ),
            None => format!("{position} — I DON'T KNOW: no hypothesis"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    pub count_law: BTreeMap<usize, f64>,
    pub kept_count: usize,
    pub confidence_in_count: f64,
    pub undecided_on_count: bool,
    pub objects: Vec<FoundObject>,
    pub median_residual: f64,
    pub unexplained_residual: bool,
    pub thresholds: Thresholds,
}

impl Reading {
    pub fn ratio(&self) -> String {
        let mut text = format!(
            "Number of objects: {} ({:.0} % of the samples)",
            self.kept_count,
            self.confidence_in_count * 100.0
        );
        if self.undecided_on_count {
            text.push_str(" — I DON'T KNOW: the count is not decided");
        }
        text.push('\n');
        let law: Vec<String> = self
            .count_law
            .iter()
            .filter(|(_, share)| **share >= 0.01)
            .map(|(count, share)| format!("{count} : {:.0} %", share * 100.0))
            .collect();
        text.push_str(&format!("  count law — {}\n", law.join(", ")));
        for (rank, object) in self.objects.iter().enumerate() {
            text.push_str(&format!(
                "  object {} : {}\n",
                rank + 1,
                object.conclusion()
            ));
        }
        text.push_str(&format!(
            "Median residual of the best state: {:.2} standard deviation{}\n",
            self.median_residual,
            if self.unexplained_residual {
                " — UNKNOWN: something is not explained"
            } else {
                ""
            }
        ));
        text
    }

    pub fn funerary_objects(&self) -> Vec<&FoundObject> {
        self.objects
            .iter()
            .filter(|object| {
                !object.undecided
                    && object
                        .most_likely_nature()
                        .map(|(nature, _)| nature.is_funerary())
                        .unwrap_or(false)
            })
            .collect()
    }
}

fn quantile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|one, two| one.total_cmp(two));
    let rank = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    let share = rank - low as f64;
    sorted[low] * (1.0 - share) + sorted[high] * share
}

fn median_residual(model: &FastModel, state: &State, measurements: &[&Measurement]) -> f64 {
    let Ok(scene) = model.state_scene(state) else {
        return f64::INFINITY;
    };
    let mut residuals = Vec::new();
    for measurement in measurements {
        let Ok(prediction) = model.predict_on(&scene, measurement) else {
            return f64::INFINITY;
        };
        for (observed, predicted) in measurement.data.values.iter().zip(prediction.values.iter()) {
            let noise =
                model
                    .budget()
                    .inflate(&measurement.noise, measurement.sensor.physics, *predicted);
            let sigma = NoiseLikelihood { noise }.noise.std_dev_at_point(*predicted);
            if sigma > 0.0 {
                residuals.push(((observed - predicted) / sigma).abs());
            }
        }
    }
    if residuals.is_empty() {
        return f64::NAN;
    }
    median(&residuals)
}

pub fn presence(chain: &ObjectsChain, center: f64, half_window: f64) -> f64 {
    if chain.samples.is_empty() {
        return f64::NAN;
    }
    let how_many = chain
        .samples
        .iter()
        .filter(|state| {
            state
                .objects
                .iter()
                .any(|object| (object.x_m - center).abs() <= half_window)
        })
        .count();
    how_many as f64 / chain.samples.len() as f64
}

fn cluster(chain: &ObjectsChain, thresholds: &Thresholds) -> Vec<f64> {
    let positions: Vec<f64> = chain
        .samples
        .iter()
        .flat_map(|state| state.objects.iter().map(|object| object.x_m))
        .collect();
    if positions.is_empty() {
        return Vec::new();
    }
    let low = positions.iter().cloned().fold(f64::INFINITY, f64::min);
    let high = positions.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let step = thresholds.window_m;
    let cells = ((high - low) / step).ceil() as usize + 1;

    let mut candidates: Vec<(f64, f64)> = Vec::new();
    for cell in 0..cells {
        let center = low + cell as f64 * step;
        let presence = presence(chain, center, thresholds.window_m);
        if presence >= thresholds.noted_presence {
            candidates.push((center, presence));
        }
    }
    candidates.sort_by(|one, two| two.1.total_cmp(&one.1));
    let mut n_retained: Vec<f64> = Vec::new();
    for (center, _) in candidates {
        if n_retained
            .iter()
            .all(|kept| (kept - center).abs() > 2.0 * thresholds.window_m)
        {
            n_retained.push(center);
        }
    }
    n_retained
}

pub fn read(
    chain: &ObjectsChain,
    model: &FastModel,
    measurements: &[&Measurement],
    thresholds: &Thresholds,
) -> Reading {
    let count_law = chain.count_law();
    let remainder = (1.0 - thresholds.level) / 2.0;

    let mut objects: Vec<FoundObject> = Vec::new();
    for center in cluster(chain, thresholds) {
        let presence = presence(chain, center, thresholds.window_m);
        let nearby: Vec<_> = chain
            .samples
            .iter()
            .flat_map(|state| state.objects.iter())
            .filter(|object| (object.x_m - center).abs() <= thresholds.window_m)
            .collect();
        if nearby.is_empty() {
            continue;
        }
        let positions: Vec<f64> = nearby.iter().map(|object| object.x_m).collect();
        let depths: Vec<f64> = nearby.iter().map(|object| object.depth_m).collect();
        let lengths: Vec<f64> = nearby.iter().map(|object| object.half_length_m).collect();

        let mut counts: BTreeMap<Nature, usize> = BTreeMap::new();
        for object in &nearby {
            *counts.entry(object.nature).or_insert(0) += 1;
        }
        let total = nearby.len() as f64;
        let mut natures: Vec<(Nature, f64)> = counts
            .into_iter()
            .map(|(nature, how_many)| (nature, how_many as f64 / total))
            .collect();
        natures.sort_by(|one, two| two.1.total_cmp(&one.1));
        let decided_nature = natures
            .first()
            .map(|(_, share)| *share >= thresholds.nature_probability)
            .unwrap_or(false);

        objects.push(FoundObject {
            x_m: quantile(&positions, 0.5),
            x_interval_m: (
                quantile(&positions, remainder),
                quantile(&positions, 1.0 - remainder),
            ),
            depth_m: quantile(&depths, 0.5),
            depth_interval_m: (
                quantile(&depths, remainder),
                quantile(&depths, 1.0 - remainder),
            ),
            half_length_m: quantile(&lengths, 0.5),
            presence,
            natures,
            undecided: presence < thresholds.stated_presence || !decided_nature,
        });
    }

    objects.sort_by(|one, two| {
        let rank = |object: &FoundObject| match object.most_likely_nature() {
            Some((Nature::Utility, _)) if !object.undecided => 0,
            _ => 1,
        };
        rank(one).cmp(&rank(two)).then(one.x_m.total_cmp(&two.x_m))
    });

    let kept_count = objects
        .iter()
        .filter(|object| object.presence >= thresholds.stated_presence)
        .count();
    let confidence = *count_law.get(&kept_count).unwrap_or(&0.0);
    let doubtful_cluster = objects
        .iter()
        .any(|object| object.presence < thresholds.stated_presence);

    let residual = median_residual(model, &chain.best, measurements);
    let explained = residual <= thresholds.median_residual;
    Reading {
        count_law,
        kept_count,
        confidence_in_count: confidence,
        undecided_on_count: confidence < thresholds.count_share || doubtful_cluster,
        objects,
        median_residual: residual,
        unexplained_residual: !explained,
        thresholds: *thresholds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Template;
    use crate::experiments::reference_model;
    use crate::jumps::{explore_objects, JumpSettings};
    use crate::objects::{Prior, UnknownBackground, UnknownObject};

    fn background() -> UnknownBackground {
        UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        }
    }

    fn hand_chain(states: Vec<State>) -> ObjectsChain {
        let best = states[0].clone();
        ObjectsChain {
            samples: states,
            tried: BTreeMap::new(),
            accepted_moves: BTreeMap::new(),
            best,
            best_log_density: 0.0,
            first_reached: BTreeMap::new(),
            exact_evaluations: 0,
            computed_profiles: 0,
        }
    }

    #[test]
    fn decided_count_is_stated_without_reservation() {
        let state = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let chain = hand_chain(vec![state; 20]);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert_eq!(reading.kept_count, 1);
        assert_eq!(reading.confidence_in_count, 1.0);
        assert!(!reading.undecided_on_count);
        assert_eq!(reading.objects.len(), 1);
        assert_eq!(
            reading.objects[0].most_likely_nature(),
            Some((Nature::Burial, 1.0))
        );
        assert!(!reading.objects[0].undecided);
        assert_eq!(reading.funerary_objects().len(), 1);
    }

    #[test]
    fn split_count_makes_it_say_i_do_not_know() {
        let one = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let two = State {
            background: background(),
            objects: vec![
                UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial),
                UnknownObject::new(15.0, 0.80, 0.20, Nature::Utility),
            ],
        };
        let three = State {
            background: background(),
            objects: vec![
                UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial),
                UnknownObject::new(15.0, 0.80, 0.20, Nature::Utility),
                UnknownObject::new(5.0, 0.80, 0.20, Nature::Utility),
            ],
        };
        let mut states = vec![one; 7];
        states.extend(vec![two; 7]);
        states.extend(vec![three; 6]);
        let chain = hand_chain(states);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert!(reading.undecided_on_count);
        assert!(reading.ratio().contains("I DON'T KNOW"));
    }

    #[test]
    fn split_nature_makes_it_say_i_do_not_know() {
        let burial = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let fill = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Fill)],
        };
        let mut states = vec![burial; 11];
        states.extend(vec![fill; 9]);
        let chain = hand_chain(states);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert!(!reading.undecided_on_count);
        assert!(
            reading.objects[0].undecided,
            "{:?}",
            reading.objects[0].natures
        );
        assert!(reading.objects[0].conclusion().contains("I DON'T KNOW"));
        assert!(reading.funerary_objects().is_empty());
    }

    #[test]
    fn utilities_are_published_first() {
        let state = State {
            background: background(),
            objects: vec![
                UnknownObject::new(3.0, 1.20, 1.00, Nature::Burial),
                UnknownObject::new(15.0, 0.80, 0.20, Nature::Utility),
            ],
        };
        let chain = hand_chain(vec![state; 20]);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert_eq!(
            reading.objects[0].most_likely_nature().unwrap().0,
            Nature::Utility
        );
    }

    #[test]
    fn two_objects_keep_their_order_and_do_not_mix() {
        let one_way = State {
            background: background(),
            objects: vec![
                UnknownObject::new(4.0, 1.20, 1.00, Nature::Burial),
                UnknownObject::new(16.0, 0.80, 0.20, Nature::Utility),
            ],
        };
        let in_other = State {
            background: background(),
            objects: vec![
                UnknownObject::new(16.0, 0.80, 0.20, Nature::Utility),
                UnknownObject::new(4.0, 1.20, 1.00, Nature::Burial),
            ],
        };
        let mut states = vec![one_way; 10];
        states.extend(vec![in_other; 10]);
        let chain = hand_chain(states);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert_eq!(reading.objects.len(), 2);
        for object in &reading.objects {
            assert!(!object.undecided, "{:?}", object.natures);
        }
    }

    #[test]
    fn without_measurement_residual_is_not_a_judgment() {
        let chain = hand_chain(vec![State::empty(background()); 5]);
        let model = reference_model(Template::de_reference());
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert!(reading.median_residual.is_nan());
        assert!(reading.unexplained_residual);
    }

    #[test]
    fn real_chain_is_readable() {
        let model = reference_model(Template::de_reference());
        let prior = Prior::de_reference(&Template::de_reference());
        let chain = explore_objects(&model, &prior, &[], &JumpSettings::fast_ones(3)).unwrap();
        let reading = read(&chain, &model, &[], &Thresholds::de_reference());
        assert!(reading.count_law.values().sum::<f64>() > 0.99);
        assert!(!reading.ratio().is_empty());
    }
}
