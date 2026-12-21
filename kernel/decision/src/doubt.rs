use base::error::GprError;
use inference::jumps::ObjectsChain;
use inference::objects::{Nature, State};
use serde::{Deserialize, Serialize};

pub const ZONE_WIDTH_M: f64 = 2.0;

pub fn entropy(probability: f64) -> f64 {
    let p = probability.clamp(0.0, 1.0);
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    pub start_m: f64,
    pub end_m: f64,
    pub funerary_probability: f64,
    pub mean_objects: f64,
}

impl Zone {
    pub fn doubt_bits(&self) -> f64 {
        entropy(self.funerary_probability)
    }

    pub fn middle_m(&self) -> f64 {
        0.5 * (self.start_m + self.end_m)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub zones: Vec<Zone>,
    pub samples: usize,
}

impl Report {
    pub fn doubt_bits(&self) -> f64 {
        self.zones.iter().map(|zone| zone.doubt_bits()).sum()
    }

    pub fn uncertainty(&self, zone: &Zone) -> f64 {
        if self.samples == 0 {
            return f64::NAN;
        }
        (zone.funerary_probability * (1.0 - zone.funerary_probability) / self.samples as f64).sqrt()
    }

    pub fn most_doubtful_zone(&self) -> Option<&Zone> {
        self.zones
            .iter()
            .max_by(|one, two| one.doubt_bits().total_cmp(&two.doubt_bits()))
    }

    pub fn text(&self) -> String {
        let mut text = format!(
            "PER-ZONE REPORT — {} samples, total doubt {:.2} bits\n\n\
             zone                 | P(burial)    | uncertainty | mean objects  | doubt\n",
            self.samples,
            self.doubt_bits()
        );
        for zone in &self.zones {
            text.push_str(&format!(
                "{:>6.1} to {:>5.1} m | {:>10.0} % | {:>9.0} % | {:>13.2} | {:>5.2} bit\n",
                zone.start_m,
                zone.end_m,
                zone.funerary_probability * 100.0,
                self.uncertainty(zone) * 100.0,
                zone.mean_objects,
                zone.doubt_bits()
            ));
        }
        text.push_str(
            "\nA 50 % probability is worth one bit of doubt: that is the zone where one more \
             measurement\nbrings the most. Zero and one hundred percent cost nothing.\n",
        );
        text
    }
}

pub fn report(chain: &ObjectsChain, length_m: f64, margin_m: f64) -> Result<Report, GprError> {
    if chain.samples.is_empty() {
        return Err(GprError::MalformedFile(
            "a chain without samples says nothing".to_string(),
        ));
    }
    let useful = length_m - 2.0 * margin_m;
    if useful <= 0.0 {
        return Err(GprError::out_of_domain(
            "margin_m",
            margin_m,
            "a margin that leaves room in the profile",
        ));
    }
    let how_many = (useful / ZONE_WIDTH_M).round().max(1.0) as usize;
    let width = useful / how_many as f64;
    let total = chain.samples.len() as f64;

    let mut zones = Vec::with_capacity(how_many);
    for rank in 0..how_many {
        let start_m = margin_m + rank as f64 * width;
        let end_m = start_m + width;
        let within = |state: &State, funerary_only: bool| {
            state
                .objects
                .iter()
                .filter(|object| {
                    object.x_m >= start_m
                        && object.x_m < end_m
                        && (!funerary_only || object.nature.is_funerary())
                })
                .count()
        };
        let with_funerary = chain
            .samples
            .iter()
            .filter(|state| within(state, true) > 0)
            .count();
        let objects: usize = chain.samples.iter().map(|state| within(state, false)).sum();
        zones.push(Zone {
            start_m,
            end_m,
            funerary_probability: with_funerary as f64 / total,
            mean_objects: objects as f64 / total,
        });
    }
    Ok(Report {
        zones,
        samples: chain.samples.len(),
    })
}

pub fn funerary_natures() -> Vec<Nature> {
    Nature::every()
        .into_iter()
        .filter(|nature| nature.is_funerary())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference::objects::{UnknownBackground, UnknownObject};
    use std::collections::BTreeMap;

    fn background() -> UnknownBackground {
        UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        }
    }

    fn chain(states: Vec<State>) -> ObjectsChain {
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
    fn entropy_is_one_bit_at_fifty_percent() {
        assert!((entropy(0.5) - 1.0).abs() < 1e-12);
        assert_eq!(entropy(0.0), 0.0);
        assert_eq!(entropy(1.0), 0.0);
        assert!((entropy(0.2) - entropy(0.8)).abs() < 1e-12);
        assert!(entropy(0.2) > 0.0 && entropy(0.2) < 1.0);
    }

    #[test]
    fn certainty_leaves_no_doubt() {
        let state = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.2, 1.0, Nature::Burial)],
        };
        let ratio = report(&chain(vec![state; 50]), 20.0, 1.0).unwrap();
        let zone = ratio
            .zones
            .iter()
            .find(|zone| zone.start_m <= 10.0 && zone.end_m > 10.0)
            .unwrap();
        assert_eq!(zone.funerary_probability, 1.0);
        assert_eq!(zone.doubt_bits(), 0.0);
        assert_eq!(ratio.doubt_bits(), 0.0);
    }

    #[test]
    fn hesitation_costs_one_bit() {
        let with = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 1.2, 1.0, Nature::Burial)],
        };
        let without = State::empty(background());
        let mut states = vec![with; 25];
        states.extend(vec![without; 25]);
        let ratio = report(&chain(states), 20.0, 1.0).unwrap();
        assert!((ratio.doubt_bits() - 1.0).abs() < 0.01, "{ratio:?}");
        let doubtful = ratio.most_doubtful_zone().unwrap();
        assert!(doubtful.start_m <= 10.0 && doubtful.end_m > 10.0);
        assert!(ratio.text().contains("total doubt"));
    }

    #[test]
    fn utility_does_not_count_as_burial() {
        let state = State {
            background: background(),
            objects: vec![UnknownObject::new(10.0, 0.8, 0.2, Nature::Utility)],
        };
        let ratio = report(&chain(vec![state; 40]), 20.0, 1.0).unwrap();
        assert_eq!(ratio.doubt_bits(), 0.0);
        for zone in &ratio.zones {
            assert_eq!(zone.funerary_probability, 0.0);
        }
        let occupied = ratio
            .zones
            .iter()
            .find(|zone| zone.start_m <= 10.0 && zone.end_m > 10.0)
            .unwrap();
        assert!((occupied.mean_objects - 1.0).abs() < 1e-12);
        assert_eq!(funerary_natures().len(), 2);
    }

    #[test]
    fn empty_chain_is_rejected() {
        let empty = ObjectsChain {
            samples: Vec::new(),
            tried: BTreeMap::new(),
            accepted_moves: BTreeMap::new(),
            best: State::empty(background()),
            best_log_density: 0.0,
            first_reached: BTreeMap::new(),
            exact_evaluations: 0,
            computed_profiles: 0,
        };
        assert!(report(&empty, 20.0, 1.0).is_err());
        let state = State::empty(background());
        assert!(report(&chain(vec![state]), 2.0, 1.5).is_err());
    }
}
