use std::collections::BTreeMap;

use base::error::GprError;
use base::measurement::Measurement;
use scenes::noise::normal_law;
use scenes::sampler::Sampler;

use crate::direct::FastModel;
use crate::fusion::state_log_posterior;
use crate::objects::{Nature, Prior, State, UnknownBackground, UnknownObject};
use crate::proposer::{residual_profile, Profile, Proposer};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JumpSettings {
    pub iterations: usize,
    pub burn_in: usize,
    pub seed: u64,
    pub step_x_m: f64,
    pub depth_step_m: f64,
    pub half_length_step_m: f64,
    pub porosity_step: f64,
    pub asphalt_step_m: f64,
    pub separation_x_m: f64,
    pub separation_z_m: f64,
    pub separation_l_m: f64,
    pub duplicate_window_m: f64,
    pub proposer: Proposer,
}

impl JumpSettings {
    pub fn de_reference(seed: u64) -> Self {
        JumpSettings {
            iterations: 20_000,
            burn_in: 5_000,
            seed,
            step_x_m: 0.40,
            depth_step_m: 0.10,
            half_length_step_m: 0.10,
            porosity_step: 0.02,
            asphalt_step_m: 0.01,
            separation_x_m: 1.50,
            separation_z_m: 0.20,
            separation_l_m: 0.30,
            duplicate_window_m: 1.50,
            proposer: Proposer::de_reference(),
        }
    }

    pub fn without_proposer(seed: u64) -> Self {
        JumpSettings {
            proposer: Proposer::off(),
            ..JumpSettings::de_reference(seed)
        }
    }

    pub fn fast_ones(seed: u64) -> Self {
        JumpSettings {
            iterations: 3_000,
            burn_in: 600,
            ..JumpSettings::de_reference(seed)
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.burn_in >= self.iterations {
            return Err(GprError::MalformedFile(
                "burn-in cannot consume all iterations".to_string(),
            ));
        }
        for (name, step) in [
            ("step_x_m", self.step_x_m),
            ("depth_step_m", self.depth_step_m),
            ("half_length_step_m", self.half_length_step_m),
            ("porosity_step", self.porosity_step),
            ("asphalt_step_m", self.asphalt_step_m),
            ("separation_x_m", self.separation_x_m),
            ("separation_z_m", self.separation_z_m),
            ("separation_l_m", self.separation_l_m),
            ("duplicate_window_m", self.duplicate_window_m),
        ] {
            base::error::check_strictly_positive(name, step)?;
        }
        Ok(())
    }
}

const SHIFT: f64 = 0.28;
const BACKGROUND: f64 = 0.14;
const NATURE: f64 = 0.14;
const BIRTH: f64 = 0.14;
const DEATH: f64 = 0.14;
const SEPARATION: f64 = 0.02;
const FUSION: f64 = 0.02;
const DUPLICATE: f64 = 0.06;
const REJOIN: f64 = 0.06;

#[derive(Debug, Clone, PartialEq)]
pub struct ObjectsChain {
    pub samples: Vec<State>,
    pub tried: BTreeMap<String, usize>,
    pub accepted_moves: BTreeMap<String, usize>,
    pub best: State,
    pub best_log_density: f64,
    pub first_reached: BTreeMap<usize, usize>,
    pub exact_evaluations: usize,
    pub computed_profiles: usize,
}

impl ObjectsChain {
    pub fn rate(&self, hit: &str) -> f64 {
        let tried = *self.tried.get(hit).unwrap_or(&0);
        if tried == 0 {
            return f64::NAN;
        }
        *self.accepted_moves.get(hit).unwrap_or(&0) as f64 / tried as f64
    }

    pub fn count_law(&self) -> BTreeMap<usize, f64> {
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for state in &self.samples {
            *counts.entry(state.count()).or_insert(0) += 1;
        }
        let total = self.samples.len().max(1) as f64;
        counts
            .into_iter()
            .map(|(count, how_many)| (count, how_many as f64 / total))
            .collect()
    }

    pub fn reached(&self, count: usize) -> Option<usize> {
        self.first_reached.get(&count).copied()
    }

    pub fn most_likely_count(&self) -> (usize, f64) {
        self.count_law()
            .into_iter()
            .max_by(|one, two| one.1.total_cmp(&two.1))
            .unwrap_or((0, f64::NAN))
    }
}

fn mergeable_pairs(state: &State, settings: &JumpSettings) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for first_item in 0..state.count() {
        for second in first_item + 1..state.count() {
            let (one, two) = (&state.objects[first_item], &state.objects[second]);
            if one.nature != two.nature {
                continue;
            }
            let (left, right) = if one.x_m <= two.x_m {
                (first_item, second)
            } else {
                (second, first_item)
            };
            let gap_x = state.objects[right].x_m - state.objects[left].x_m;
            if gap_x > 0.0 && gap_x < 2.0 * settings.separation_x_m {
                pairs.push((left, right));
            }
        }
    }
    pairs
}

fn normal_density(value: f64, std_dev: f64) -> f64 {
    let reduced = value / std_dev;
    (-0.5 * reduced * reduced).exp() / (std_dev * (2.0 * std::f64::consts::PI).sqrt())
}

fn gap_density(settings: &JumpSettings, offset_z: f64, offset_l: f64) -> f64 {
    1.0 / settings.separation_x_m
        * normal_density(offset_z, settings.separation_z_m)
        * normal_density(offset_l, settings.separation_l_m)
}

const SEPARATION_JACOBIAN: f64 = 8.0;

struct Proposal {
    state: State,
    log_correction: f64,
}

pub fn explore_objects(
    model: &FastModel,
    prior: &Prior,
    measurements: &[&Measurement],
    settings: &JumpSettings,
) -> Result<ObjectsChain, GprError> {
    let departure = State::empty(prior.central_background());
    explore_objects_from(model, prior, measurements, settings, departure)
}

pub fn explore_objects_from(
    model: &FastModel,
    prior: &Prior,
    measurements: &[&Measurement],
    settings: &JumpSettings,
    departure: State,
) -> Result<ObjectsChain, GprError> {
    let exact_value = |state: &State| state_log_posterior(model, prior, state, measurements);
    explore(
        model,
        prior,
        measurements,
        settings,
        departure,
        &exact_value,
        None,
    )
}

pub fn explore_with_delayed_acceptance(
    model: &FastModel,
    prior: &Prior,
    measurements: &[&Measurement],
    settings: &JumpSettings,
    departure: State,
    approximation: &dyn Fn(&State) -> f64,
) -> Result<ObjectsChain, GprError> {
    let exact_value = |state: &State| state_log_posterior(model, prior, state, measurements);
    explore(
        model,
        prior,
        measurements,
        settings,
        departure,
        &exact_value,
        Some(approximation),
    )
}

pub fn explore_a_density(
    model: &FastModel,
    prior: &Prior,
    measurements: &[&Measurement],
    settings: &JumpSettings,
    departure: State,
    density: &dyn Fn(&State) -> f64,
) -> Result<ObjectsChain, GprError> {
    explore(
        model,
        prior,
        measurements,
        settings,
        departure,
        density,
        None,
    )
}

fn explore(
    model: &FastModel,
    prior: &Prior,
    measurements: &[&Measurement],
    settings: &JumpSettings,
    departure: State,
    exact_value: &dyn Fn(&State) -> f64,
    approximation: Option<&dyn Fn(&State) -> f64>,
) -> Result<ObjectsChain, GprError> {
    settings.check()?;
    prior.check()?;
    let mut sampler = Sampler::from_seed(settings.seed);

    let mut current = departure;
    let mut log_current = exact_value(&current);
    if log_current == f64::NEG_INFINITY {
        return Err(GprError::MalformedFile(
            "the starting state is impossible: nothing to explore".to_string(),
        ));
    }
    let mut approximate_current =
        approximation.map_or(0.0, |approximate_with| approximate_with(&current));
    if !approximate_current.is_finite() {
        return Err(GprError::MalformedFile(
            "the approximation is not finite at the start: it cannot filter".to_string(),
        ));
    }
    let mut exact_evaluations = 0;
    let mut best = current.clone();
    let mut log_of_best = log_current;
    let mut samples = Vec::with_capacity(settings.iterations - settings.burn_in);
    let mut tried: BTreeMap<String, usize> = BTreeMap::new();
    let mut accepted_moves: BTreeMap<String, usize> = BTreeMap::new();
    let mut first_reached: BTreeMap<usize, usize> = BTreeMap::new();
    first_reached.insert(current.count(), 0);

    let proposer = settings.proposer;
    let profiles = std::cell::Cell::new(0_usize);
    let redo_profile = |state: &State| {
        if proposer.is_active() {
            profiles.set(profiles.get() + 1);
            residual_profile(
                model,
                state,
                measurements,
                proposer.exponent,
                proposer.floor,
            )
        } else {
            Profile::empty()
        }
    };
    let mut profile = redo_profile(&current);

    for iteration in 0..settings.iterations {
        let (name, proposal) = propose(
            &current,
            prior,
            settings,
            &mut sampler,
            &profile,
            &redo_profile,
        );
        *tried.entry(name.to_string()).or_insert(0) += 1;
        if let Some(proposal) = proposal {
            let mut accept =
                |log_ratio: f64| log_ratio >= 0.0 || sampler.between(0.0, 1.0).ln() < log_ratio;
            let (accepted, log_proposed, approximate_proposed) = match approximation {
                None => {
                    exact_evaluations += 1;
                    let log_proposed = exact_value(&proposal.state);
                    let ratio = log_proposed - log_current + proposal.log_correction;
                    (accept(ratio), log_proposed, 0.0)
                }
                Some(approximate_with) => {
                    let approximate = approximate_with(&proposal.state);
                    let first_item = approximate - approximate_current + proposal.log_correction;
                    if approximate > f64::NEG_INFINITY && accept(first_item) {
                        exact_evaluations += 1;
                        let log_proposed = exact_value(&proposal.state);
                        let second =
                            (log_proposed - log_current) - (approximate - approximate_current);
                        (accept(second), log_proposed, approximate)
                    } else {
                        (false, f64::NEG_INFINITY, approximate)
                    }
                }
            };
            if accepted && log_proposed > f64::NEG_INFINITY {
                current = proposal.state;
                log_current = log_proposed;
                approximate_current = approximate_proposed;
                profile = redo_profile(&current);
                *accepted_moves.entry(name.to_string()).or_insert(0) += 1;
                if log_current > log_of_best {
                    best = current.clone();
                    log_of_best = log_current;
                }
            }
        }
        first_reached.entry(current.count()).or_insert(iteration);
        if iteration >= settings.burn_in {
            samples.push(current.clone());
        }
    }

    Ok(ObjectsChain {
        samples,
        tried,
        accepted_moves,
        best,
        best_log_density: log_of_best,
        first_reached,
        exact_evaluations,
        computed_profiles: profiles.get(),
    })
}

fn propose(
    current: &State,
    prior: &Prior,
    settings: &JumpSettings,
    sampler: &mut Sampler,
    profile: &Profile,
    redo_profile: &dyn Fn(&State) -> Profile,
) -> (&'static str, Option<Proposal>) {
    let threshold = sampler.between(0.0, 1.0);
    let mut cumul = SHIFT;
    if threshold < cumul {
        return ("shift", shift(current, settings, sampler));
    }
    cumul += BACKGROUND;
    if threshold < cumul {
        return (
            "background",
            Some(move_background(current, settings, sampler)),
        );
    }
    cumul += NATURE;
    if threshold < cumul {
        return ("nature", change_nature(current, prior, sampler));
    }
    cumul += BIRTH;
    if threshold < cumul {
        return ("birth", birth(current, prior, settings, sampler, profile));
    }
    cumul += DEATH;
    if threshold < cumul {
        return (
            "death",
            die(current, prior, settings, sampler, redo_profile),
        );
    }
    cumul += SEPARATION;
    if threshold < cumul {
        return ("separation", separate(current, settings, sampler));
    }
    cumul += FUSION;
    if threshold < cumul {
        return ("fusion", fuse_two(current, settings, sampler));
    }
    cumul += DUPLICATE;
    if threshold < cumul {
        return ("duplicate", duplicate(current, prior, settings, sampler));
    }
    ("rejoin", rejoin(current, prior, settings, sampler))
}

fn local_density(prior: &Prior, object: &UnknownObject, width_m: f64) -> f64 {
    if !prior.fits(object.nature, object) || width_m <= 0.0 {
        return 0.0;
    }
    object.nature.weight() / prior.total_weight() * prior.geometric_density(object.nature) / width_m
}

fn draw_in(prior: &Prior, low_x: f64, high_x: f64, sampler: &mut Sampler) -> UnknownObject {
    let model = prior.draw_an_object(sampler);
    UnknownObject::new(
        sampler.between(low_x, high_x),
        model.depth_m,
        model.half_length_m,
        model.nature,
    )
}

fn rejoinable_pairs(state: &State, settings: &JumpSettings) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for first_item in 0..state.count() {
        for second in first_item + 1..state.count() {
            let gap = (state.objects[first_item].x_m - state.objects[second].x_m).abs();
            if gap < 2.0 * settings.duplicate_window_m {
                pairs.push((first_item, second));
            }
        }
    }
    pairs
}

fn intersection_width(one: &UnknownObject, two: &UnknownObject, window_m: f64) -> f64 {
    2.0 * window_m - (one.x_m - two.x_m).abs()
}

fn duplicate(
    current: &State,
    prior: &Prior,
    settings: &JumpSettings,
    sampler: &mut Sampler,
) -> Option<Proposal> {
    if current.count() == 0 {
        return None;
    }
    let rank = sampler.integer_between(0, current.count() - 1);
    let parent = current.objects[rank];
    let window = settings.duplicate_window_m;
    let first_item = draw_in(prior, parent.x_m - window, parent.x_m + window, sampler);
    let second = draw_in(prior, parent.x_m - window, parent.x_m + window, sampler);

    let width = 2.0 * window;
    let forward_density =
        local_density(prior, &first_item, width) * local_density(prior, &second, width);
    let reverse_width = intersection_width(&first_item, &second, window);
    let reverse_density = local_density(prior, &parent, reverse_width);
    if forward_density <= 0.0 || reverse_density <= 0.0 {
        return None;
    }

    let mut state = current.clone();
    state.objects.remove(rank);
    state.objects.push(first_item);
    state.objects.push(second);
    let pairs = rejoinable_pairs(&state, settings).len();
    if pairs == 0 {
        return None;
    }
    let log_correction = (REJOIN / pairs as f64 * reverse_density).ln()
        - (DUPLICATE / current.count() as f64 * 2.0 * forward_density).ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

fn rejoin(
    current: &State,
    prior: &Prior,
    settings: &JumpSettings,
    sampler: &mut Sampler,
) -> Option<Proposal> {
    let pairs = rejoinable_pairs(current, settings);
    if pairs.is_empty() {
        return None;
    }
    let (first_item, second) = pairs[sampler.integer_between(0, pairs.len() - 1)];
    let (one, two) = (current.objects[first_item], current.objects[second]);
    let window = settings.duplicate_window_m;
    let reverse_width = intersection_width(&one, &two, window);
    if reverse_width <= 0.0 {
        return None;
    }
    let low = one.x_m.max(two.x_m) - window;
    let parent = draw_in(prior, low, low + reverse_width, sampler);

    let width = 2.0 * window;
    let forward_density = local_density(prior, &parent, reverse_width);
    let reverse_density = local_density(prior, &one, width) * local_density(prior, &two, width);
    if forward_density <= 0.0 || reverse_density <= 0.0 {
        return None;
    }

    let mut state = current.clone();
    let (low_rank, high_rank) = if first_item < second {
        (first_item, second)
    } else {
        (second, first_item)
    };
    state.objects.remove(high_rank);
    state.objects.remove(low_rank);
    state.objects.push(parent);
    let log_correction = (DUPLICATE / state.count() as f64 * 2.0 * reverse_density).ln()
        - (REJOIN / pairs.len() as f64 * forward_density).ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

fn shift(current: &State, settings: &JumpSettings, sampler: &mut Sampler) -> Option<Proposal> {
    if current.count() == 0 {
        return None;
    }
    let rank = sampler.integer_between(0, current.count() - 1);
    let mut state = current.clone();
    let object = &mut state.objects[rank];
    object.x_m += settings.step_x_m * normal_law(sampler);
    object.depth_m += settings.depth_step_m * normal_law(sampler);
    object.half_length_m += settings.half_length_step_m * normal_law(sampler);
    Some(Proposal {
        state,
        log_correction: 0.0,
    })
}

fn move_background(current: &State, settings: &JumpSettings, sampler: &mut Sampler) -> Proposal {
    let mut state = current.clone();
    state.background = UnknownBackground {
        porosity: state.background.porosity + settings.porosity_step * normal_law(sampler),
        asphalt_thickness_m: state.background.asphalt_thickness_m
            + settings.asphalt_step_m * normal_law(sampler),
    };
    Proposal {
        state,
        log_correction: 0.0,
    }
}

fn change_nature(current: &State, prior: &Prior, sampler: &mut Sampler) -> Option<Proposal> {
    if current.count() == 0 {
        return None;
    }
    let rank = sampler.integer_between(0, current.count() - 1);
    let object = current.objects[rank];
    let weight: Vec<(Nature, f64)> = Nature::every()
        .iter()
        .map(|nature| (*nature, prior.nature_probability(*nature, &object)))
        .filter(|(_, share)| *share > 0.0)
        .collect();
    if weight.len() < 2 {
        return None;
    }
    let total: f64 = weight.iter().map(|(_, share)| share).sum();
    let threshold = sampler.between(0.0, total);
    let mut cumul = 0.0;
    let mut chosen = weight[0].0;
    for (nature, share) in &weight {
        cumul += share;
        if threshold <= cumul {
            chosen = *nature;
            break;
        }
    }
    if chosen == object.nature {
        return None;
    }
    let old_one = prior.nature_probability(object.nature, &object);
    let new = prior.nature_probability(chosen, &object);
    let mut state = current.clone();
    state.objects[rank].nature = chosen;
    Some(Proposal {
        state,
        log_correction: (old_one / new).ln(),
    })
}

fn birth(
    current: &State,
    prior: &Prior,
    settings: &JumpSettings,
    sampler: &mut Sampler,
    profile: &Profile,
) -> Option<Proposal> {
    let object = settings.proposer.draw(profile, prior, sampler);
    let density = settings.proposer.density(profile, prior, &object);
    if density <= 0.0 || prior.object_density(&object) <= 0.0 {
        return None;
    }
    let mut state = current.clone();
    state.objects.push(object);
    let log_correction = (DEATH / (current.count() + 1) as f64).ln() - (BIRTH * density).ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

fn die(
    current: &State,
    prior: &Prior,
    settings: &JumpSettings,
    sampler: &mut Sampler,
    redo_profile: &dyn Fn(&State) -> Profile,
) -> Option<Proposal> {
    if current.count() == 0 {
        return None;
    }
    let rank = sampler.integer_between(0, current.count() - 1);
    let object = current.objects[rank];
    let mut state = current.clone();
    state.objects.remove(rank);
    let profile_after = redo_profile(&state);
    let density = settings.proposer.density(&profile_after, prior, &object);
    if density <= 0.0 {
        return None;
    }
    let log_correction = (BIRTH * density).ln() - (DEATH / current.count() as f64).ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

fn separate(current: &State, settings: &JumpSettings, sampler: &mut Sampler) -> Option<Proposal> {
    if current.count() == 0 {
        return None;
    }
    let rank = sampler.integer_between(0, current.count() - 1);
    let parent = current.objects[rank];
    let gap_x = sampler.between(0.0, settings.separation_x_m);
    let gap_z = settings.separation_z_m * normal_law(sampler);
    let gap_l = settings.separation_l_m * normal_law(sampler);

    let mut state = current.clone();
    state.objects.remove(rank);
    state.objects.push(UnknownObject::new(
        parent.x_m - gap_x,
        parent.depth_m - gap_z,
        parent.half_length_m - gap_l,
        parent.nature,
    ));
    state.objects.push(UnknownObject::new(
        parent.x_m + gap_x,
        parent.depth_m + gap_z,
        parent.half_length_m + gap_l,
        parent.nature,
    ));

    let pairs = mergeable_pairs(&state, settings).len();
    if pairs == 0 {
        return None;
    }
    let log_correction = (FUSION / pairs as f64).ln()
        - (SEPARATION / current.count() as f64 * gap_density(settings, gap_z, gap_l)).ln()
        + SEPARATION_JACOBIAN.ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

fn fuse_two(current: &State, settings: &JumpSettings, sampler: &mut Sampler) -> Option<Proposal> {
    let pairs = mergeable_pairs(current, settings);
    if pairs.is_empty() {
        return None;
    }
    let (left, right) = pairs[sampler.integer_between(0, pairs.len() - 1)];
    let (one, two) = (current.objects[left], current.objects[right]);
    let parent = UnknownObject::new(
        0.5 * (one.x_m + two.x_m),
        0.5 * (one.depth_m + two.depth_m),
        0.5 * (one.half_length_m + two.half_length_m),
        one.nature,
    );
    let gap_z = 0.5 * (two.depth_m - one.depth_m);
    let gap_l = 0.5 * (two.half_length_m - one.half_length_m);

    let mut state = current.clone();
    let (first_item, second) = if left < right {
        (left, right)
    } else {
        (right, left)
    };
    state.objects.remove(second);
    state.objects.remove(first_item);
    state.objects.push(parent);

    let log_correction = (SEPARATION / state.count() as f64 * gap_density(settings, gap_z, gap_l))
        .ln()
        - (FUSION / pairs.len() as f64).ln()
        - SEPARATION_JACOBIAN.ln();
    Some(Proposal {
        state,
        log_correction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Template;
    use crate::experiments::reference_model;

    fn prior() -> Prior {
        Prior::de_reference(&Template::de_reference())
    }

    fn expected_law(prior: &Prior) -> Vec<f64> {
        let mut weight: Vec<f64> = Vec::new();
        let mut factorial = 1.0;
        for count in 0..=prior.max_objects {
            if count > 0 {
                factorial *= count as f64;
            }
            weight.push(prior.intensity.powi(count as i32) / factorial);
        }
        let total: f64 = weight.iter().sum();
        weight.iter().map(|share| share / total).collect()
    }

    #[test]
    fn without_data_chain_recovers_count_prior() {
        let model = reference_model(Template::de_reference());
        let prior = prior();
        let chain = explore_objects(
            &model,
            &prior,
            &[],
            &JumpSettings {
                iterations: 120_000,
                burn_in: 20_000,
                ..JumpSettings::de_reference(5)
            },
        )
        .unwrap();
        let obtained_value = chain.count_law();
        let expected_value = expected_law(&prior);
        for (count, expected_share) in expected_value.iter().enumerate() {
            let obtained_share = *obtained_value.get(&count).unwrap_or(&0.0);
            assert!(
                (obtained_share - expected_share).abs() < 0.03,
                "K = {count} : obtained {obtained_share:.3}, expected {expected_share:.3}"
            );
        }
    }

    #[test]
    fn guided_birth_and_death_are_exactly_reversible() {
        use crate::experiments::table;
        use crate::objects_bench::{generate_objects_bench, ObjectsBenchSettings};
        use base::measurement::Measurement;

        let bench_settings = ObjectsBenchSettings::de_reference(1, 31, table());
        let bench = generate_objects_bench(&bench_settings).unwrap();
        let case = bench.into_iter().next().unwrap();
        let kept_ones: Vec<Measurement> = case.measurements.every().into_iter().cloned().collect();
        let measurements: Vec<&Measurement> = kept_ones.iter().collect();
        let model = bench_settings.model().unwrap();
        let prior = bench_settings.prior();
        let settings = JumpSettings::de_reference(1);
        let proposer = settings.proposer;

        let empty = State::empty(case.truth.background);
        let profile = residual_profile(
            &model,
            &empty,
            &measurements,
            proposer.exponent,
            proposer.floor,
        );
        assert!(
            profile.is_usable(),
            "without a usable profile, this test proves nothing"
        );
        let log_empty = state_log_posterior(&model, &prior, &empty, &measurements);

        for seed in 0..300 {
            let mut sampler = Sampler::from_seed(seed);
            let Some(forward) = birth(&empty, &prior, &settings, &mut sampler, &profile) else {
                continue;
            };
            let log_one = state_log_posterior(&model, &prior, &forward.state, &measurements);
            if !log_one.is_finite() {
                continue;
            }
            let redo = |state: &State| {
                residual_profile(
                    &model,
                    state,
                    &measurements,
                    proposer.exponent,
                    proposer.floor,
                )
            };
            let mut reverse_draw = Sampler::from_seed(seed);
            let reverse = die(&forward.state, &prior, &settings, &mut reverse_draw, &redo)
                .expect("death must be able to remove the only object present");
            assert_eq!(reverse.state.count(), 0);

            let forward_ratio = log_one - log_empty + forward.log_correction;
            let reverse_ratio = log_empty - log_one + reverse.log_correction;
            assert!(
                (forward_ratio + reverse_ratio).abs() < 1e-9,
                "forward {forward_ratio}, reverse {reverse_ratio}"
            );
            return;
        }
        panic!("no admissible guided birth: the test proves nothing");
    }

    #[test]
    fn duplicate_and_rejoin_are_exactly_reversible() {
        let model = reference_model(Template::de_reference());
        let prior = prior();
        let settings = JumpSettings::de_reference(1);
        let parent = State {
            background: prior.central_background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let log_parent = state_log_posterior(&model, &prior, &parent, &[]);

        for seed in 0..200 {
            let mut sampler = Sampler::from_seed(seed);
            let Some(forward) = duplicate(&parent, &prior, &settings, &mut sampler) else {
                continue;
            };
            let log_children = state_log_posterior(&model, &prior, &forward.state, &[]);
            if !log_children.is_finite() {
                continue;
            }
            let window = settings.duplicate_window_m;
            let (one, two) = (forward.state.objects[0], forward.state.objects[1]);
            let reverse_width = intersection_width(&one, &two, window);
            let parent_density = local_density(&prior, &parent.objects[0], reverse_width);
            let children_density = local_density(&prior, &one, 2.0 * window)
                * local_density(&prior, &two, 2.0 * window);
            let pairs = rejoinable_pairs(&forward.state, &settings).len();
            let return_correction = (DUPLICATE / 1.0 * 2.0 * children_density).ln()
                - (REJOIN / pairs as f64 * parent_density).ln();

            let forward_ratio = log_children - log_parent + forward.log_correction;
            let reverse_ratio = log_parent - log_children + return_correction;
            assert!(
                (forward_ratio + reverse_ratio).abs() < 1e-9,
                "forward {forward_ratio}, reverse {reverse_ratio}"
            );
            return;
        }
        panic!("no admissible duplication found: the test proves nothing");
    }

    #[test]
    fn split_can_give_two_plausible_burials() {
        let prior = prior();
        let settings = JumpSettings::de_reference(1);
        let parent = State {
            background: prior.central_background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let mut found = false;
        for seed in 0..500 {
            let mut sampler = Sampler::from_seed(seed);
            let Some(proposed) = duplicate(&parent, &prior, &settings, &mut sampler) else {
                continue;
            };
            if proposed
                .state
                .objects
                .iter()
                .all(|object| object.nature == Nature::Burial)
                && prior.log_density(&proposed.state).is_finite()
            {
                found = true;
                break;
            }
        }
        assert!(found, "no duplication into two burials");
    }

    #[test]
    fn separation_and_fusion_are_exactly_reversible() {
        let model = reference_model(Template::de_reference());
        let prior = prior();
        let settings = JumpSettings::de_reference(1);
        let parent = State {
            background: prior.central_background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let log_parent = state_log_posterior(&model, &prior, &parent, &[]);
        assert!(log_parent.is_finite());

        for seed in 0..500 {
            let mut sampler = Sampler::from_seed(seed);
            let Some(forward) = separate(&parent, &settings, &mut sampler) else {
                continue;
            };
            let log_children = state_log_posterior(&model, &prior, &forward.state, &[]);
            if !log_children.is_finite() {
                continue;
            }
            let mut reverse_draw = Sampler::from_seed(seed);
            let reverse = fuse_two(&forward.state, &settings, &mut reverse_draw)
                .expect("the pair just created must be mergeable");
            assert_eq!(reverse.state.objects.len(), 1);
            let recovered = reverse.state.objects[0];
            assert!((recovered.x_m - parent.objects[0].x_m).abs() < 1e-12);
            assert!((recovered.depth_m - parent.objects[0].depth_m).abs() < 1e-12);
            assert!(
                (recovered.half_length_m - parent.objects[0].half_length_m).abs() < 1e-12,
                "{} versus {}",
                recovered.half_length_m,
                parent.objects[0].half_length_m
            );

            let forward_ratio = log_children - log_parent + forward.log_correction;
            let reverse_ratio = log_parent - log_children + reverse.log_correction;
            assert!(
                (forward_ratio + reverse_ratio).abs() < 1e-9,
                "forward {forward_ratio}, reverse {reverse_ratio}"
            );
            return;
        }
        panic!("no admissible separation found: the test proves nothing");
    }

    #[test]
    #[ignore = "slow: run every night by the CI, or by check -SlowTests"]
    fn split_is_accepted_when_data_demand_it() {
        use crate::experiments::table;
        use crate::objects::UnknownBackground;
        use crate::objects_bench::ObjectsBenchSettings;
        use base::measurement::Measurement;

        let mut settings = ObjectsBenchSettings::de_reference(1, 4242, table());
        settings.ambiguous_share = 0.0;
        let template = settings.template.clone();
        let background = UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        };
        let truth = State {
            background,
            objects: vec![
                UnknownObject::new(7.5, 1.20, 0.90, Nature::Burial),
                UnknownObject::new(12.5, 1.20, 0.90, Nature::Burial),
            ],
        };
        let scene = crate::objects_bench::true_scene(&settings, &truth, 0.0, "separation").unwrap();
        let dataset = scenes::measurements::measure(&scene, &settings.measurements, 4242).unwrap();
        let measurements: Vec<&Measurement> = dataset
            .radar_reflection
            .iter()
            .chain(dataset.radar_amplitude.iter())
            .chain(dataset.croque_monsieur.iter())
            .collect();

        let fused = State {
            background,
            objects: vec![UnknownObject::new(10.0, 1.20, 1.30, Nature::Burial)],
        };
        let model = settings.model().unwrap();
        let chain = explore_objects_from(
            &model,
            &settings.prior(),
            &measurements,
            &JumpSettings {
                iterations: 6_000,
                burn_in: 1_000,
                ..JumpSettings::without_proposer(7)
            },
            fused,
        )
        .unwrap();
        assert!(template.length_m > 0.0);
        let n_accepted = *chain.accepted_moves.get("separation").unwrap_or(&0);
        let attempted = *chain.tried.get("separation").unwrap_or(&0);
        println!(
            "separations: {n_accepted} accepted out of {attempted} attempted; accepted moves {:?}",
            chain.accepted_moves
        );
        assert_eq!(
            chain.best.count(),
            2,
            "the chain did not leave the merged state"
        );
        assert!(attempted > 0, "separation was not even attempted");
    }

    #[test]
    fn delayed_acceptance_targets_exact_law_even_with_wrong_approximation() {
        let model = reference_model(Template::de_reference());
        let prior = prior();
        let wrong = |state: &State| prior.log_density(state) + 1.5 * state.count() as f64;
        let settings = JumpSettings {
            iterations: 120_000,
            burn_in: 20_000,
            ..JumpSettings::de_reference(5)
        };
        let departure = State::empty(prior.central_background());
        let delayed = explore_with_delayed_acceptance(
            &model,
            &prior,
            &[],
            &settings,
            departure.clone(),
            &wrong,
        )
        .unwrap();
        let alone_one =
            explore_a_density(&model, &prior, &[], &settings, departure.clone(), &wrong).unwrap();
        let exact_value = explore_objects_from(&model, &prior, &[], &settings, departure).unwrap();
        let expected_value = expected_law(&prior);
        let (obtained_value, shifted) = (delayed.count_law(), alone_one.count_law());
        let mut gap_of_alone: f64 = 0.0;
        for (count, expected_share) in expected_value.iter().enumerate() {
            let share = *obtained_value.get(&count).unwrap_or(&0.0);
            assert!(
                (share - expected_share).abs() < 0.03,
                "K = {count} : obtained {share:.3}, expected {expected_share:.3}"
            );
            gap_of_alone =
                gap_of_alone.max((shifted.get(&count).unwrap_or(&0.0) - expected_share).abs());
        }
        assert!(gap_of_alone > 0.1, "{gap_of_alone}");
        assert!(
            delayed.exact_evaluations < exact_value.exact_evaluations,
            "{} versus {}",
            delayed.exact_evaluations,
            exact_value.exact_evaluations
        );
    }

    #[test]
    fn same_seed_gives_same_chain() {
        let model = reference_model(Template::de_reference());
        let settings = JumpSettings::fast_ones(3);
        let single = explore_objects(&model, &prior(), &[], &settings).unwrap();
        let two = explore_objects(&model, &prior(), &[], &settings).unwrap();
        assert_eq!(single.samples, two.samples);
    }

    #[test]
    fn all_moves_are_attempted_and_some_accepted() {
        let model = reference_model(Template::de_reference());
        let chain = explore_objects(&model, &prior(), &[], &JumpSettings::fast_ones(3)).unwrap();
        for hit in [
            "shift",
            "background",
            "nature",
            "birth",
            "death",
            "separation",
            "fusion",
            "duplicate",
            "rejoin",
        ] {
            assert!(chain.tried.contains_key(hit), "{hit} was never attempted");
        }
        assert!(chain.rate("birth") > 0.0);
        assert!(chain.rate("death") > 0.0);
    }

    #[test]
    fn local_split_keeps_plausible_lengths() {
        let prior = prior();
        let settings = JumpSettings::de_reference(1);
        let parent = State {
            background: prior.central_background(),
            objects: vec![UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial)],
        };
        let mut admissible = 0;
        for seed in 0..200 {
            let mut sampler = Sampler::from_seed(seed);
            if let Some(proposed) = separate(&parent, &settings, &mut sampler) {
                if prior.log_density(&proposed.state).is_finite() {
                    admissible += 1;
                }
            }
        }
        assert!(admissible > 100, "{admissible} out of 200");
    }

    #[test]
    fn mergeable_pairs_respect_nature_and_distance() {
        let settings = JumpSettings::de_reference(1);
        let background = prior().central_background();
        let state = State {
            background,
            objects: vec![
                UnknownObject::new(5.0, 1.00, 0.80, Nature::Burial),
                UnknownObject::new(6.0, 1.05, 0.80, Nature::Burial),
                UnknownObject::new(15.0, 1.00, 0.80, Nature::Burial),
                UnknownObject::new(5.5, 1.00, 0.20, Nature::Utility),
            ],
        };
        let pairs = mergeable_pairs(&state, &settings);
        assert_eq!(pairs, vec![(0, 1)]);
    }

    #[test]
    fn empty_state_can_neither_move_nor_die() {
        let settings = JumpSettings::de_reference(1);
        let empty = State::empty(prior().central_background());
        let mut sampler = Sampler::from_seed(1);
        assert!(shift(&empty, &settings, &mut sampler).is_none());
        let without_profile = |_: &State| Profile::empty();
        assert!(die(&empty, &prior(), &settings, &mut sampler, &without_profile).is_none());
        assert!(separate(&empty, &settings, &mut sampler).is_none());
        assert!(fuse_two(&empty, &settings, &mut sampler).is_none());
        assert!(change_nature(&empty, &prior(), &mut sampler).is_none());
    }

    #[test]
    fn absurd_settings_are_rejected() {
        let model = reference_model(Template::de_reference());
        let bad = JumpSettings {
            burn_in: 3_000,
            iterations: 3_000,
            ..JumpSettings::fast_ones(1)
        };
        assert!(explore_objects(&model, &prior(), &[], &bad).is_err());
        let bad = JumpSettings {
            step_x_m: 0.0,
            ..JumpSettings::fast_ones(1)
        };
        assert!(explore_objects(&model, &prior(), &[], &bad).is_err());
    }
}
