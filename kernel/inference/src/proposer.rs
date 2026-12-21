use base::measurement::{Measurement, NoiseModel, SensorPhysics};
use base::petrophysics::{properties, Latents};
use base::scene::Scene;
use base::units::VACUUM_SPEED;
use scenes::sampler::Sampler;

use crate::direct::FastModel;
use crate::objects::{Nature, Prior, State, UnknownObject};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridCell {
    pub x_m: f64,
    pub width_m: f64,
    pub weight: f64,
    pub depth_m: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub grid_cells: Vec<GridCell>,
    pub total: f64,
}

impl Profile {
    pub fn empty() -> Self {
        Profile {
            grid_cells: Vec::new(),
            total: 0.0,
        }
    }

    pub fn is_usable(&self) -> bool {
        self.total > 0.0 && !self.grid_cells.is_empty()
    }
}

fn fill_speed(model: &FastModel, state: &State) -> Option<f64> {
    let template = model.template();
    let latents = Latents::wet(
        &template.fill_material,
        state.background.porosity,
        template.saturation,
    );
    let properties = properties(&latents, model.table()).ok()?;
    if properties.permittivity <= 0.0 {
        return None;
    }
    Some(VACUUM_SPEED / properties.permittivity.sqrt())
}

pub fn residual_profile(
    model: &FastModel,
    state: &State,
    measurements: &[&Measurement],
    exponent: f64,
    floor: f64,
) -> Profile {
    let Some(measurement) = measurements.iter().find(|measurement| {
        measurement.sensor.physics == SensorPhysics::RadarReflection
            && measurement.data.unit == "s"
            && measurement.noise.law != NoiseModel::Poisson
    }) else {
        return Profile::empty();
    };
    let Some(speed) = fill_speed(model, state) else {
        return Profile::empty();
    };
    let Ok(scene) = model.state_scene(state) else {
        return Profile::empty();
    };
    let Ok(prediction) = model.predict_on(&scene, measurement) else {
        return Profile::empty();
    };

    let width_m = if measurement.transmitter_poses.len() >= 2 {
        (measurement.transmitter_poses[1].position.x - measurement.transmitter_poses[0].position.x)
            .abs()
    } else {
        1.0
    }
    .max(1e-3);

    let mut grid_cells = Vec::with_capacity(prediction.values.len());
    let mut total = 0.0;
    for (rank, (observed, predicted)) in measurement
        .data
        .values
        .iter()
        .zip(prediction.values.iter())
        .enumerate()
    {
        let pose =
            &measurement.transmitter_poses[rank.min(measurement.transmitter_poses.len() - 1)];
        let sigma = model
            .budget()
            .inflate(&measurement.noise, measurement.sensor.physics, *predicted)
            .std_dev_at_point(*predicted)
            .max(1e-15);
        let missing = ((predicted - observed) / sigma).max(0.0);
        let weight = missing.powf(exponent) + floor;
        total += weight;
        grid_cells.push(GridCell {
            x_m: pose.position.x,
            width_m,
            weight,
            depth_m: 0.5 * speed * observed,
        });
    }
    Profile { grid_cells, total }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposer {
    pub floor: f64,
    pub exponent: f64,
    pub window_z_m: f64,
    pub guided_share: f64,
}

impl Proposer {
    pub fn off() -> Self {
        Proposer {
            floor: 1.0,
            exponent: 1.0,
            window_z_m: 0.25,
            guided_share: 0.0,
        }
    }

    pub fn de_reference() -> Self {
        Proposer {
            floor: 0.05,
            exponent: 2.0,
            window_z_m: 0.25,
            guided_share: 0.8,
        }
    }

    pub fn is_active(&self) -> bool {
        self.guided_share > 0.0
    }

    pub fn guided_density(&self, profile: &Profile, prior: &Prior, object: &UnknownObject) -> f64 {
        if !profile.is_usable() {
            return 0.0;
        }
        let mut x_density = 0.0;
        let mut target_depth = f64::NAN;
        for grid_cell in &profile.grid_cells {
            let half = 0.5 * grid_cell.width_m;
            if (object.x_m - grid_cell.x_m).abs() <= half {
                x_density = grid_cell.weight / profile.total / grid_cell.width_m;
                target_depth = grid_cell.depth_m;
                break;
            }
        }
        if x_density <= 0.0 || !target_depth.is_finite() {
            return 0.0;
        }
        if (object.depth_m - target_depth).abs() > self.window_z_m {
            return 0.0;
        }
        let z_density = 1.0 / (2.0 * self.window_z_m);
        let (low_l, high_l) = object.nature.half_lengths_m();
        if object.half_length_m < low_l || object.half_length_m > high_l {
            return 0.0;
        }
        let nature_density = object.nature.weight() / prior.total_weight();
        x_density * z_density * nature_density / (high_l - low_l)
    }

    pub fn density(&self, profile: &Profile, prior: &Prior, object: &UnknownObject) -> f64 {
        if !self.is_active() || !profile.is_usable() {
            return prior.object_density(object);
        }
        self.guided_share * self.guided_density(profile, prior, object)
            + (1.0 - self.guided_share) * prior.object_density(object)
    }

    pub fn draw(&self, profile: &Profile, prior: &Prior, sampler: &mut Sampler) -> UnknownObject {
        let guide = self.is_active() && profile.is_usable() && sampler.chance(self.guided_share);
        if !guide {
            return prior.draw_an_object(sampler);
        }
        let threshold = sampler.between(0.0, profile.total);
        let mut cumul = 0.0;
        let mut chosen = profile.grid_cells[0];
        for grid_cell in &profile.grid_cells {
            cumul += grid_cell.weight;
            if threshold <= cumul {
                chosen = *grid_cell;
                break;
            }
        }
        let half = 0.5 * chosen.width_m;
        let x_m = sampler.between(chosen.x_m - half, chosen.x_m + half);
        let depth_m = sampler.between(
            chosen.depth_m - self.window_z_m,
            chosen.depth_m + self.window_z_m,
        );
        let model = prior.draw_an_object(sampler);
        let (low_l, high_l) = model.nature.half_lengths_m();
        UnknownObject::new(x_m, depth_m, sampler.between(low_l, high_l), model.nature)
    }
}

pub fn scene_of(model: &FastModel, state: &State) -> Option<Scene> {
    model.state_scene(state).ok()
}

pub fn suggestible_natures() -> Vec<Nature> {
    Nature::every().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::Template;
    use crate::experiments::table;
    use crate::objects_bench::{generate_objects_bench, ObjectsBenchSettings};

    fn case() -> (FastModel, Vec<Measurement>, State, Prior) {
        let settings = ObjectsBenchSettings::de_reference(1, 31, table());
        let bench = generate_objects_bench(&settings).unwrap();
        let case = bench.into_iter().next().unwrap();
        let measurements: Vec<Measurement> =
            case.measurements.every().into_iter().cloned().collect();
        (
            settings.model().unwrap(),
            measurements,
            case.truth,
            settings.prior(),
        )
    }

    #[test]
    fn profile_without_radar_is_empty() {
        let (model, _, truth, _) = case();
        let profile = residual_profile(&model, &truth, &[], 2.0, 0.05);
        assert!(!profile.is_usable());
        assert_eq!(profile.grid_cells.len(), 0);
    }

    #[test]
    fn profile_weighs_traces_where_an_object_is_missing() {
        let (model, measurements, truth, _) = case();
        let list: Vec<&Measurement> = measurements.iter().collect();
        let empty = State::empty(truth.background);
        let profile = residual_profile(&model, &empty, &list, 2.0, 0.05);
        if !truth.objects.is_empty() {
            assert!(profile.is_usable());
            assert!(profile
                .grid_cells
                .iter()
                .any(|grid_cell| grid_cell.weight > 0.06));
            for grid_cell in &profile.grid_cells {
                assert!(grid_cell.depth_m > 0.0 && grid_cell.depth_m < 10.0);
            }
        }
    }

    #[test]
    fn draw_density_is_the_stated_one() {
        let (model, measurements, truth, prior) = case();
        let list: Vec<&Measurement> = measurements.iter().collect();
        let empty = State::empty(truth.background);
        let proposer = Proposer::de_reference();
        let profile = residual_profile(&model, &empty, &list, proposer.exponent, proposer.floor);
        if !profile.is_usable() {
            return;
        }
        let mut sampler = Sampler::from_seed(7);
        let how_many = 40_000;
        let target = profile.grid_cells[profile.grid_cells.len() / 2];
        let half = 0.5 * target.width_m;
        let mut inside = 0;
        for _ in 0..how_many {
            let object = proposer.draw(&profile, &prior, &mut sampler);
            if (object.x_m - target.x_m).abs() <= half
                && (object.depth_m - target.depth_m).abs() <= proposer.window_z_m
            {
                inside += 1;
            }
        }
        let expected_value = proposer.guided_share * target.weight / profile.total
            + (1.0 - proposer.guided_share) * 2.0 * proposer.window_z_m * target.width_m * 0.02;
        let obtained_value = inside as f64 / how_many as f64;
        assert!(
            (obtained_value - expected_value).abs() < 0.03,
            "obtained {obtained_value:.3}, expected about {expected_value:.3}"
        );
    }

    #[test]
    fn without_usable_profile_density_is_prior() {
        let (_, _, _, prior) = case();
        let proposer = Proposer::de_reference();
        let object = UnknownObject::new(10.0, 1.2, 1.0, Nature::Burial);
        assert_eq!(
            proposer.density(&Profile::empty(), &prior, &object),
            prior.object_density(&object)
        );
    }

    #[test]
    fn disabled_proposer_equals_prior_exactly() {
        let (_, _, truth, prior) = case();
        let off = Proposer::off();
        let object = UnknownObject::new(10.0, 1.2, 1.0, Nature::Burial);
        assert!(!off.is_active());
        assert_eq!(
            off.density(&Profile::empty(), &prior, &object),
            prior.object_density(&object)
        );
        let mut one = Sampler::from_seed(5);
        let mut two = Sampler::from_seed(5);
        assert_eq!(
            off.draw(&Profile::empty(), &prior, &mut one),
            prior.draw_an_object(&mut two)
        );
        assert!(truth.background.porosity > 0.0);
        assert_eq!(suggestible_natures().len(), 5);
    }

    #[test]
    fn density_is_zero_outside_guided_window_but_never_zero_overall() {
        let (model, measurements, truth, prior) = case();
        let list: Vec<&Measurement> = measurements.iter().collect();
        let empty = State::empty(truth.background);
        let proposer = Proposer::de_reference();
        let profile = residual_profile(&model, &empty, &list, proposer.exponent, proposer.floor);
        let far = UnknownObject::new(10.0, 2.4, 2.0, Nature::UtilityVoid);
        assert_eq!(proposer.guided_density(&profile, &prior, &far), 0.0);
        assert!(proposer.density(&profile, &prior, &far) > 0.0);
        assert!(Template::de_reference().length_m > 0.0);
    }
}
