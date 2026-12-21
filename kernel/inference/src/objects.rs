use base::error::GprError;
use base::petrophysics::Latents;
use base::scene::{Geometry, ObjectType};
use scenes::sampler::Sampler;
use serde::{Deserialize, Serialize};

use crate::direct::Template;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Nature {
    Utility,
    Burial,
    UtilityVoid,
    MasonryVoid,
    Fill,
}

impl Nature {
    pub fn every() -> [Nature; 5] {
        [
            Nature::Utility,
            Nature::Burial,
            Nature::UtilityVoid,
            Nature::MasonryVoid,
            Nature::Fill,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            Nature::Utility => "utility",
            Nature::Burial => "burial",
            Nature::UtilityVoid => "utility void",
            Nature::MasonryVoid => "masonry void",
            Nature::Fill => "filled pit",
        }
    }

    pub fn is_funerary(&self) -> bool {
        matches!(self, Nature::Burial | Nature::MasonryVoid)
    }

    pub fn weight(&self) -> f64 {
        match self {
            Nature::Utility => 3.0,
            Nature::Burial => 1.0,
            Nature::Fill => 1.0,
            Nature::UtilityVoid => 0.5,
            Nature::MasonryVoid => 0.5,
        }
    }

    pub fn depths_m(&self) -> (f64, f64) {
        match self {
            Nature::Utility => (0.45, 1.60),
            Nature::Burial => (0.60, 2.20),
            Nature::UtilityVoid => (1.00, 2.40),
            Nature::MasonryVoid => (1.00, 2.40),
            Nature::Fill => (0.60, 2.20),
        }
    }

    pub fn half_lengths_m(&self) -> (f64, f64) {
        match self {
            Nature::Utility => (0.10, 0.40),
            Nature::Burial => (0.70, 1.40),
            Nature::UtilityVoid => (1.50, 3.00),
            Nature::MasonryVoid => (1.00, 2.00),
            Nature::Fill => (0.60, 1.60),
        }
    }

    pub fn geometry(&self, half_length_m: f64) -> Geometry {
        match self {
            Nature::Utility => Geometry::Cylinder {
                radius_m: half_length_m,
                length_m: 4.0,
            },
            Nature::Burial => Geometry::Box {
                half_x_m: half_length_m,
                half_y_m: 0.30,
                half_z_m: 0.25,
            },
            Nature::UtilityVoid => Geometry::Box {
                half_x_m: half_length_m,
                half_y_m: 0.80,
                half_z_m: 0.60,
            },
            Nature::MasonryVoid => Geometry::Box {
                half_x_m: half_length_m,
                half_y_m: 0.70,
                half_z_m: 0.55,
            },
            Nature::Fill => Geometry::Box {
                half_x_m: half_length_m,
                half_y_m: 0.40,
                half_z_m: 0.45,
            },
        }
    }

    pub fn latents(&self) -> Latents {
        match self {
            Nature::Utility => Latents::dry("pvc", 0.02),
            Nature::Burial => Latents::dry("air", 0.0),
            Nature::UtilityVoid => Latents::dry("air", 0.0),
            Nature::MasonryVoid => Latents::wet("building_limestone", 0.12, 0.4),
            Nature::Fill => Latents::wet("urban_fill", 0.44, 0.55),
        }
    }

    pub fn object_type(&self) -> ObjectType {
        match self {
            Nature::Utility => ObjectType::Utility,
            Nature::Burial => ObjectType::Coffin,
            Nature::UtilityVoid => ObjectType::WalledVoid,
            Nature::MasonryVoid => ObjectType::Vault,
            Nature::Fill => ObjectType::Pit,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnknownObject {
    pub x_m: f64,
    pub depth_m: f64,
    pub half_length_m: f64,
    pub nature: Nature,
}

impl UnknownObject {
    pub fn new(x_m: f64, depth_m: f64, half_length_m: f64, nature: Nature) -> Self {
        UnknownObject {
            x_m,
            depth_m,
            half_length_m,
            nature,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnknownBackground {
    pub porosity: f64,
    pub asphalt_thickness_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub background: UnknownBackground,
    pub objects: Vec<UnknownObject>,
}

impl State {
    pub fn empty(background: UnknownBackground) -> Self {
        State {
            background,
            objects: Vec::new(),
        }
    }

    pub fn count(&self) -> usize {
        self.objects.len()
    }

    pub fn objects_of(&self, nature: Nature) -> Vec<&UnknownObject> {
        self.objects
            .iter()
            .filter(|object| object.nature == nature)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    pub intensity: f64,
    pub max_objects: usize,
    pub length_m: f64,
    pub margin_m: f64,
    pub porosity: (f64, f64),
    pub asphalt_m: (f64, f64),
}

impl Prior {
    pub fn de_reference(template: &Template) -> Self {
        Prior {
            intensity: 1.5,
            max_objects: 6,
            length_m: template.length_m,
            margin_m: 1.0,
            porosity: (0.15, 0.55),
            asphalt_m: (0.06, 0.20),
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        base::error::check_strictly_positive("intensity", self.intensity)?;
        if self.max_objects == 0 {
            return Err(GprError::MalformedFile(
                "a prior that forbids every object cannot find anything".to_string(),
            ));
        }
        if self.length_m <= 2.0 * self.margin_m {
            return Err(GprError::out_of_domain(
                "margin_m",
                self.margin_m,
                "a margin that leaves room in the profile",
            ));
        }
        Ok(())
    }

    pub fn x_bounds(&self) -> (f64, f64) {
        (self.margin_m, self.length_m - self.margin_m)
    }

    pub fn nature_probability(&self, nature: Nature, object: &UnknownObject) -> f64 {
        let total: f64 = Nature::every()
            .iter()
            .map(|candidate| self.joint_weight(*candidate, object))
            .sum();
        if total <= 0.0 {
            return 0.0;
        }
        self.joint_weight(nature, object) / total
    }

    fn joint_weight(&self, nature: Nature, object: &UnknownObject) -> f64 {
        if !self.fits(nature, object) {
            return 0.0;
        }
        nature.weight() * self.geometric_density(nature)
    }

    pub fn fits(&self, nature: Nature, object: &UnknownObject) -> bool {
        let (low_z, high_z) = nature.depths_m();
        let (low_l, high_l) = nature.half_lengths_m();
        object.depth_m >= low_z
            && object.depth_m <= high_z
            && object.half_length_m >= low_l
            && object.half_length_m <= high_l
    }

    pub fn total_weight(&self) -> f64 {
        Nature::every().iter().map(|nature| nature.weight()).sum()
    }

    pub fn object_density(&self, object: &UnknownObject) -> f64 {
        if !self.fits(object.nature, object) {
            return 0.0;
        }
        let (low_x, high_x) = self.x_bounds();
        if object.x_m < low_x || object.x_m > high_x {
            return 0.0;
        }
        object.nature.weight() / self.total_weight() * self.geometric_density(object.nature)
            / (high_x - low_x)
    }

    pub fn draw_an_object(&self, sampler: &mut Sampler) -> UnknownObject {
        let threshold = sampler.between(0.0, self.total_weight());
        let mut cumul = 0.0;
        let mut chosen = Nature::Utility;
        for nature in Nature::every() {
            cumul += nature.weight();
            if threshold <= cumul {
                chosen = nature;
                break;
            }
        }
        let (low_z, high_z) = chosen.depths_m();
        let (low_l, high_l) = chosen.half_lengths_m();
        let (low_x, high_x) = self.x_bounds();
        UnknownObject::new(
            sampler.between(low_x, high_x),
            sampler.between(low_z, high_z),
            sampler.between(low_l, high_l),
            chosen,
        )
    }

    pub fn draw_background(&self, sampler: &mut Sampler) -> UnknownBackground {
        UnknownBackground {
            porosity: sampler.between(self.porosity.0, self.porosity.1),
            asphalt_thickness_m: sampler.between(self.asphalt_m.0, self.asphalt_m.1),
        }
    }

    pub fn central_background(&self) -> UnknownBackground {
        UnknownBackground {
            porosity: 0.5 * (self.porosity.0 + self.porosity.1),
            asphalt_thickness_m: 0.5 * (self.asphalt_m.0 + self.asphalt_m.1),
        }
    }

    pub fn geometric_density(&self, nature: Nature) -> f64 {
        let (low_z, high_z) = nature.depths_m();
        let (low_l, high_l) = nature.half_lengths_m();
        1.0 / ((high_z - low_z) * (high_l - low_l))
    }

    pub fn log_density(&self, state: &State) -> f64 {
        if state.count() > self.max_objects {
            return f64::NEG_INFINITY;
        }
        if state.background.porosity < self.porosity.0
            || state.background.porosity > self.porosity.1
            || state.background.asphalt_thickness_m < self.asphalt_m.0
            || state.background.asphalt_thickness_m > self.asphalt_m.1
        {
            return f64::NEG_INFINITY;
        }
        let mut total = state.count() as f64 * self.intensity.ln();
        for object in &state.objects {
            let density = self.object_density(object);
            if density <= 0.0 {
                return f64::NEG_INFINITY;
            }
            total += density.ln();
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prior() -> Prior {
        Prior::de_reference(&Template::de_reference())
    }

    #[test]
    fn utility_is_three_times_more_likely_at_equal_geometry() {
        let small = UnknownObject::new(10.0, 0.80, 0.20, Nature::Utility);
        assert_eq!(prior().nature_probability(Nature::Utility, &small), 1.0);
        let long = UnknownObject::new(10.0, 1.20, 1.00, Nature::Burial);
        let prior = prior();
        assert_eq!(prior.nature_probability(Nature::Utility, &long), 0.0);
        let burial = prior.nature_probability(Nature::Burial, &long);
        let masonry = prior.nature_probability(Nature::MasonryVoid, &long);
        assert!(burial > masonry, "{burial} versus {masonry}");
    }

    #[test]
    fn prior_density_is_that_of_the_draw() {
        let prior = prior();
        let mut sampler = Sampler::from_seed(7);
        let how_many = 20_000;
        let mut utilities = 0;
        for _ in 0..how_many {
            let object = prior.draw_an_object(&mut sampler);
            assert!(prior.object_density(&object) > 0.0);
            if object.nature == Nature::Utility {
                utilities += 1;
            }
        }
        let share = utilities as f64 / how_many as f64;
        assert!((share - 0.5).abs() < 0.02, "{share}");
    }

    #[test]
    fn nature_outside_its_ranges_has_zero_density() {
        let prior = prior();
        let absurd = UnknownObject::new(10.0, 0.80, 3.00, Nature::Utility);
        assert_eq!(prior.object_density(&absurd), 0.0);
        let outside = UnknownObject::new(-5.0, 0.80, 0.20, Nature::Utility);
        assert_eq!(prior.object_density(&outside), 0.0);
    }

    #[test]
    fn the_count_prior_decreases_with_chosen_intensity() {
        let prior = prior();
        let background = UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        };
        let empty = State::empty(background);
        let one = State {
            background,
            objects: vec![UnknownObject::new(10.0, 0.80, 0.20, Nature::Utility)],
        };
        assert!(prior.log_density(&one) < prior.log_density(&empty));
    }

    #[test]
    fn overpopulated_or_impossible_state_is_rejected() {
        let prior = prior();
        let background = UnknownBackground {
            porosity: 0.35,
            asphalt_thickness_m: 0.12,
        };
        let too_much = State {
            background,
            objects: (0..7)
                .map(|rank| UnknownObject::new(2.0 + rank as f64, 0.80, 0.20, Nature::Utility))
                .collect(),
        };
        assert_eq!(prior.log_density(&too_much), f64::NEG_INFINITY);
        let absurd_background = State::empty(UnknownBackground {
            porosity: 0.95,
            asphalt_thickness_m: 0.12,
        });
        assert_eq!(prior.log_density(&absurd_background), f64::NEG_INFINITY);
    }

    #[test]
    fn each_nature_has_a_shape_and_a_material() {
        for nature in Nature::every() {
            let (low, high) = nature.half_lengths_m();
            let geometry = nature.geometry(0.5 * (low + high));
            assert!(matches!(
                geometry,
                Geometry::Box { .. } | Geometry::Cylinder { .. }
            ));
            assert!(!nature.latents().material.is_empty());
            assert!(!nature.label().is_empty());
        }
        assert!(Nature::Burial.is_funerary());
        assert!(!Nature::Utility.is_funerary());
    }
}
