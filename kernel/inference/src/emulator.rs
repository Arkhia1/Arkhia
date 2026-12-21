use base::error::{check_positive, GprError};
use physics::muons::flux_beyond;

pub const MAX_MASS_G_PER_CM2: f64 = 2_500.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Emulator {
    pub masses: Vec<f64>,
    pub log_flux: Vec<f64>,
    pub points_integration: usize,
}

impl Emulator {
    pub fn build(how_many: usize, points_integration: usize) -> Result<Self, GprError> {
        if how_many < 3 {
            return Err(GprError::MalformedFile(
                "a table of fewer than three points interpolates nothing".to_string(),
            ));
        }
        let masses: Vec<f64> = (0..how_many)
            .map(|rank| {
                let share = rank as f64 / (how_many - 1) as f64;
                MAX_MASS_G_PER_CM2 * share * share
            })
            .collect();
        let mut log_flux = Vec::with_capacity(masses.len());
        for mass in &masses {
            let flux = flux_beyond(*mass, points_integration)?;
            log_flux.push(flux.max(1e-300).ln());
        }
        Ok(Emulator {
            masses,
            log_flux,
            points_integration,
        })
    }

    pub fn de_reference() -> Result<Self, GprError> {
        Emulator::build(256, 2_000)
    }

    pub fn flux(&self, mass_g_per_cm2: f64) -> Result<f64, GprError> {
        check_positive("mass_g_per_cm2", mass_g_per_cm2)?;
        let mass = mass_g_per_cm2;
        if mass > MAX_MASS_G_PER_CM2 {
            return flux_beyond(mass, self.points_integration);
        }
        let rank = match self.masses.binary_search_by(|bound| bound.total_cmp(&mass)) {
            Ok(exact) => return Ok(self.log_flux[exact].exp()),
            Err(after) => after.clamp(1, self.masses.len() - 1),
        };
        let (low, high) = (self.masses[rank - 1], self.masses[rank]);
        let share = (mass - low) / (high - low);
        Ok((self.log_flux[rank - 1] * (1.0 - share) + self.log_flux[rank] * share).exp())
    }

    pub fn max_gap(&self, how_many: usize) -> Result<f64, GprError> {
        let mut worst = 0.0_f64;
        for rank in 0..how_many {
            let share = (rank as f64 + 0.5) / how_many as f64;
            let mass = MAX_MASS_G_PER_CM2 * share * share;
            let exact = flux_beyond(mass, self.points_integration)?;
            if exact <= 0.0 {
                continue;
            }
            worst = worst.max(((self.flux(mass)? - exact) / exact).abs());
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_follows_exact_physics_to_one_per_mille() {
        let emulator = Emulator::de_reference().unwrap();
        let gap = emulator.max_gap(400).unwrap();
        assert!(gap < 1e-3, "maximum relative gap {gap:.2e}");
    }

    #[test]
    fn emulated_flux_decreases_from_surface_like_physics() {
        let emulator = Emulator::de_reference().unwrap();
        let mut previous = f64::INFINITY;
        for centimeters in (0..=500).step_by(10) {
            let flux = emulator.flux(centimeters as f64 * 0.2).unwrap();
            assert!(flux < previous, "at {centimeters} cm: {flux}");
            previous = flux;
        }
    }

    #[test]
    fn outside_the_table_the_emulator_returns_exact_physics() {
        let emulator = Emulator::de_reference().unwrap();
        let mass = 2.0 * MAX_MASS_G_PER_CM2;
        assert_eq!(
            emulator.flux(mass).unwrap(),
            flux_beyond(mass, emulator.points_integration).unwrap()
        );
    }

    #[test]
    fn negative_or_undefined_mass_is_rejected() {
        let emulator = Emulator::build(8, 200).unwrap();
        assert!(emulator.flux(-10.0).is_err());
        assert!(emulator.flux(f64::NAN).is_err());
    }

    #[test]
    fn too_short_table_is_rejected() {
        assert!(Emulator::build(2, 100).is_err());
        let coarse = Emulator::build(4, 500).unwrap();
        let gap = coarse.max_gap(100).unwrap();
        assert!(gap > 1e-3, "a four-point table should be bad");
    }
}
