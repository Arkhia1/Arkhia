use serde::{Deserialize, Serialize};

use crate::error::{check_fraction, check_positive, check_strictly_positive, GprError};
use crate::materials::{Material, MaterialTable};
use crate::numbers::Number;
use crate::units::VACUUM_SPEED;

pub const WATER_PERMITTIVITY: f64 = 80.1;

pub const AIR_PERMITTIVITY: f64 = 1.0;

pub const WATER_DENSITY: f64 = 998.2;

pub const AIR_DENSITY: f64 = 1.2;

pub const PURE_WATER_CONDUCTIVITY: f64 = 0.005;

pub const CONDUCTIVITY_PER_GRAM_PER_LITER: f64 = 0.15;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Latents {
    pub porosity: f64,
    pub water_saturation: f64,
    pub salinity_g_per_liter: f64,
    pub material: String,
    #[serde(default)]
    pub temperature_c: Option<f64>,
}

impl Latents {
    pub fn dry(material: &str, porosity: f64) -> Self {
        Latents {
            porosity,
            water_saturation: 0.0,
            salinity_g_per_liter: 0.0,
            material: material.to_string(),
            temperature_c: None,
        }
    }

    pub fn wet(material: &str, porosity: f64, water_saturation: f64) -> Self {
        Latents {
            porosity,
            water_saturation,
            salinity_g_per_liter: 0.0,
            material: material.to_string(),
            temperature_c: None,
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        check_fraction("porosity", self.porosity)?;
        check_fraction("water_saturation", self.water_saturation)?;
        check_positive("salinity_g_per_liter", self.salinity_g_per_liter)?;
        if self.material.trim().is_empty() {
            return Err(GprError::UnknownMaterial("(empty)".to_string()));
        }
        Ok(())
    }

    pub fn water_content(&self) -> Result<f64, GprError> {
        self.check()?;
        Ok(self.porosity * self.water_saturation)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Properties {
    pub permittivity: f64,
    pub conductivity: f64,
    pub density: f64,
    pub speed_m_per_s: f64,
}

pub fn water_conductivity(salinity_g_per_liter: f64) -> Result<f64, GprError> {
    check_positive("salinity_g_per_liter", salinity_g_per_liter)?;
    Ok(generic_water_conductivity(salinity_g_per_liter))
}

pub fn generic_water_conductivity<N: Number>(salinity_g_per_liter: N) -> N {
    N::constant(PURE_WATER_CONDUCTIVITY)
        + N::constant(CONDUCTIVITY_PER_GRAM_PER_LITER) * salinity_g_per_liter
}

pub fn crim_permittivity(
    porosity: f64,
    water_saturation: f64,
    solid_permittivity: f64,
) -> Result<f64, GprError> {
    check_fraction("porosity", porosity)?;
    check_fraction("water_saturation", water_saturation)?;
    if solid_permittivity < 1.0 {
        return Err(GprError::out_of_domain(
            "solid_permittivity",
            solid_permittivity,
            ">= 1",
        ));
    }
    Ok(generic_crim_permittivity(
        porosity,
        water_saturation,
        solid_permittivity,
    ))
}

pub fn generic_crim_permittivity<N: Number>(
    porosity: N,
    water_saturation: N,
    solid_permittivity: N,
) -> N {
    let one = N::constant(1.0);
    let root = (one - porosity) * solid_permittivity.root()
        + porosity * water_saturation * N::constant(WATER_PERMITTIVITY).root()
        + porosity * (one - water_saturation) * N::constant(AIR_PERMITTIVITY).root();
    root * root
}

pub fn mixture_density(
    porosity: f64,
    water_saturation: f64,
    solid_density: f64,
) -> Result<f64, GprError> {
    check_fraction("porosity", porosity)?;
    check_fraction("water_saturation", water_saturation)?;
    check_strictly_positive("solid_density", solid_density)?;
    Ok(generic_mixture_density(
        porosity,
        water_saturation,
        solid_density,
    ))
}

pub fn generic_mixture_density<N: Number>(porosity: N, water_saturation: N, solid_density: N) -> N {
    let one = N::constant(1.0);
    (one - porosity) * solid_density
        + porosity * water_saturation * N::constant(WATER_DENSITY)
        + porosity * (one - water_saturation) * N::constant(AIR_DENSITY)
}

pub fn archie_conductivity(
    porosity: f64,
    water_saturation: f64,
    salinity_g_per_liter: f64,
    factor_a: f64,
    exponent_m: f64,
    exponent_n: f64,
    solid_conductivity: f64,
) -> Result<f64, GprError> {
    check_fraction("porosity", porosity)?;
    check_fraction("water_saturation", water_saturation)?;
    check_strictly_positive("factor_a", factor_a)?;
    check_positive("solid_conductivity", solid_conductivity)?;
    Ok(generic_archie_conductivity(
        porosity,
        water_saturation,
        salinity_g_per_liter,
        factor_a,
        exponent_m,
        exponent_n,
        solid_conductivity,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn generic_archie_conductivity<N: Number>(
    porosity: N,
    water_saturation: N,
    salinity_g_per_liter: N,
    factor_a: f64,
    exponent_m: f64,
    exponent_n: f64,
    solid_conductivity: N,
) -> N {
    let water_sigma = generic_water_conductivity(salinity_g_per_liter);
    N::constant(1.0 / factor_a)
        * porosity.power(exponent_m)
        * water_saturation.power(exponent_n)
        * water_sigma
        + solid_conductivity
}

pub fn topp_permittivity(water_content: f64) -> Result<f64, GprError> {
    check_fraction("water_content", water_content)?;
    let t = water_content;
    Ok(3.03 + 9.3 * t + 146.0 * t * t - 76.7 * t * t * t)
}

pub fn wave_speed(relative_permittivity: f64) -> Result<f64, GprError> {
    if relative_permittivity < 1.0 {
        return Err(GprError::out_of_domain(
            "relative_permittivity",
            relative_permittivity,
            ">= 1",
        ));
    }
    Ok(VACUUM_SPEED / relative_permittivity.sqrt())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericProperties<N: Number> {
    pub permittivity: N,
    pub conductivity: N,
    pub density: N,
}

pub fn generic_properties<N: Number>(
    porosity: N,
    water_saturation: N,
    salinity_g_per_liter: N,
    material: &Material,
    archie_exponents: (f64, f64, f64),
) -> NumericProperties<N> {
    let (factor_a, exponent_m, exponent_n) = archie_exponents;
    NumericProperties {
        permittivity: generic_crim_permittivity(
            porosity,
            water_saturation,
            N::constant(material.solid_permittivity),
        ),
        conductivity: generic_archie_conductivity(
            porosity,
            water_saturation,
            salinity_g_per_liter,
            factor_a,
            exponent_m,
            exponent_n,
            N::constant(material.solid_conductivity),
        ),
        density: generic_mixture_density(
            porosity,
            water_saturation,
            N::constant(material.solid_density),
        ),
    }
}

pub fn properties(latents: &Latents, table: &MaterialTable) -> Result<Properties, GprError> {
    latents.check()?;
    let material: &Material = table.material(&latents.material)?;
    let (a, m, n) = table.archie_exponents(material);

    let permittivity = crim_permittivity(
        latents.porosity,
        latents.water_saturation,
        material.solid_permittivity,
    )?;
    let conductivity = archie_conductivity(
        latents.porosity,
        latents.water_saturation,
        latents.salinity_g_per_liter,
        a,
        m,
        n,
        material.solid_conductivity,
    )?;
    let density = mixture_density(
        latents.porosity,
        latents.water_saturation,
        material.solid_density,
    )?;
    let speed_m_per_s = wave_speed(permittivity)?;

    Ok(Properties {
        permittivity,
        conductivity,
        density,
        speed_m_per_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    fn table() -> MaterialTable {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    #[test]
    fn crim_without_porosity_returns_the_matrix() {
        assert!(close(crim_permittivity(0.0, 0.0, 4.7).unwrap(), 4.7));
    }

    #[test]
    fn crim_all_water_returns_water() {
        assert!(close(
            crim_permittivity(1.0, 1.0, 4.7).unwrap(),
            WATER_PERMITTIVITY
        ));
    }

    #[test]
    fn crim_all_air_returns_air() {
        assert!(close(crim_permittivity(1.0, 0.0, 4.7).unwrap(), 1.0));
    }

    #[test]
    fn crim_grows_with_water() {
        let mut previous = 0.0;
        for i in 0..=10 {
            let value = crim_permittivity(0.4, f64::from(i) / 10.0, 4.7).unwrap();
            assert!(value > previous, "not monotone at Sw = {i}/10");
            previous = value;
        }
    }

    #[test]
    fn crim_on_dry_sand_falls_in_literature_range() {
        let eps = crim_permittivity(0.35, 0.0, 4.7).unwrap();
        assert!((2.5..=3.5).contains(&eps), "{eps}");
    }

    #[test]
    fn crim_rejects_absurd_inputs() {
        assert!(crim_permittivity(1.5, 0.5, 4.7).is_err());
        assert!(crim_permittivity(0.3, -0.1, 4.7).is_err());
        assert!(crim_permittivity(0.3, 0.5, 0.5).is_err());
        assert!(crim_permittivity(f64::NAN, 0.5, 4.7).is_err());
    }

    #[test]
    fn crim_agrees_with_topp_at_calibration_porosity() {
        let porosity = 0.45;
        for theta in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40] {
            let crim = crim_permittivity(porosity, theta / porosity, 4.7).unwrap();
            let topp = topp_permittivity(theta).unwrap();
            let gap = (crim - topp).abs() / topp;
            assert!(
                gap < 0.15,
                "theta = {theta}: CRIM {crim:.3} versus Topp {topp:.3}, gap {:.1} %",
                100.0 * gap
            );
        }
    }

    #[test]
    fn topp_only_holds_near_its_calibration_porosity() {
        let theta = 0.15;
        let topp = topp_permittivity(theta).unwrap();
        let compact = crim_permittivity(0.30, theta / 0.30, 5.0).unwrap();
        assert!(compact > topp);
        assert!((compact - topp).abs() / topp > 0.15);
    }

    #[test]
    fn topp_on_two_points_computed_by_hand() {
        assert!((topp_permittivity(0.10).unwrap() - 5.3433).abs() < 1e-4);
        assert!((topp_permittivity(0.30).unwrap() - 16.8891).abs() < 1e-4);
    }

    #[test]
    fn topp_at_zero_water_gives_dry_soil_of_fit() {
        assert!(close(topp_permittivity(0.0).unwrap(), 3.03));
    }

    #[test]
    fn archie_formation_factor_computed_by_hand() {
        let water_sigma = water_conductivity(0.0).unwrap();
        let expected = water_sigma * 0.3 * 0.3;
        let obtained = archie_conductivity(0.3, 1.0, 0.0, 1.0, 2.0, 2.0, 0.0).unwrap();
        assert!(close(obtained, expected), "{obtained} versus {expected}");
    }

    #[test]
    fn archie_at_half_saturation_divides_by_four() {
        let full = archie_conductivity(0.3, 1.0, 0.0, 1.0, 2.0, 2.0, 0.0).unwrap();
        let half_value = archie_conductivity(0.3, 0.5, 0.0, 1.0, 2.0, 2.0, 0.0).unwrap();
        assert!(close(half_value, full / 4.0));
    }

    #[test]
    fn archie_adds_matrix_conduction() {
        let without = archie_conductivity(0.3, 1.0, 0.0, 1.0, 2.0, 2.0, 0.0).unwrap();
        let with = archie_conductivity(0.3, 1.0, 0.0, 1.0, 2.0, 2.0, 2.0e-3).unwrap();
        assert!(close(with - without, 2.0e-3));
    }

    #[test]
    fn archie_rejects_zero_a_factor() {
        assert!(archie_conductivity(0.3, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0).is_err());
    }

    #[test]
    fn seawater_conductivity_is_five_siemens_per_meter() {
        let sigma = water_conductivity(35.0).unwrap();
        assert!((sigma - 5.3).abs() / 5.3 < 0.02, "{sigma}");
    }

    #[test]
    fn water_conductivity_grows_with_salt() {
        assert!(water_conductivity(10.0).unwrap() > water_conductivity(1.0).unwrap());
        assert!(water_conductivity(0.0).unwrap() > 0.0);
        assert!(water_conductivity(-1.0).is_err());
    }

    #[test]
    fn saline_clay_is_highly_conductive() {
        let sigma = archie_conductivity(0.50, 1.0, 35.0, 1.0, 2.2, 2.0, 2.0e-3).unwrap();
        assert!(sigma > 1.0, "{sigma}");
    }

    #[test]
    fn saturated_sand_density_computed_by_hand() {
        let density = mixture_density(0.40, 1.0, 2650.0).unwrap();
        assert!((density - 1989.28).abs() < 1e-9, "{density}");
    }

    #[test]
    fn dry_sand_density_has_usual_order_of_magnitude() {
        let density = mixture_density(0.40, 0.0, 2650.0).unwrap();
        assert!((density - 1590.0).abs() / 1590.0 < 0.01, "{density}");
    }

    #[test]
    fn earth_density_from_project_calculations() {
        let density = mixture_density(0.25, 0.30, 2400.0).unwrap();
        assert!((1700.0..=1900.0).contains(&density), "{density}");
    }

    #[test]
    fn density_rejects_zero_matrix() {
        assert!(mixture_density(0.3, 0.5, 0.0).is_err());
    }

    #[test]
    fn speed_in_vacuum_is_light_speed() {
        assert!(close(wave_speed(1.0).unwrap(), VACUUM_SPEED));
    }

    #[test]
    fn speed_in_wet_clay_is_seven_centimeters_per_nanosecond() {
        let v_m_per_ns = wave_speed(20.0).unwrap() * 1e-9;
        assert!((v_m_per_ns - 0.067).abs() < 0.001, "{v_m_per_ns}");
    }

    #[test]
    fn speed_decreases_as_permittivity_rises() {
        assert!(wave_speed(4.0).unwrap() > wave_speed(9.0).unwrap());
        assert!(wave_speed(9.0).unwrap() > wave_speed(80.1).unwrap());
    }

    #[test]
    fn permittivity_below_one_has_no_speed() {
        assert!(wave_speed(0.5).is_err());
    }

    #[test]
    fn water_content_is_porosity_times_saturation() {
        let latents = Latents::wet("sand", 0.4, 0.5);
        assert!(close(latents.water_content().unwrap(), 0.20));
    }

    #[test]
    fn latents_without_material_are_rejected() {
        let mut latents = Latents::dry("sand", 0.3);
        latents.material = "   ".to_string();
        assert!(latents.check().is_err());
    }

    #[test]
    fn out_of_domain_latents_are_rejected() {
        let mut latents = Latents::wet("sand", 0.4, 0.5);
        latents.porosity = 1.2;
        assert!(latents.check().is_err());
        latents.porosity = 0.4;
        latents.salinity_g_per_liter = -1.0;
        assert!(latents.check().is_err());
    }

    #[test]
    fn full_law_on_wet_urban_fill() {
        let table = table();
        let latents = Latents::wet("urban_fill", 0.30, 0.50);
        let p = properties(&latents, &table).unwrap();
        assert!((8.0..=12.0).contains(&p.permittivity), "{}", p.permittivity);
        let v_m_per_ns = p.speed_m_per_s * 1e-9;
        assert!((0.05..=0.12).contains(&v_m_per_ns), "{v_m_per_ns}");
        assert!((1800.0..=2100.0).contains(&p.density), "{}", p.density);
        assert!(p.conductivity > 0.0, "{}", p.conductivity);
        assert!(p.conductivity < 0.1, "{}", p.conductivity);
    }

    #[test]
    fn full_law_on_air_gives_electrical_vacuum() {
        let table = table();
        let latents = Latents::dry("air", 0.0);
        let p = properties(&latents, &table).unwrap();
        assert!(close(p.permittivity, 1.0));
        assert!(close(p.speed_m_per_s, VACUUM_SPEED));
    }

    #[test]
    fn full_law_rejects_material_missing_from_table() {
        let table = table();
        let latents = Latents::dry("adamantium", 0.1);
        assert!(properties(&latents, &table).is_err());
    }

    #[test]
    fn empty_vault_contrasts_strongly_with_soil() {
        let table = table();
        let soil = properties(&Latents::wet("urban_fill", 0.30, 0.50), &table).unwrap();
        let empty = properties(&Latents::dry("air", 0.0), &table).unwrap();
        assert!(soil.permittivity > 5.0 * empty.permittivity);
        assert!(soil.density > 1000.0 * empty.density);
    }
}
