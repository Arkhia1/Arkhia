pub const VACUUM_SPEED: f64 = 299_792_458.0;

pub const VACUUM_PERMITTIVITY: f64 = 8.854_187_812_8e-12;

pub const INCH_IN_METERS: f64 = 0.0254;

pub const FOOT_IN_METERS: f64 = 0.3048;

pub fn inches_to_meters(inches: f64) -> f64 {
    inches * INCH_IN_METERS
}

pub fn meters_to_inches(meters: f64) -> f64 {
    meters / INCH_IN_METERS
}

pub fn feet_to_meters(feet: f64) -> f64 {
    feet * FOOT_IN_METERS
}

pub fn meters_to_feet(meters: f64) -> f64 {
    meters / FOOT_IN_METERS
}

pub fn centimeters_to_meters(centimeters: f64) -> f64 {
    centimeters * 0.01
}

pub fn nanoseconds_to_seconds(nanoseconds: f64) -> f64 {
    nanoseconds * 1e-9
}

pub fn seconds_to_nanoseconds(seconds: f64) -> f64 {
    seconds * 1e9
}

pub fn megahertz_to_hertz(megahertz: f64) -> f64 {
    megahertz * 1e6
}

pub fn hertz_to_megahertz(hertz: f64) -> f64 {
    hertz * 1e-6
}

pub fn grams_per_cm3_to_kg_per_m3(grams_per_cm3: f64) -> f64 {
    grams_per_cm3 * 1000.0
}

pub fn kg_per_m3_to_grams_per_cm3(kg_per_m3: f64) -> f64 {
    kg_per_m3 * 0.001
}

pub fn grams_per_cm2_to_kg_per_m2(grams_per_cm2: f64) -> f64 {
    grams_per_cm2 * 10.0
}

pub fn degrees_to_radians(degrees: f64) -> f64 {
    degrees * std::f64::consts::PI / 180.0
}

pub fn radians_to_degrees(radians: f64) -> f64 {
    radians * 180.0 / std::f64::consts::PI
}

pub fn mev_to_joules(mega_electronvolts: f64) -> f64 {
    mega_electronvolts * 1.602_176_634e-13
}

pub fn joules_to_mev(joules: f64) -> f64 {
    joules / 1.602_176_634e-13
}

pub fn decibels_to_amplitude_ratio(decibels: f64) -> f64 {
    10.0_f64.powf(decibels / 20.0)
}

pub fn amplitude_ratio_to_decibels(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

pub fn decibels_to_power_ratio(decibels: f64) -> f64 {
    10.0_f64.powf(decibels / 10.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
    }

    #[test]
    fn one_inch_is_exactly_twenty_five_point_four_millimeters() {
        assert_eq!(inches_to_meters(1.0), 0.0254);
    }

    #[test]
    fn one_foot_is_twelve_inches() {
        assert!(close(feet_to_meters(1.0), inches_to_meters(12.0)));
    }

    #[test]
    fn length_round_trips() {
        assert!(close(meters_to_inches(inches_to_meters(7.3)), 7.3));
        assert!(close(meters_to_feet(feet_to_meters(7.3)), 7.3));
        assert!(close(centimeters_to_meters(250.0), 2.5));
    }

    #[test]
    fn usual_radar_time() {
        assert!(close(nanoseconds_to_seconds(20.0), 2.0e-8));
        assert!(close(
            seconds_to_nanoseconds(nanoseconds_to_seconds(20.0)),
            20.0
        ));
    }

    #[test]
    fn four_hundred_mhz_antenna() {
        assert!(close(megahertz_to_hertz(400.0), 4.0e8));
        assert!(close(hertz_to_megahertz(4.0e8), 400.0));
    }

    #[test]
    fn physics_note_densities() {
        assert!(close(grams_per_cm3_to_kg_per_m3(2.35), 2350.0));
        assert!(close(grams_per_cm3_to_kg_per_m3(1.8), 1800.0));
        assert!(close(kg_per_m3_to_grams_per_cm3(2350.0), 2.35));
    }

    #[test]
    fn xray_areal_masses() {
        assert!(close(grams_per_cm2_to_kg_per_m2(376.0), 3760.0));
    }

    #[test]
    fn notable_angles() {
        assert!(close(degrees_to_radians(180.0), std::f64::consts::PI));
        assert!(close(degrees_to_radians(90.0), std::f64::consts::FRAC_PI_2));
        assert!(close(radians_to_degrees(degrees_to_radians(37.5)), 37.5));
    }

    #[test]
    fn six_mev_energy() {
        let joules = mev_to_joules(6.0);
        assert!(close(joules, 9.613_059_804e-13));
        assert!(close(joules_to_mev(joules), 6.0));
    }

    #[test]
    fn twenty_decibels_equal_a_factor_ten_in_amplitude() {
        assert!(close(decibels_to_amplitude_ratio(20.0), 10.0));
        assert!(close(amplitude_ratio_to_decibels(10.0), 20.0));
        assert!(close(decibels_to_amplitude_ratio(100.0), 1e5));
    }

    #[test]
    fn ten_decibels_equal_a_factor_ten_in_power() {
        assert!(close(decibels_to_power_ratio(10.0), 10.0));
    }

    #[test]
    fn vacuum_speed_and_permittivity_are_si_values() {
        assert_eq!(VACUUM_SPEED, 299_792_458.0);
        assert!(close(VACUUM_PERMITTIVITY, 8.854_187_812_8e-12));
    }
}
