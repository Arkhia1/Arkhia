use base::petrophysics as pp;
use base::rng::Generator;

const TOLERANCE: f64 = 1e-12;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
}

fn references() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lab/references/reference-values.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "reference values unreadable ({}): {e}\n\
             Regenerate them with: python lab/generate_references.py",
            path.display()
        )
    });
    serde_json::from_str(&text).expect("the reference file must be valid JSON")
}

fn count(value: &serde_json::Value, key: &str) -> f64 {
    value
        .get(key)
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| panic!("field \"{key}\" missing or not numeric"))
}

#[test]
fn physical_constants_are_same_on_both_sides() {
    let references = references();
    let constants = &references["constants"];
    assert!(close(
        count(constants, "water_permittivity"),
        pp::WATER_PERMITTIVITY
    ));
    assert!(close(
        count(constants, "air_permittivity"),
        pp::AIR_PERMITTIVITY
    ));
    assert!(close(count(constants, "water_density"), pp::WATER_DENSITY));
    assert!(close(count(constants, "air_density"), pp::AIR_DENSITY));
    assert!(close(
        count(constants, "pure_water_conductivity"),
        pp::PURE_WATER_CONDUCTIVITY
    ));
    assert!(close(
        count(constants, "conductivity_per_gram_per_liter"),
        pp::CONDUCTIVITY_PER_GRAM_PER_LITER
    ));
}

#[test]
fn crim_permittivity_is_same_on_both_sides() {
    let references = references();
    let case = references["crim"].as_array().expect("list of CRIM cases");
    assert!(!case.is_empty());
    for case in case {
        let name = case["name"].as_str().unwrap_or("(no name)");
        let obtained = pp::crim_permittivity(
            count(case, "porosity"),
            count(case, "saturation"),
            count(case, "solid_permittivity"),
        )
        .unwrap_or_else(|e| panic!("case \"{name}\" rejected by the kernel: {e}"));
        let expected = count(case, "permittivity");
        assert!(
            close(obtained, expected),
            "case \"{name}\": Rust {obtained} versus Python {expected}"
        );

        let speed = pp::wave_speed(obtained).unwrap();
        assert!(
            close(speed, count(case, "speed_m_per_s")),
            "case \"{name}\": speed {speed} versus {}",
            count(case, "speed_m_per_s")
        );
    }
}

#[test]
fn topp_comparison_is_same_on_both_sides() {
    let references = references();
    for case in references["topp"].as_array().expect("list of Topp cases") {
        let theta = count(case, "water_content");
        let topp = pp::topp_permittivity(theta).unwrap();
        assert!(
            close(topp, count(case, "topp_permittivity")),
            "theta = {theta}: Topp {topp} versus {}",
            count(case, "topp_permittivity")
        );
        let crim = pp::crim_permittivity(
            count(case, "porosity"),
            count(case, "saturation"),
            count(case, "solid_permittivity"),
        )
        .unwrap();
        assert!(close(crim, count(case, "crim_permittivity")));
        let gap = count(case, "relative_gap");
        assert!(gap < 0.15, "theta = {theta}: gap {gap}");
    }
}

#[test]
fn archie_conductivity_is_same_on_both_sides() {
    let references = references();
    for case in references["archie"]
        .as_array()
        .expect("list of Archie cases")
    {
        let name = case["name"].as_str().unwrap_or("(no name)");
        let water_sigma = pp::water_conductivity(count(case, "salinity")).unwrap();
        assert!(
            close(water_sigma, count(case, "water_conductivity")),
            "case \"{name}\": water conductivity {water_sigma} versus {}",
            count(case, "water_conductivity")
        );
        let obtained = pp::archie_conductivity(
            count(case, "porosity"),
            count(case, "saturation"),
            count(case, "salinity"),
            count(case, "factor_a"),
            count(case, "exponent_m"),
            count(case, "exponent_n"),
            count(case, "solid_conductivity"),
        )
        .unwrap();
        let expected = count(case, "conductivity");
        assert!(
            close(obtained, expected),
            "case \"{name}\": Rust {obtained} versus Python {expected}"
        );
    }
}

#[test]
fn mixture_density_is_same_on_both_sides() {
    let references = references();
    for case in references["density"]
        .as_array()
        .expect("list of density cases")
    {
        let name = case["name"].as_str().unwrap_or("(no name)");
        let obtained = pp::mixture_density(
            count(case, "porosity"),
            count(case, "saturation"),
            count(case, "solid_density"),
        )
        .unwrap();
        let expected = count(case, "density");
        assert!(
            close(obtained, expected),
            "case \"{name}\": Rust {obtained} versus Python {expected}"
        );
    }
}

#[test]
fn rng_gives_same_sequence_on_both_sides() {
    let references = references();
    let case = references["rng"]
        .as_array()
        .expect("list of random sequences");
    assert!(case.len() >= 5);
    for case in case {
        let seed: u64 = case["seed"].as_u64().expect("the seed must fit in 64 bits");

        let expected_values: Vec<u64> = case["first_integers"]
            .as_array()
            .expect("list of integers")
            .iter()
            .map(|v| {
                v.as_str()
                    .expect("integers are stored as text so that nothing is lost")
                    .parse::<u64>()
                    .expect("64-bit integer")
            })
            .collect();

        let mut generator = Generator::from_seed(seed);
        let obtained_values = generator.integers(expected_values.len());
        assert_eq!(
            obtained_values, expected_values,
            "seed {seed}: the integer sequence differs between Rust and Python"
        );

        let expected_floats: Vec<f64> = case["next_floats"]
            .as_array()
            .expect("list of floats")
            .iter()
            .map(|v| v.as_f64().expect("float"))
            .collect();
        let obtained_floats = generator.floats(expected_floats.len());
        for (obtained, expected) in obtained_floats.iter().zip(expected_floats.iter()) {
            assert_eq!(
                obtained.to_bits(),
                expected.to_bits(),
                "seed {seed}: float {obtained} versus {expected}"
            );
        }
    }
}

#[test]
fn reference_file_says_it_is_computed_not_measured() {
    let references = references();
    let warning = references["warning"]
        .as_str()
        .expect("the file must carry its warning");
    assert!(warning.contains("COMPUTED"), "{warning}");
    assert!(warning.contains("not measurements"), "{warning}");
}
