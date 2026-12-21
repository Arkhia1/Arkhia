use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use base::frames::{Exposure, Extent, Frame, Point3};
use base::materials::MaterialTable;
use base::measurement::{Axis, Data, Measurement, Noise, Sensor, SensorPhysics};
use base::petrophysics::{properties, Latents};
use base::scene::{Background, Geometry, InspectedSurface, Layer, Object, ObjectType, Scene};
use base::storage::{read_json, write_json};
use base::traceability::Origin;
use base::GprError;
use control::batches::{Campaign, CampaignSettings, ConvergenceStudy};
use control::calibration::{
    corrected_budget, dispersion_report, gaussian_bench, measure_common_share,
    measure_counting_error, measure_dispersion, measure_reliability, measure_xray_heterogeneity,
    measured_share_budget, overdispersed_budget, reference_levels, trial_reliability,
    CountingError, EstimatedHeterogeneity,
};
use control::convergence::ConvergenceTrial;
use control::threads::default_threads;
use control::verdict::{assign_level, verdict_report};
use decision::choice::Costs;
use decision::decision_bench::{remaining_candidates, test_recommendation};
use inference::bench::{generate_bench, BenchSettings};
use inference::budget::Budget;
use inference::evidence::{configurations_de_reference, run_evidence};
use inference::fusion::state_log_posterior;
use inference::jumps::JumpSettings;
use inference::mcmc::McmcSettings;
use inference::objects_bench::{generate_objects_bench, score_bench, ObjectsBenchSettings};
use inference::parameters::{Bounds, Parameters, HOW_MANY};
use inference::proposer_bench::compare_proposers;
use inference::reading::Thresholds;
use inference::resolution::{
    ablation, ablation_report, reference_spacings, resolution_report, test_resolution,
};
use physics::croque_monsieur::{CroqueMonsieurSimulator, TrackedVariable};
use physics::rays::fresnel_radius_m;
use scenes::dataset::{generate_dataset, write_dataset, DatasetSettings};
use scenes::measurements::MeasurementSettings;

mod memory;

#[global_allocator]
static ALLOCATOR: memory::Counter = memory::Counter;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match arguments.first().map(String::as_str) {
        None => {
            state();
            Ok(())
        }
        Some("help") | Some("-h") | Some("--help") => {
            help();
            Ok(())
        }
        Some("validate") => validate(arguments.get(1)),
        Some("example") => example(arguments.get(1)),
        Some("materials") => materials(arguments.get(1)),
        Some("properties") => material_properties(&arguments[1..]),
        Some("croque-monsieur") => croque_monsieur(arguments.get(1)),
        Some("generate") => generate_a_dataset(&arguments[1..]),
        Some("evidence") => run_central_evidence(&arguments[1..]),
        Some("objects") => search_objects(&arguments[1..]),
        Some("resolution") => test_trace_resolution(&arguments[1..]),
        Some("false-cases") => analyze_false_cases(&arguments[1..]),
        Some("calibrate") => calibrate(&arguments[1..]),
        Some("calibrate-batches") => calibrate_by_batches(&arguments[1..]),
        Some("convergence") => study_convergence(&arguments[1..]),
        Some("decide") => decide(&arguments[1..]),
        Some("proposer") => compare_proposers_online(&arguments[1..]),
        Some("emulator") => compare_with_emulator_online(&arguments[1..]),
        Some(unknown) => {
            eprintln!("unknown command: \"{unknown}\"");
            help();
            return ExitCode::from(2);
        }
    };

    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error_est) => {
            eprintln!("failure: {error_est}");
            ExitCode::FAILURE
        }
    }
}

fn state() {
    println!("GPR-2077 — kernel, version {}", env!("CARGO_PKG_VERSION"));
    println!("common contract version {}", base::CONTRACT_VERSION);
    println!("{}", base::hello());
    println!("{}", tools::hello());
    println!();
    println!("No connection opened: the whole computation is local.");
    println!("\"gpr2077 help\" for the list of commands.");
}

fn help() {
    println!("Usage:");
    println!("  gpr2077                                  status of the crates");
    println!("  gpr2077 help                             this help");
    println!("  gpr2077 validate <file.json>             checks an object of the contract");
    println!("  gpr2077 example <folder>                 writes an example scene and measurement");
    println!("  gpr2077 materials [file.toml]            lists the material table");
    println!("  gpr2077 properties <material> <porosity> <saturation> [salinity_g_per_L]");
    println!("  gpr2077 croque-monsieur [sewer_depth_m]    transmission simulator");
    println!("  gpr2077 generate <folder> [count] [seed] [--no-measurements]");
    println!("                                           set of virtual scenes");
    println!("  gpr2077 evidence [count] [seed] [iterations] [--no-budget]");
    println!("                                           radar alone / croque alone / fusion");
    println!("  gpr2077 objects [count] [seed] [iterations]");
    println!("                                           unknown number of objects (phase 5)");
    println!("  gpr2077 resolution [seed] [iterations]");
    println!("                                           two graves 1.6 m apart, by trace spacing");
    println!("  gpr2077 false-cases [count] [seed] [iterations]");
    println!(
        "                                           analysis of the \"sure and wrong\" scenes"
    );
    println!("  gpr2077 calibrate [count] [seed] [iterations]");
    println!("                                           reliability curve and levels (phase 6)");
    println!(
        "  gpr2077 calibrate-batches [folder] [count] [size] [seed] [iterations] [batches] [threads]          [rungs] [temperature]"
    );
    println!("                                           the same, in batches written to disk");
    println!(
        "  gpr2077 convergence <folder> [scenes] [chains] [iterations,...] [batches] [threads] \
         [rungs] [temperature]"
    );
    println!("                                           R-hat and coverage by chain length,");
    println!("                                           with or without parallel tempering");
    println!("  gpr2077 decide [count] [seed] [iterations]");
    println!("                                           which measurement next (phase 7)");
    println!("  gpr2077 proposer [count] [seed] [iterations]");
    println!("                                           guided proposer versus prior (phase 8)");
    println!("  gpr2077 emulator [count] [seed] [iterations] [step]");
    println!(
        "                                           emulator with delayed acceptance (phase 9)"
    );
    println!();
    println!("Examples:");
    println!("  gpr2077 example examples");
    println!("  gpr2077 validate examples/street-scene.json");
    println!("  gpr2077 properties urban_fill 0.30 0.50");
    println!("  gpr2077 croque-monsieur 3.0");
    println!("  gpr2077 generate outputs/set-2077 1000 2077 --no-measurements");
    println!("  gpr2077 evidence 40 2077 4000");
    println!("  gpr2077 objects 20 2077 20000");
    println!("  gpr2077 resolution 2077 15000");
    println!("  gpr2077 calibrate 1000 2077 2000");
    println!("  gpr2077 calibrate-batches outputs/calibration 1000 100 2077 2000 2");
    println!("  gpr2077 convergence outputs/calibration 30 4 2000,8000,16000 1");
    println!("  gpr2077 decide 10 2077 3000");
    println!("  gpr2077 proposer 12 2077 4000");
}

fn default_table_path() -> PathBuf {
    PathBuf::from("configurations/materials/materials.toml")
}

fn load_table(argument: Option<&String>) -> Result<MaterialTable, GprError> {
    let path = argument
        .map(PathBuf::from)
        .unwrap_or_else(default_table_path);
    MaterialTable::load(&path)
}

fn validate(argument: Option<&String>) -> Result<(), GprError> {
    let path = argument.ok_or_else(|| {
        GprError::MalformedFile("the path of a JSON file must be given".to_string())
    })?;
    let path = Path::new(path);
    let raw: serde_json::Value = read_json(path)?;

    if raw.get("inspected_surface").is_some() {
        let scene: Scene = read_json(path)?;
        scene.check()?;
        println!("Scene \"{}\": valid.", scene.id);
        println!(
            "  frame           EPSG:{} + EPSG:{}",
            scene.frame.epsg_horizontal, scene.frame.epsg_vertical
        );
        println!("  surface         {:?}", scene.inspected_surface.nature);
        println!("  extent          {:.1} m3", scene.extent.volume_m3());
        println!(
            "  background      {} layers, {:.2} m in total",
            scene.background.layers.len(),
            scene.background.total_thickness_m()
        );
        println!(
            "  objects         {} of which {} funerary",
            scene.object_count(),
            scene.funerary_objects().len()
        );
        println!(
            "  traceability    {} ({})",
            scene.traceability.level.code(),
            scene.traceability.origin.note()
        );
    } else if raw.get("sensor").is_some() {
        let measurement: Measurement = read_json(path)?;
        measurement.check()?;
        println!("Measurement \"{}\": valid.", measurement.id);
        println!("  sensor          {}", measurement.sensor.physics.label());
        println!(
            "  geometry        {} transmitter poses, {} receiver poses{}",
            measurement.transmitter_poses.len(),
            measurement.receiver_poses.len(),
            if measurement.is_transmission() {
                " (transmission)"
            } else {
                " (reflection)"
            }
        );
        println!(
            "  data            {} traces x {} samples in {}",
            measurement.data.trace_count(),
            measurement.data.sample_count(),
            measurement.data.unit
        );
        println!("  origin          {}", measurement.data.origin.note());
        println!("  noise           {:?}", measurement.noise.law);
    } else if raw.get("diagnostics").is_some() {
        let outcome: base::outcome::Outcome = read_json(path)?;
        outcome.check()?;
        println!("Outcome \"{}\": valid.", outcome.id);
        println!(
            "  probabilities   {}",
            if outcome.announced_probabilities() {
                "yes (computed)"
            } else {
                "none"
            }
        );
        println!("  samples         {}", outcome.diagnostics.samples);
        println!("  level           {}", outcome.traceability.level.code());
    } else if raw.get("densities_per_m2").is_some() {
        let site_map: base::prior_map::PriorMap = read_json(path)?;
        site_map.check()?;
        println!("Prior map \"{}\": valid.", site_map.id);
        println!("  source          {}", site_map.source);
        println!("  densities       {}", site_map.densities_per_m2.len());
        println!("  known utilities {}", site_map.known_utilities.len());
    } else {
        return Err(GprError::MalformedFile(
            "unrecognized type: neither scene, nor measurement, nor outcome, nor prior map"
                .to_string(),
        ));
    }
    Ok(())
}

fn example(argument: Option<&String>) -> Result<(), GprError> {
    let folder = argument
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("examples"));

    let scene = example_scene()?;
    let measurement = example_measurement()?;

    let scene_path = folder.join("street-scene.json");
    let measurement_path = folder.join("radar-measurement.json");
    write_json(&scene_path, &scene)?;
    write_json(&measurement_path, &measurement)?;

    println!("Written: {}", scene_path.display());
    println!("Written: {}", measurement_path.display());
    println!();
    println!("These two files are VIRTUAL SCENES: no real measurement,");
    println!("no site coordinate. Verification level V0.");
    Ok(())
}

fn example_scene() -> Result<Scene, GprError> {
    let mut scene = Scene::new(
        "example-street",
        Frame::france_example()
            .with_local_frame(Point3::new(652_143.21, 6_862_456.78, 34.56), 0.37),
        InspectedSurface::soil(),
        Extent::new(Point3::new(0.0, 0.0, -4.0), Point3::new(20.0, 6.0, 0.0))?,
        Background::from_layers(vec![
            Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05))?,
            Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20))?,
            Layer::new("fill", 3.62, Latents::wet("urban_fill", 0.30, 0.50))?,
        ]),
    )?;

    scene.add_object(Object::new(
        "pit-01",
        ObjectType::Pit,
        Geometry::Box {
            half_x_m: 1.0,
            half_y_m: 0.3,
            half_z_m: 0.25,
        },
        Point3::new(8.0, 3.0, -1.6),
        Latents::wet("urban_fill", 0.40, 0.45),
    )?)?;

    scene.add_object(Object::new(
        "aep-12",
        ObjectType::Utility,
        Geometry::Polyline {
            points: vec![Point3::new(0.0, 1.5, -0.9), Point3::new(20.0, 1.5, -0.9)],
            radius_m: 0.1,
        },
        Point3::new(10.0, 1.5, -0.9),
        Latents::dry("cast_iron", 0.0),
    )?)?;

    scene.traceability = scene
        .traceability
        .clone()
        .with_seed(2077)
        .with_warning("virtual scene: no real measurement, no identified site");
    Ok(scene)
}

fn example_measurement() -> Result<Measurement, GprError> {
    let n_traces = 3;
    let n_samples = 8;
    let mut values = Vec::with_capacity(n_traces * n_samples);
    for trace in 0..n_traces {
        for sample in 0..n_samples {
            let x = sample as f64 - 3.0 - trace as f64 * 0.5;
            values.push((-x * x / 2.0).exp() * 0.5);
        }
    }

    let mut measurement = Measurement::new(
        "example-profile-400mhz",
        Sensor::radar_reflection(400e6),
        Frame::france_example(),
        (0..n_traces)
            .map(|i| Exposure::from_position(Point3::new(i as f64 * 0.5, 3.0, 0.0)))
            .collect(),
        (0..n_traces)
            .map(|i| Exposure::from_position(Point3::new(i as f64 * 0.5 + 0.2, 3.0, 0.0)))
            .collect(),
        Axis::regular_time(n_samples, 1e-10)?,
        Data::new(n_traces, n_samples, "V", values, Origin::Simulation)?,
        Noise::robust(0.01)?,
    )?;
    measurement.traceability = measurement
        .traceability
        .clone()
        .with_warning("made-up data: simulation, not a measurement");
    Ok(measurement)
}

fn materials(argument: Option<&String>) -> Result<(), GprError> {
    let table = load_table(argument)?;
    println!(
        "Material table version {} — {} materials",
        table.setting.version,
        table.count()
    );
    println!(
        "{:<32}{:>8}{:>12}{:>12}",
        "key", "eps_s", "rho_s kg/m3", "sigma_s S/m"
    );
    for (key, material) in &table.materials {
        println!(
            "{:<32}{:>8.1}{:>12.0}{:>12.2e}",
            key, material.solid_permittivity, material.solid_density, material.solid_conductivity
        );
    }
    println!();
    println!("Level V1 values: consistent with the literature, not field-calibrated.");
    Ok(())
}

fn run_central_evidence(arguments: &[String]) -> Result<(), GprError> {
    let positional: Vec<&String> = arguments
        .iter()
        .filter(|text| !text.starts_with("--"))
        .collect();
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match positional.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 40)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 4000)? as usize;
    let without_budget = arguments.iter().any(|text| text == "--no-budget");

    let bench_settings = BenchSettings::de_reference(count, seed, load_table(None)?);
    let chain_settings = McmcSettings {
        iterations,
        burn_in: iterations / 4,
        ..McmcSettings::de_reference(seed)
    };

    println!("GPR-2077 central evidence (phase 4)");
    println!("  scenes         {count}");
    println!("  master seed    {seed}");
    println!(
        "  iterations     {iterations} per chain, including {} of burn-in",
        chain_settings.burn_in
    );
    println!("  data           FINE model (beam, heterogeneity, position, drift)");
    println!("  inversion      FAST model (one ray, bedrock assumed at 2.60 m)");
    println!();
    println!("Computing...");

    let bench = generate_bench(&bench_settings)?;
    let model = if without_budget {
        bench_settings.model()?.with_budget(Budget::zero())
    } else {
        bench_settings.model()?
    };
    let evidence = run_evidence(
        &bench,
        &model,
        &Bounds::de_reference(),
        &chain_settings,
        &configurations_de_reference(),
    )?;
    println!();
    print!("{}", evidence.ratio());
    Ok(())
}

fn compare_proposers_online(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 12)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 4000)? as usize;

    println!("Guided proposer — GPR-2077 (phase 8)");
    println!("  scenes         {count}");
    println!("  master seed    {seed}");
    println!("  iterations     {iterations} per chain, for each proposer");
    println!("  compared       prior alone versus 80 % guided by the residual");
    println!();
    println!("Computing...");

    let summary = compare_proposers(load_table(None)?, seed, count, iterations)?;
    println!();
    print!("{}", summary.ratio());
    println!();
    println!(
        "Mathematical reminder: a proposal law changes the SPEED of convergence, \
         never
the target law. The \"K without\" and \"K with\" columns check it in practice."
    );
    Ok(())
}

fn compare_with_emulator_online(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 12)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 4000)? as usize;
    let step = read_number(3, 4)? as usize;

    println!("Emulator with delayed acceptance — GPR-2077 (phase 9)");
    println!("  scenes         {count}");
    println!("  master seed    {seed}");
    println!("  iterations     {iterations} per chain, four chains per scene");
    println!("  emulator       one trace out of {step}, not counted again");
    println!();
    println!("Computing...");

    let summary = inference::delayed::compare_with_emulator(
        load_table(None)?,
        seed,
        count,
        iterations,
        step,
    )?;
    println!();
    print!("{}", summary.ratio());
    Ok(())
}

fn calibrate_by_batches(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let folder = PathBuf::from(
        arguments
            .first()
            .map(String::as_str)
            .unwrap_or("outputs/calibration"),
    );
    let settings = CampaignSettings {
        count: read_number(1, 1000)? as usize,
        batch_size: read_number(2, 100)? as usize,
        seed: read_number(3, 2077)?,
        iterations: read_number(4, 4000)? as usize,
        steps: read_number(7, 4)? as usize,
        max_temperature: match arguments.get(8) {
            Some(text) => text
                .parse::<f64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not a number")))?,
            None => 20.0,
        },
    };
    let per_call = read_number(5, u64::MAX)? as usize;
    let threads = read_number(6, default_threads() as u64)? as usize;
    let campaign = Campaign::open(&folder, settings, load_table(None)?)?;
    let batches = settings.batches();

    println!("Calibration by batches — GPR-2077 (phase 6)");
    println!("  folder         {}", folder.display());
    println!(
        "  scenes         {} in {batches} batches of {}",
        settings.count, settings.batch_size
    );
    println!("  master seed    {}", settings.seed);
    println!("  iterations     {} per chain", settings.iterations);
    println!(
        "  tempering      {} rung(s), maximum temperature {}",
        settings.steps, settings.max_temperature
    );
    println!("  threads        {threads} at most");
    println!();

    let memory_path = folder.join("memory.json");
    let mut memory: BTreeMap<String, (usize, usize)> = if memory_path.exists() {
        read_json(&memory_path)?
    } else {
        BTreeMap::new()
    };
    let mut remainder = per_call;
    for stage in ["learning", "trial"] {
        if stage == "trial" && campaign.completed("learning") < batches {
            break;
        }
        while remainder > 0 && campaign.completed(stage) < batches {
            let rank = campaign.completed(stage);
            memory::restore_peak();
            let done = if stage == "learning" {
                campaign.learn(1)?
            } else {
                campaign.run_trials(1, threads)?
            };
            if done == 0 {
                break;
            }
            let batch_threads = if stage == "learning" { 1 } else { threads };
            memory.insert(
                format!("{stage}-{rank:03}"),
                (memory::peak(), batch_threads),
            );
            write_json(&memory_path, &memory)?;
            println!(
                "  {stage} {rank:03} done, heap peak {:.1} MB",
                memory::peak() as f64 / 1e6
            );
            remainder -= 1;
        }
    }
    let learned_done = campaign.completed("learning");
    println!("Stage 1, learning at the true point: {learned_done} / {batches} batches");
    if learned_done < batches {
        println!("Rerun the same command to continue.");
        return Ok(());
    }
    let trials_done = campaign.completed("trial");
    println!("Stage 2, chains: {trials_done} / {batches} batches");
    if trials_done < batches {
        println!("Rerun the same command to continue.");
        return Ok(());
    }

    let learned = campaign.learned()?;
    let (engine, control, scenes) = campaign.summary()?;
    let mut text = format!(
        "Chains: {} iterations, {} tempering rung(s) up to T = {}\n",
        campaign.settings().iterations,
        campaign.settings().steps,
        campaign.settings().max_temperature
    );
    let budget = learned.budget;
    text += &format!(
        "Corrected budget at the true point: reflection radar {:.2} ns + {:.0} %, \
         croque-monsieur {:.2} ns + {:.0} %\n",
        budget.reflection.constant * 1e9,
        budget.reflection.relative * 100.0,
        budget.transmission.constant * 1e9,
        budget.transmission.relative * 100.0
    );
    for (name, mixture) in [
        ("reflection radar", learned.reflection_mixture),
        ("croque-monsieur", learned.transmission_mixture),
    ] {
        text += &format!(
            "Mixture fitted at the true point, {name}: core {:.3} (in reference standard deviations), \
             {:.1} % of outliers at {:.1} times the core\n",
            mixture.scale,
            mixture.share * 100.0,
            mixture.factor
        );
    }
    text += &heterogeneity_report(&learned.xray_heterogeneity);
    for (name, error_est) in [("muons", learned.muons), ("X-rays", learned.xrays)] {
        text += &format!(
            "{name:<9} overdispersion {:.2e} ({:.1} %), bias ln(obs/exp) {:+.3}, {} \
             zero predictions: {}\n",
            error_est.overdispersion,
            error_est.overdispersion.sqrt() * 100.0,
            error_est.log_bias,
            error_est.zero_predictions,
            if error_est.declarable() {
                "declared"
            } else {
                "NOT DECLARED"
            }
        );
    }
    let median = |values: Vec<f64>| {
        let mut values = values;
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let acceptance = scenes.iter().map(|s| s.acceptance).sum::<f64>() / scenes.len() as f64;
    text += &format!(
        "\nCommon share, reflection radar: estimated by the engine {:.3} (median over \
         scenes), measured at the true point {:.3}\n",
        median(scenes.iter().map(|s| s.reflection_share).collect()),
        learned.true_reflection_share
    );
    text += &format!(
        "Common share, croque-monsieur    : estimated by the engine {:.3}, measured at the true \
         point {:.3}\n",
        median(scenes.iter().map(|s| s.transmission_share).collect()),
        learned.true_transmission_share
    );
    text += &format!("Mean acceptance rate of the engine chains: {acceptance:.3}\n");
    text += "\nENGINE — common shares estimated from the data, uniform prior on [0, 1]\n";
    text += &engine.ratio();
    text += "\nCONTROL — common shares received, measured at the true point\n";
    text += &control.ratio();
    text += &format!(
        "\nPhase 6 \"done when\" criterion (gap to the diagonal under 10 points), \
         engine: {}\n",
        if engine.max_gap() <= 0.10 {
            "MET"
        } else {
            "NOT MET"
        }
    );
    text += "Scenes and data GENERATED by the fine model, inverted by the fast model.\n";
    for stage in ["learning", "trial"] {
        let peaks: Vec<(usize, usize)> = memory
            .iter()
            .filter(|(key, _)| key.starts_with(stage))
            .map(|(_, peak)| *peak)
            .collect();
        if let (Some(highest), Some(min_threads), Some(max_threads)) = (
            peaks.iter().map(|(peak, _)| *peak).max(),
            peaks.iter().map(|(_, threads)| *threads).min(),
            peaks.iter().map(|(_, threads)| *threads).max(),
        ) {
            let threads = if min_threads == max_threads {
                format!("{max_threads}")
            } else {
                format!("{min_threads} to {max_threads}")
            };
            text += &format!(
                "Memory, {stage}: heap peak {:.1} MB at most, over {} measured batches of {} \
                 scenes, {threads} computation thread(s) (a measurement of this machine, not a \
                 result: it is not bit-reproducible)\n",
                highest as f64 / 1e6,
                peaks.len(),
                settings.batch_size
            );
        }
    }
    print!("{text}");
    let path = folder.join("summary.txt");
    std::fs::write(&path, &text).map_err(|e| GprError::input_output(&path, e))?;
    println!("\nSummary written to {}", path.display());
    Ok(())
}

fn heterogeneity_report(estimated: &EstimatedHeterogeneity) -> String {
    let mut text = format!(
        "X-rays, mass heterogeneity estimated at the true point: s = {:.2} % +/- {:.2}{}{}; \
         constant bias fitted with it ln {:+.3} +/- {:.3}, {}; share of the flux outside the \
         Jensen domain (mu s X > 1): {:.1} % at most; {}\n",
        estimated.relative_share * 100.0,
        estimated.relative_uncertainty * 100.0,
        if estimated.at_limit {
            " (AT LIMIT)"
        } else {
            ""
        },
        if estimated.converges {
            ""
        } else {
            " (NOT CONVERGED)"
        },
        estimated.constant_bias,
        estimated.bias_uncertainty,
        if estimated.significant_bias {
            "SIGNIFICANT: model error that Jensen does not explain, s fitted with it"
        } else {
            "not significant: s re-estimated without it"
        },
        estimated.out_of_domain_share * 100.0,
        if estimated.applicable {
            "applied"
        } else {
            "NOT applied, model limit"
        }
    );
    for (name, error_est) in [
        ("without correction", estimated.without_correction),
        ("with Jensen    ", estimated.error_est),
    ] {
        text += &format!(
            "  {name} : bias ln(obs/exp) {:+.3}, overdispersion {:.2e} ({:.1} %), {}\n",
            error_est.log_bias,
            error_est.overdispersion,
            error_est.overdispersion.sqrt() * 100.0,
            if error_est.declarable() {
                "declarable"
            } else {
                "NOT declarable"
            }
        );
    }
    text
}

fn study_convergence(arguments: &[String]) -> Result<(), GprError> {
    let folder = PathBuf::from(
        arguments
            .first()
            .ok_or_else(|| GprError::MalformedFile("give the folder of a campaign".to_string()))?,
    );
    let integer = |text: &str| {
        text.parse::<usize>()
            .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer")))
    };
    let study = ConvergenceStudy {
        scenes: arguments.get(1).map_or(Ok(30), |t| integer(t))?,
        chains: arguments.get(2).map_or(Ok(4), |t| integer(t))?,
        iterations: arguments
            .get(3)
            .map_or("2000,8000,16000", String::as_str)
            .split(',')
            .map(integer)
            .collect::<Result<_, _>>()?,
        steps: arguments.get(6).map_or(Ok(4), |t| integer(t))?,
        max_temperature: arguments.get(7).map_or(Ok(20.0), |t| {
            t.parse::<f64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{t}\" is not a number")))
        })?,
        prior_common_share: arguments.get(8).map_or(Ok(1.0), |t| {
            t.parse::<f64>().ok().filter(|b| *b >= 1.0).ok_or_else(|| {
                GprError::MalformedFile(format!("\"{t}\": a number at least equal to 1 is needed"))
            })
        })?,
    };
    let per_call = arguments.get(4).map_or(Ok(usize::MAX), |t| integer(t))?;
    let threads = arguments
        .get(5)
        .map_or(Ok(default_threads()), |t| integer(t))?;
    let campaign = Campaign::resume_run(&folder, load_table(None)?)?;

    println!("Chain convergence — GPR-2077 (phase 6)");
    println!("  campaign       {}", folder.display());
    println!(
        "  scenes         first {} that carry both radars",
        study.scenes
    );
    println!("  chains         {} per scene", study.chains);
    if study.steps > 1 {
        println!(
            "  tempering      {} rungs, maximum temperature {}",
            study.steps, study.max_temperature
        );
    }
    println!(
        "  iterations     {:?}, burn-in of one quarter",
        study.iterations
    );
    println!("  threads        {threads} at most");
    println!();
    let machine_path = folder.join("machine-convergence.json");
    let mut machine: BTreeMap<String, (f64, usize, usize)> = if machine_path.exists() {
        read_json(&machine_path)?
    } else {
        BTreeMap::new()
    };
    let mut highest_peak = 0;
    let mut remainder = per_call;
    while remainder > 0 {
        memory::restore_peak();
        let start = std::time::Instant::now();
        let completed = campaign.test_convergence(&study, 1, threads)?;
        let Some(name) = completed.first() else {
            break;
        };
        let seconds = start.elapsed().as_secs_f64();
        machine.insert(name.clone(), (seconds, memory::peak(), threads));
        write_json(&machine_path, &machine)?;
        highest_peak = highest_peak.max(memory::peak());
        println!(
            "  {name} done in {seconds:.0} s, heap peak {:.1} MB",
            memory::peak() as f64 / 1e6
        );
        remainder -= 1;
    }
    if !campaign.convergence_done(&study) {
        println!("Rerun the same command to continue.");
        return Ok(());
    }
    let summary = campaign.convergence_summary(&study)?;

    let median = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values.get(values.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let levels = reference_levels();
    let mut text = format!(
        "{} chains per scene, split-chain R-hat (Gelman et al. 2013); threshold \
         1.01 of Vehtari et al. (2021), 1.1 of Gelman et al.; a non-computable R-hat counts \
         as above\n\n\
         iterations | evaluations per chain | scenes | mean PIT | PIT std dev | \
         50 % cov. depth/pos. | 90 % cov. depth/pos. | max gap | median depth R-hat | \
         median max R-hat | max R-hat > 1.01 | > 1.1 | acceptance | swaps | \
         seconds per batch\n",
        study.chains
    );
    let mut per_unknown = String::new();
    let mut widths = String::new();
    for (iterations, scenes) in &summary {
        let trials: Vec<_> = scenes.iter().map(|s| s.trial.clone()).collect();
        let reliability = trial_reliability(&trials, &levels)?;
        let point = |level: f64| {
            reliability
                .points
                .iter()
                .find(|p| (p.level - level).abs() < 1e-9)
                .map_or((f64::NAN, f64::NAN), |p| {
                    (p.depth_coverage, p.position_coverage)
                })
        };
        let (p50, x50) = point(0.5);
        let (p90, x90) = point(0.9);
        let over = |threshold: f64| {
            scenes
                .iter()
                .filter(|s: &&ConvergenceTrial| s.max_r_hat.map_or(true, |r| r > threshold))
                .count()
        };
        let computed = |values: Vec<Option<f64>>| values.into_iter().flatten().collect();
        let swaps: Vec<f64> = scenes.iter().filter_map(|s| s.swaps).collect();
        let swaps = if swaps.is_empty() {
            "-".to_string()
        } else {
            format!("{:.3}", swaps.iter().sum::<f64>() / swaps.len() as f64)
        };
        let durations: Vec<f64> = (0..scenes.len().div_ceil(10))
            .filter_map(|batch| machine.get(&format!("{}-{batch:03}", study.stage(*iterations))))
            .map(|(seconds, _, _)| *seconds)
            .collect();
        let duration = if durations.is_empty() {
            "-".to_string()
        } else {
            format!(
                "{:.0}",
                durations.iter().sum::<f64>() / durations.len() as f64
            )
        };
        let widths_90: Vec<f64> = scenes
            .iter()
            .filter_map(|s| s.trial.depth_width_90_m)
            .collect();
        if !widths_90.is_empty() {
            widths += &format!(
                "{iterations:>10} | {:.1} cm | {:.3} | {:.3}\n",
                widths_90.iter().sum::<f64>() / widths_90.len() as f64 * 100.0,
                median(scenes.iter().map(|s| s.trial.reflection_share).collect()),
                median(scenes.iter().map(|s| s.trial.transmission_share).collect())
            );
        }
        if scenes.iter().all(|s| s.r_hat_per_unknown.len() == HOW_MANY) {
            per_unknown += &format!("{iterations:>10} |");
            for rank in 0..HOW_MANY {
                let bad_ones = scenes
                    .iter()
                    .filter(|s| s.r_hat_per_unknown[rank].map_or(true, |r| r > 1.1))
                    .count();
                per_unknown += &format!(" {} : {bad_ones} |", Parameters::component_name(rank));
            }
            per_unknown += "\n";
        }
        text += &format!(
            "{iterations:>10} | {:>8} | {:>6} | {:.3} | {:.3} | {:.0} % / {:.0} % | \
             {:.0} % / {:.0} % | {:.0} pts | {:.3} | {:.3} | {} | {} | {:.3} | {swaps} | \
             {duration}\n",
            study.evaluations(*iterations),
            scenes.len(),
            reliability.pit_mean,
            reliability.pit_std_dev,
            p50 * 100.0,
            x50 * 100.0,
            p90 * 100.0,
            x90 * 100.0,
            reliability.max_gap() * 100.0,
            median(computed(scenes.iter().map(|s| s.depth_r_hat).collect())),
            median(computed(scenes.iter().map(|s| s.max_r_hat).collect())),
            over(1.01),
            over(1.1),
            scenes.iter().map(|s| s.trial.acceptance).sum::<f64>() / scenes.len().max(1) as f64
        );
    }
    if !widths.is_empty() {
        text += &format!(
            "\niterations | mean width of the 90 % interval (depth) | median common share, \
             reflection | same, croque-monsieur\n{widths}"
        );
    }
    if !per_unknown.is_empty() {
        text += &format!(
            "\nScenes whose R-hat exceeds 1.1 (or cannot be computed), per unknown:\n\
             {per_unknown}"
        );
    }
    text += "\nExpected from a right law: mean PIT 0.500, standard deviation 0.289; coverages \
              equal to the levels.\n\
              Scenes and data GENERATED by the fine model, inverted by the fast model.\n";
    if highest_peak > 0 {
        text += &format!(
            "Memory: heap peak {:.1} MB at most per batch of this call, {threads} computation \
             thread(s) (a measurement of this machine, not a result)\n",
            highest_peak as f64 / 1e6
        );
    }
    text +=
        "Duration: seconds per batch of 10 scenes, a measurement of this machine (not a result); \
              the reproducible cost is the number of posterior evaluations.\n";
    print!("{text}");
    let path = folder.join(format!("{}.txt", study.stage(0).trim_end_matches("-00000")));
    std::fs::write(&path, &text).map_err(|e| GprError::input_output(&path, e))?;
    println!("\nSummary written to {}", path.display());
    Ok(())
}

fn decide(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 10)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 3000)? as usize;
    let candidates = remaining_candidates();
    let costs = Costs::de_reference();

    println!("Decision — GPR-2077 (phase 7)");
    println!("  scenes         {count}");
    println!("  master seed    {seed}");
    println!("  iterations     {iterations} per chain");
    println!("  start          reflection radar alone");
    println!(
        "  candidates     {}",
        candidates
            .iter()
            .map(|candidate| format!("{} (cost {:.1})", candidate.label(), costs.of(*candidate)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!();
    println!("Computing...");

    let summary = test_recommendation(load_table(None)?, seed, count, iterations, &candidates)?;
    println!();
    print!("{}", summary.ratio());
    println!();
    println!("Costs are DECLARED, not measured: to be replaced by those of the site.");
    println!("Scenes and data GENERATED by the fine model, inverted by the fast model.");
    Ok(())
}

fn calibrate(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 1000)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 2000)? as usize;

    let settings = BenchSettings::de_reference(count, seed, load_table(None)?);
    let bounds = Bounds::de_reference();
    let levels = reference_levels();
    let chain_settings = McmcSettings {
        iterations,
        burn_in: iterations / 4,
        ..McmcSettings::de_reference(seed)
    };

    println!("Calibration — GPR-2077 (phase 6)");
    println!("  scenes         {count}");
    println!("  master seed    {seed}");
    println!("  iterations     {iterations} per chain");
    println!("  levels         from 10 % to 90 %");
    println!();
    println!("Computing: generating the bench...");
    let bench = generate_bench(&settings)?;

    let model = settings.model()?;
    println!("Dispersion of residuals...");
    let dispersions = measure_dispersion(&bench, &model);
    println!();
    print!("{}", dispersion_report(&dispersions));

    println!();
    println!("Reliability curve, reference budget...");
    let before = measure_reliability(&bench, &model, &bounds, &chain_settings, &levels)?;
    println!();
    print!("{}", before.ratio());
    let level_before = assign_level(&dispersions, &before, true, false);
    println!();
    print!("{}", verdict_report(&dispersions, &before, level_before));

    let muon_count = measure_counting_error(&bench, &model, SensorPhysics::Muons);
    let heterogeneity = measure_xray_heterogeneity(&bench, &model);
    let xray_count = heterogeneity.error_est;
    let declared = |error_est: &CountingError| {
        if error_est.declarable() {
            error_est.overdispersion
        } else {
            f64::NAN
        }
    };
    let corrected = overdispersed_budget(
        inference::budget::Budget {
            xray_heterogeneity: heterogeneity.applied(),
            ..corrected_budget(model.budget(), &dispersions)
        },
        declared(&muon_count),
        declared(&xray_count),
    );
    println!();
    print!("{}", heterogeneity_report(&heterogeneity));
    println!("Model error budget corrected, sensor by sensor:");
    println!(
        "  reflection radar   : {:.2} ns + {:.0} %",
        corrected.reflection.constant * 1e9,
        corrected.reflection.relative * 100.0
    );
    println!(
        "  croque-monsieur    : {:.2} ns + {:.0} %",
        corrected.transmission.constant * 1e9,
        corrected.transmission.relative * 100.0
    );
    for (name, error_est) in [("muons   ", &muon_count), ("X-rays", &xray_count)] {
        println!(
            "  {name}           : overdispersion {:.2e} ({:.1} %), bias ln(obs/exp) {:+.3}, \
             {} zero predictions: {}",
            error_est.overdispersion,
            error_est.overdispersion.sqrt() * 100.0,
            error_est.log_bias,
            error_est.zero_predictions,
            if error_est.declarable() {
                "declared"
            } else {
                "NOT DECLARED, model bias to be modeled"
            }
        );
    }
    println!("Reliability curve, corrected budget...");
    let corrected_model = settings.model()?.with_budget(corrected);
    let dispersions_after = measure_dispersion(&bench, &corrected_model);
    let after = measure_reliability(&bench, &corrected_model, &bounds, &chain_settings, &levels)?;
    println!();
    print!("{}", after.ratio());
    println!();
    print!("{}", dispersion_report(&dispersions_after));
    let level_after = assign_level(&dispersions_after, &after, true, false);
    println!();
    print!(
        "{}",
        verdict_report(&dispersions_after, &after, level_after)
    );

    println!();
    println!("Reliability curve, corrected budget and Gaussian law...");
    let gaussian = gaussian_bench(&bench);
    let as_gaussian = measure_reliability(
        &gaussian,
        &corrected_model,
        &bounds,
        &chain_settings,
        &levels,
    )?;
    println!();
    print!("{}", as_gaussian.ratio());

    let reflection_share =
        measure_common_share(&bench, &corrected_model, SensorPhysics::RadarReflection);
    let transmission_share =
        measure_common_share(&bench, &corrected_model, SensorPhysics::RadarTransmission);
    println!();
    println!("Common share of the error, measured at the true point (assumed: 0.67):");
    println!("  reflection radar   : {reflection_share:.3}");
    println!("  croque-monsieur    : {transmission_share:.3}");
    println!("Reliability curve, corrected budget and measured common share...");
    let measured_model = settings.model()?.with_budget(measured_share_budget(
        corrected,
        reflection_share,
        transmission_share,
    ));
    let with_measured_shares =
        measure_reliability(&bench, &measured_model, &bounds, &chain_settings, &levels)?;
    println!();
    print!("{}", with_measured_shares.ratio());

    let passes = [
        ("corrected budget, Student law", &after),
        ("corrected budget, Gaussian law", &as_gaussian),
        (
            "corrected budget, measured common share",
            &with_measured_shares,
        ),
    ];
    println!();
    println!("Maximum gap to the diagonal, pass by pass:");
    for (name, reliability) in &passes {
        println!("  {name:<38} {:>3.0} points", reliability.max_gap() * 100.0);
    }
    let best = passes
        .iter()
        .min_by(|a, b| a.1.max_gap().total_cmp(&b.1.max_gap()))
        .expect("three passes");
    println!("Best pass: {}", best.0);
    println!();
    println!(
        "Phase 6 \"done when\" criterion (gap to the diagonal under 10 points): {}",
        if best.1.max_gap() <= 0.10 {
            "MET"
        } else {
            "NOT MET"
        }
    );
    println!("Scenes and data GENERATED by the fine model, inverted by the fast model.");
    Ok(())
}

fn test_trace_resolution(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let seed = read_number(0, 2077)?;
    let iterations = read_number(1, 15_000)? as usize;
    let spacings = reference_spacings();

    println!("Trace resolution — GPR-2077");
    println!("  seed           {seed}");
    println!("  iterations     {iterations} per chain");
    println!(
        "  spacings       {}",
        spacings
            .iter()
            .map(|step| format!("{step:.2} m"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!();
    println!("Computing...");

    let experiments = test_resolution(load_table(None)?, seed, iterations, &spacings)?;
    println!();
    print!("{}", resolution_report(&experiments));
    println!("Scenes and data GENERATED by the fine model, inverted by the fast model.");
    Ok(())
}

fn analyze_false_cases(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 20)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 15_000)? as usize;

    let settings = ObjectsBenchSettings::de_reference(count, seed, load_table(None)?);
    let model = settings.model()?;
    let prior = settings.prior();
    let chain_settings = JumpSettings {
        iterations,
        burn_in: iterations / 4,
        ..JumpSettings::de_reference(seed)
    };

    println!("\"Sure and wrong\" scenes — GPR-2077");
    println!("  scenes {count}, seed {seed}, {iterations} iterations");
    println!();
    println!("Computing...");

    let bench = generate_objects_bench(&settings)?;
    let summary = score_bench(
        &bench,
        &model,
        &prior,
        &chain_settings,
        &Thresholds::de_reference(),
    )?;

    let mut found_ones = 0;
    for (case, reading) in bench.iter().zip(summary.readings.iter()) {
        let correct = reading.kept_count == case.truth.count();
        let cautious = reading.undecided_on_count
            || reading.objects.iter().any(|object| object.undecided)
            || reading.unexplained_residual;
        if correct || cautious {
            continue;
        }
        found_ones += 1;
        let measurements = case.useful_measurements();
        let chain = inference::jumps::explore_objects(
            &model,
            &prior,
            &measurements,
            &JumpSettings {
                seed: chain_settings.seed ^ case.seed,
                ..chain_settings
            },
        )?;
        let log_truth = state_log_posterior(&model, &prior, &case.truth, &measurements);
        println!();
        println!(
            "=== scene {} ({:?}) : {} true object(s), {} read",
            case.index,
            case.difficulty,
            case.truth.count(),
            reading.kept_count
        );
        println!(
            "  log(truth) {:.1} versus log(best found) {:.1}: gap {:+.1} nats",
            log_truth,
            chain.best_log_density,
            chain.best_log_density - log_truth
        );
        println!("  what the TRUTH brings, object by object:");
        print!(
            "{}",
            ablation_report(&ablation(&model, &prior, &case.truth, &measurements))
        );
        println!("  what the BEST STATE FOUND brings:");
        print!(
            "{}",
            ablation_report(&ablation(&model, &prior, &chain.best, &measurements))
        );
    }
    println!();
    if found_ones == 0 {
        println!("No \"sure and wrong\" scene on this bench.");
    } else {
        println!("{found_ones} scene(s) analyzed.");
    }
    Ok(())
}

fn search_objects(arguments: &[String]) -> Result<(), GprError> {
    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match arguments.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(0, 20)? as usize;
    let seed = read_number(1, 2077)?;
    let iterations = read_number(2, 20_000)? as usize;

    let settings = ObjectsBenchSettings::de_reference(count, seed, load_table(None)?);
    let chain_settings = JumpSettings {
        iterations,
        burn_in: iterations / 4,
        ..JumpSettings::de_reference(seed)
    };
    let thresholds = Thresholds::de_reference();

    println!("Unknown number of objects — GPR-2077 (phase 5)");
    println!(
        "  scenes         {count} ({:.0} % ambiguous)",
        settings.ambiguous_share * 100.0
    );
    println!("  master seed    {seed}");
    println!(
        "  iterations     {iterations} per chain, including {} of burn-in",
        chain_settings.burn_in
    );
    println!("  sensors        radar time, radar amplitude, croque-monsieur");
    println!(
        "  thresholds     count decided at {:.0} %, nature stated at {:.0} %",
        thresholds.count_share * 100.0,
        thresholds.nature_probability * 100.0
    );
    println!();
    println!("Computing...");

    let bench = generate_objects_bench(&settings)?;
    let summary = score_bench(
        &bench,
        &settings.model()?,
        &settings.prior(),
        &chain_settings,
        &thresholds,
    )?;

    println!();
    print!("{}", summary.ratio());
    println!();
    println!("scene | difficulty | true K | K read | decided | residual");
    for (case, reading) in bench.iter().zip(summary.readings.iter()) {
        println!(
            "{:>5} | {:<10} | {:>6} | {:>4} | {:<7} | {:.2}",
            case.index,
            format!("{:?}", case.difficulty),
            case.truth.count(),
            reading.kept_count,
            if reading.undecided_on_count {
                "no"
            } else {
                "yes"
            },
            reading.median_residual
        );
    }
    println!();
    println!("Detail of the first five scenes:");
    for (case, reading) in bench.iter().zip(summary.readings.iter()).take(5) {
        let natures: Vec<String> = case
            .truth
            .objects
            .iter()
            .map(|object| {
                format!(
                    "{} at x = {:.1} m, {:.2} m deep",
                    object.nature.label(),
                    object.x_m,
                    object.depth_m
                )
            })
            .collect();
        println!();
        println!(
            "  scene {} ({:?}) — truth: {} object(s){}",
            case.index,
            case.difficulty,
            case.truth.count(),
            if natures.is_empty() {
                String::new()
            } else {
                format!(" — {}", natures.join(" ; "))
            }
        );
        for line in reading.ratio().lines() {
            println!("    {line}");
        }
    }
    println!();
    println!(
        "Phase 5 \"done when\" criterion: {}",
        if summary.criterion_met() {
            "MET"
        } else {
            "NOT MET"
        }
    );
    println!("Scenes and data GENERATED by the fine model, inverted by the fast model.");
    Ok(())
}

fn generate_a_dataset(arguments: &[String]) -> Result<(), GprError> {
    let folder = match arguments.first() {
        Some(text) if !text.starts_with("--") => PathBuf::from(text),
        _ => {
            return Err(GprError::MalformedFile(
                "usage: gpr2077 generate <folder> [count] [seed] [--no-measurements]".to_string(),
            ))
        }
    };
    let positional: Vec<&String> = arguments
        .iter()
        .filter(|text| !text.starts_with("--"))
        .collect();
    let without_measurements = arguments.iter().any(|text| text == "--no-measurements");

    let read_number = |rank: usize, fallback: u64| -> Result<u64, GprError> {
        match positional.get(rank) {
            Some(text) => text
                .parse::<u64>()
                .map_err(|_| GprError::MalformedFile(format!("\"{text}\" is not an integer"))),
            None => Ok(fallback),
        }
    };
    let count = read_number(1, 1000)? as usize;
    let seed = read_number(2, 2077)?;

    let table = load_table(None)?;
    let settings = if without_measurements {
        DatasetSettings {
            count,
            ..DatasetSettings::thousand_scenes(seed)
        }
    } else {
        DatasetSettings::with_measurements(seed, count, MeasurementSettings::defaults(table))
    };

    println!("GPR-2077 virtual scene set");
    println!("  master seed    {seed}");
    println!("  scenes         {count}");
    println!(
        "  measurements   {}",
        if without_measurements {
            "no (scenes and truths only)"
        } else {
            "yes, the four sensors"
        }
    );
    println!("  folder         {}", folder.display());
    println!();
    println!("Computing...");

    let dataset = generate_dataset(&settings)?;
    write_dataset(&dataset, &folder)?;

    let digest = &dataset.manifest.digest;
    println!();
    println!("Written. Summary of the set:");
    println!("  streets        {}", digest.streets);
    println!("  walls          {}", digest.walls);
    println!(
        "  pits           {} ({} mixed, {} layered)",
        digest.with_pit, digest.mixed_pits, digest.layered_pits
    );
    println!("  burials        {}", digest.with_burial);
    println!(
        "  before/after rain pairs     {}",
        digest.moisture_pair_scenes
    );
    println!("  objects to find             {}", digest.objects_to_find);
    if !without_measurements {
        println!("  usable sensors per scene:");
        for (counted, scenes) in &digest.sensors_per_scene {
            println!("    {counted} sensor(s): {scenes} scene(s)");
        }
    }
    println!();
    println!("  FINGERPRINT    {}", dataset.manifest.fingerprint);
    println!();
    println!("This fingerprint only depends on the master seed and the number of scenes:");
    println!("it must be the same for everyone. If it differs, the sets");
    println!("are not the same, and the results are not comparable.");
    println!();
    println!("GENERATED scenes and data: no real measurement, no real site.");
    Ok(())
}

fn croque_monsieur(argument: Option<&String>) -> Result<(), GprError> {
    let depth_m: f64 = match argument {
        Some(text) => text
            .parse()
            .map_err(|_| GprError::MalformedFile(format!("unreadable depth: {text}")))?,
        None => 3.0,
    };

    let table = load_table(None)?;
    let frequency_hz = 400e6;
    let simulator = CroqueMonsieurSimulator::new(table, frequency_hz)?;

    let fill_thickness = (depth_m + 1.0 - 0.38).max(0.5);
    let build_street = |target: Option<(&str, f64, Latents)>| -> Result<Scene, GprError> {
        let mut scene = Scene::new(
            "croque-monsieur-demonstration",
            Frame::france_example(),
            InspectedSurface::soil(),
            Extent::new(
                Point3::new(0.0, 0.0, -(depth_m + 2.0)),
                Point3::new(20.0, 6.0, 1.0),
            )?,
            Background::from_layers(vec![
                Layer::new("asphalt", 0.08, Latents::dry("asphalt", 0.05))?,
                Layer::new("gravel", 0.30, Latents::wet("gravel", 0.18, 0.20))?,
                Layer::new(
                    "fill",
                    fill_thickness,
                    Latents::wet("urban_fill", 0.30, 0.50),
                )?,
            ]),
        )?;
        if let Some((name, thickness, latents)) = target {
            scene.add_object(Object::new(
                name,
                ObjectType::Unknown,
                Geometry::Box {
                    half_x_m: 1.0,
                    half_y_m: 0.4,
                    half_z_m: thickness / 2.0,
                },
                Point3::new(10.0, 3.0, -0.5 * depth_m),
                latents,
            )?)?;
        }
        Ok(scene)
    };

    let transmitter = Point3::new(10.0, 3.0, 0.0);
    let receiver = Point3::new(10.0, 3.0, -depth_m);

    let bare_street = build_street(None)?;
    let reference = simulator.predict_path(&bare_street, &transmitter, &receiver)?;

    println!("\"Croque-monsieur\" radar — analytic simulator (phase 2)");
    println!(
        "Transmitter on the roadway, receiver at {depth_m:.2} m, {} MHz antenna.",
        frequency_hz / 1e6
    );
    println!();
    println!("Street without target:");
    println!("  path              {:.2} m", reference.length_m);
    for crossing in &reference.crossings {
        println!(
            "    {:<10} {:>6.3} m   (porosity {:.2}, saturation {:.2})",
            crossing.matter,
            crossing.length_m,
            crossing.latents.porosity,
            crossing.latents.water_saturation
        );
    }
    println!("  arrival time      {:.3} ns", reference.time_ns());
    println!(
        "  mean speed        {:.4} m/ns",
        reference.mean_speed_m_per_s() * 1e-9
    );
    println!(
        "  attenuation       {:.1} dB  (matter {:.1} + spreading {:.1})",
        reference.attenuation_db,
        reference.material_attenuation_db,
        reference.spreading_attenuation_db
    );
    println!(
        "  budget 100 dB     {}",
        if reference.within_budget {
            "OK, the signal gets through"
        } else {
            "NO, out of range"
        }
    );

    println!();
    println!("Time anomalies caused by a target, at mid-depth:");
    println!("  {:<34}{:>12}{:>12}", "target", "anomaly", "attenuation");
    let targets: Vec<(&str, f64, Latents)> = vec![
        (
            "filled pit (0.5 m, more porous)",
            0.5,
            Latents::wet("urban_fill", 0.45, 0.60),
        ),
        (
            "intact coffin (0.4 m of air)",
            0.4,
            Latents::dry("air", 0.0),
        ),
        ("vault (1.0 m of air)", 1.0, Latents::dry("air", 0.0)),
    ];
    for (name, thickness, latents) in targets {
        let scene = build_street(Some((name, thickness, latents)))?;
        let ray_path = simulator.predict_path(&scene, &transmitter, &receiver)?;
        println!(
            "  {:<34}{:>+9.2} ns{:>9.1} dB",
            name,
            ray_path.time_ns() - reference.time_ns(),
            ray_path.attenuation_db
        );
    }
    println!("  (expected picking precision: 0.1 to 0.5 ns)");

    println!();
    println!("Exact derivative, through dual numbers (what will guide inference):");
    let (time, attenuation) = simulator.predict_with_derivative(
        &bare_street,
        &transmitter,
        &receiver,
        "urban_fill",
        TrackedVariable::WaterSaturation,
    )?;
    println!(
        "  d(time) / d(fill saturation)               {:+.3} ns per tenth",
        time.derivative * 1e9 * 0.1
    );
    println!(
        "  d(attenuation) / d(fill saturation)        {:+.3} dB per tenth",
        attenuation.derivative * 0.1
    );

    let permittivity = match reference.crossings.last() {
        Some(crossing) => properties(&crossing.latents, &simulator.table)?.permittivity,
        None => 1.0,
    };
    let wavelength_m = base::units::VACUUM_SPEED / frequency_hz / permittivity.sqrt();
    let ray = fresnel_radius_m(wavelength_m, reference.length_m)?;
    println!();
    println!("  Fresnel zone halfway                       {ray:.2} m");
    println!();
    println!("Analytic computation on a virtual scene. This is not a measurement.");
    println!("Assumptions: straight ray, no refraction (level 1, phase 2).");
    Ok(())
}

fn material_properties(arguments: &[String]) -> Result<(), GprError> {
    if arguments.len() < 3 {
        return Err(GprError::MalformedFile(
            "usage: gpr2077 properties <material> <porosity> <saturation> [salinity]".to_string(),
        ));
    }
    let read = |text: &str, name: &str| -> Result<f64, GprError> {
        text.parse::<f64>()
            .map_err(|_| GprError::MalformedFile(format!("{name} is not a number: {text}")))
    };

    let table = load_table(None)?;
    let latents = Latents {
        porosity: read(&arguments[1], "porosity")?,
        water_saturation: read(&arguments[2], "saturation")?,
        salinity_g_per_liter: match arguments.get(3) {
            Some(text) => read(text, "salinity")?,
            None => 0.0,
        },
        material: arguments[0].clone(),
        temperature_c: None,
    };

    let p = properties(&latents, &table)?;
    let material = table.material(&latents.material)?;

    println!("Material       {} ({})", latents.material, material.label);
    println!("  porosity     {:.3}", latents.porosity);
    println!("  saturation   {:.3}", latents.water_saturation);
    println!("  salinity     {:.3} g/L", latents.salinity_g_per_liter);
    println!(
        "  water content {:.3} (theta = porosity x saturation)",
        latents.water_content()?
    );
    println!("Properties computed by the petrophysical law (CRIM + Archie + mixture):");
    println!("  permittivity {:.3}", p.permittivity);
    println!("  conductivity {:.4e} S/m", p.conductivity);
    println!("  density      {:.1} kg/m3", p.density);
    println!(
        "  speed        {:.4} m/ns ({:.3e} m/s)",
        p.speed_m_per_s * 1e-9,
        p.speed_m_per_s
    );
    println!();
    println!("Computation, not measurement. Source of the constants: docs/contract.md.");
    Ok(())
}
