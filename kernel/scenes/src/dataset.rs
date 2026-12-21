use std::collections::BTreeMap;
use std::path::Path;

use base::error::{check_fraction, GprError};
use base::materials::MaterialTable;
use base::rng::splitmix64;
use base::storage::{to_text, write_json};
use serde::{Deserialize, Serialize};

use crate::generator::{generate, generate_moisture_pair, Settings, VirtualScene};
use crate::measurements::{measure, MeasurementSet, MeasurementSettings};
use crate::truth::{SceneKind, Texture};

const NOISE_SEED: u64 = 0xB253_7247_4252_5549;

#[derive(Debug, Clone)]
pub struct DatasetSettings {
    pub master_seed: u64,
    pub count: usize,
    pub wall_share: f64,
    pub share_with_pit: f64,
    pub moisture_pair_share: f64,
    pub saline_share: f64,
    pub measurements: Option<MeasurementSettings>,
}

impl DatasetSettings {
    pub fn thousand_scenes(master_seed: u64) -> Self {
        DatasetSettings {
            master_seed,
            count: 1000,
            wall_share: 0.2,
            share_with_pit: 0.5,
            moisture_pair_share: 0.1,
            saline_share: 0.0,
            measurements: None,
        }
    }

    pub fn with_measurements(
        master_seed: u64,
        count: usize,
        measurements: MeasurementSettings,
    ) -> Self {
        DatasetSettings {
            master_seed,
            count,
            wall_share: 0.2,
            share_with_pit: 0.5,
            moisture_pair_share: 0.1,
            saline_share: 0.0,
            measurements: Some(measurements),
        }
    }

    pub fn evidence(master_seed: u64, count: usize, table: MaterialTable) -> Self {
        DatasetSettings {
            saline_share: 0.5,
            ..DatasetSettings::with_measurements(
                master_seed,
                count,
                MeasurementSettings::fine(table),
            )
        }
    }

    pub fn check(&self) -> Result<(), GprError> {
        if self.count == 0 {
            return Err(GprError::MalformedFile(
                "a set of zero scenes is useless".to_string(),
            ));
        }
        check_fraction("wall_share", self.wall_share)?;
        check_fraction("share_with_pit", self.share_with_pit)?;
        check_fraction("moisture_pair_share", self.moisture_pair_share)?;
        check_fraction("saline_share", self.saline_share)?;
        if let Some(measurements) = &self.measurements {
            measurements.check()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneCard {
    pub index: usize,
    pub seed: u64,
    pub id: String,
    pub kind: SceneKind,
    pub object_count: usize,
    pub contains_burial: bool,
    pub with_pit: bool,
    #[serde(default)]
    pub texture: Option<Texture>,
    pub cut_layers: usize,
    pub usable_sensors: usize,
    #[serde(default)]
    pub refusal: Vec<String>,
    pub what_is_tested: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Digest {
    pub streets: usize,
    pub walls: usize,
    pub with_pit: usize,
    pub with_burial: usize,
    pub mixed_pits: usize,
    pub layered_pits: usize,
    pub moisture_pair_scenes: usize,
    pub objects_to_find: usize,
    pub sensors_per_scene: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub contract_version: String,
    pub master_seed: u64,
    pub count: usize,
    pub fingerprint: String,
    pub with_measurements: bool,
    pub digest: Digest,
    pub cards: Vec<SceneCard>,
    pub warning: String,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub scenes: Vec<VirtualScene>,
    pub measurements: Vec<MeasurementSet>,
    pub manifest: Manifest,
}

pub fn fingerprint(text: &str) -> u64 {
    let mut value: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        value ^= u64::from(*byte);
        value = value.wrapping_mul(0x0000_0100_0000_01b3);
    }
    value
}

pub fn scene_seed(master_seed: u64, index: usize) -> u64 {
    let mut state = master_seed.wrapping_add(index as u64);
    splitmix64(&mut state)
}

pub fn bench_master_seed(master_seed: u64) -> u64 {
    if master_seed < 1_000_000 {
        return master_seed;
    }
    let mut state = master_seed;
    splitmix64(&mut state)
}

fn scene_settings_of(settings: &DatasetSettings, index: usize) -> Settings {
    let seed = scene_seed(settings.master_seed, index);
    let is_a_wall =
        (index as f64 % (1.0 / settings.wall_share.max(1e-9))) < 1.0 && settings.wall_share > 0.0;
    if is_a_wall {
        Settings::wall(seed)
    } else {
        let is_saline = settings.saline_share > 0.0
            && (index as f64 % (1.0 / settings.saline_share.max(1e-9))) < 1.0;
        let mut street_settings = if is_saline {
            Settings::saline_street(seed)
        } else {
            Settings::street(seed)
        };
        street_settings.filled_pit_probability = settings.share_with_pit;
        street_settings
    }
}

pub fn generate_dataset(settings: &DatasetSettings) -> Result<Dataset, GprError> {
    settings.check()?;
    let mut scenes: Vec<VirtualScene> = Vec::with_capacity(settings.count);
    let mut measurements: Vec<MeasurementSet> = Vec::new();
    let mut pair_scenes = 0;

    let mut index = 0;
    while scenes.len() < settings.count {
        let scene_settings = scene_settings_of(settings, index);
        let as_pair = settings.moisture_pair_share > 0.0
            && scenes.len() + 1 < settings.count
            && (index as f64 % (2.0 / settings.moisture_pair_share.max(1e-9))) < 1.0;
        if as_pair {
            let (before, after) = generate_moisture_pair(&scene_settings, 0.25, 0.65, 0.5)?;
            scenes.push(before);
            scenes.push(after);
            pair_scenes += 2;
        } else {
            scenes.push(generate(&scene_settings)?);
        }
        index += 1;
    }
    scenes.truncate(settings.count);

    if let Some(measurement_settings) = &settings.measurements {
        measurements.reserve(scenes.len());
        for (rank, scene) in scenes.iter().enumerate() {
            let noise_seed = scene_seed(settings.master_seed ^ NOISE_SEED, rank);
            measurements.push(measure(&scene.scene, measurement_settings, noise_seed)?);
        }
    }

    let manifest = build_manifest(settings, &scenes, &measurements, pair_scenes)?;
    Ok(Dataset {
        scenes,
        measurements,
        manifest,
    })
}

fn build_manifest(
    settings: &DatasetSettings,
    scenes: &[VirtualScene],
    measurements: &[MeasurementSet],
    pair_scenes: usize,
) -> Result<Manifest, GprError> {
    let mut cards = Vec::with_capacity(scenes.len());
    let mut digest = Digest {
        streets: 0,
        walls: 0,
        with_pit: 0,
        with_burial: 0,
        mixed_pits: 0,
        layered_pits: 0,
        moisture_pair_scenes: pair_scenes,
        objects_to_find: 0,
        sensors_per_scene: BTreeMap::new(),
    };
    let mut footprint_matter = String::new();

    for (index, scene) in scenes.iter().enumerate() {
        let truth = &scene.truth;
        let usable_sensors = measurements
            .get(index)
            .map(|dataset| dataset.usable_sensor_count())
            .unwrap_or(0);
        let refusal = measurements
            .get(index)
            .map(|dataset| dataset.refusal.clone())
            .unwrap_or_default();

        match truth.kind {
            SceneKind::Street => digest.streets += 1,
            SceneKind::Wall => digest.walls += 1,
        }
        if truth.contains_burial {
            digest.with_burial += 1;
        }
        if let Some(pit) = &truth.pit {
            digest.with_pit += 1;
            match pit.texture {
                Texture::Mixed => digest.mixed_pits += 1,
                Texture::Layered => digest.layered_pits += 1,
            }
        }
        digest.objects_to_find += truth.object_count();
        *digest
            .sensors_per_scene
            .entry(usable_sensors.to_string())
            .or_insert(0) += 1;

        footprint_matter.push_str(&to_text(truth)?);

        cards.push(SceneCard {
            index,
            seed: truth.seed,
            id: scene.scene.id.clone(),
            kind: truth.kind,
            object_count: truth.object_count(),
            contains_burial: truth.contains_burial,
            with_pit: truth.pit.is_some(),
            texture: truth.pit.as_ref().map(|pit| pit.texture),
            cut_layers: truth.pit.as_ref().map(|pit| pit.cut_layers).unwrap_or(0),
            usable_sensors,
            refusal,
            what_is_tested: truth.what_is_tested.clone(),
        });
    }

    Ok(Manifest {
        contract_version: base::CONTRACT_VERSION.to_string(),
        master_seed: settings.master_seed,
        count: scenes.len(),
        fingerprint: format!("{:016x}", fingerprint(&footprint_matter)),
        with_measurements: !measurements.is_empty(),
        digest,
        cards,
        warning: "GENERATED scenes and data: no real measurement, no real \
                        site, no site coordinate. Verification level V0."
            .to_string(),
    })
}

pub fn write_dataset(dataset: &Dataset, folder: &Path) -> Result<(), GprError> {
    write_json(&folder.join("manifest.json"), &dataset.manifest)?;
    for (index, scene) in dataset.scenes.iter().enumerate() {
        write_json(
            &folder.join(format!("scenes/scene-{index:04}.json")),
            &scene.scene,
        )?;
        write_json(
            &folder.join(format!("truths/truth-{index:04}.json")),
            &scene.truth,
        )?;
    }
    for (index, measurement_set) in dataset.measurements.iter().enumerate() {
        for (name, measurement) in [
            ("radar-reflection", &measurement_set.radar_reflection),
            ("croque-monsieur", &measurement_set.croque_monsieur),
            ("xrays", &measurement_set.xrays),
            ("muons", &measurement_set.muons),
        ] {
            if let Some(measurement) = measurement {
                write_json(
                    &folder.join(format!("measurements/measurements-{index:04}-{name}.json")),
                    measurement,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_mixed_reserved_benches_share_no_scene() {
        let scenes = |master: u64| -> std::collections::BTreeSet<u64> {
            (0..1000)
                .map(|i| scene_seed(bench_master_seed(master), i))
                .collect()
        };
        assert!(scenes(1_000_008).is_disjoint(&scenes(1_000_009)));
        assert_eq!(bench_master_seed(2077), 2077);
        assert_eq!(scene_seed(1_000_008, 0), scene_seed(1_000_007, 1));
    }

    fn table() -> MaterialTable {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configurations/materials/materials.toml");
        MaterialTable::load(&path).expect("material table of the repository")
    }

    fn temp_folder(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("gpr2077-set-{name}"));
        if path.exists() {
            let _ = std::fs::remove_dir_all(&path);
        }
        std::fs::create_dir_all(&path).expect("temporary folder");
        path
    }

    #[test]
    fn scene_seeds_are_all_different() {
        let mut seen = std::collections::BTreeSet::new();
        for index in 0..1000 {
            assert!(
                seen.insert(scene_seed(2077, index)),
                "seed repeated at rank {index}"
            );
        }
    }

    #[test]
    fn scene_seed_does_not_depend_on_others() {
        assert_eq!(scene_seed(2077, 743), scene_seed(2077, 743));
        assert_ne!(scene_seed(2077, 743), scene_seed(2078, 743));
    }

    #[test]
    fn fingerprint_distinguishes_two_texts_not_the_same() {
        assert_eq!(fingerprint("abc"), fingerprint("abc"));
        assert_ne!(fingerprint("abc"), fingerprint("abd"));
        assert_ne!(fingerprint(""), fingerprint("a"));
    }

    #[test]
    fn thousand_scenes_generate_with_their_truth() {
        let dataset = generate_dataset(&DatasetSettings::thousand_scenes(2077)).unwrap();
        assert_eq!(dataset.scenes.len(), 1000);
        assert_eq!(dataset.manifest.count, 1000);
        assert_eq!(dataset.manifest.cards.len(), 1000);
        for scene in &dataset.scenes {
            scene.scene.check().unwrap();
            scene.truth.check().unwrap();
        }
        let digest = &dataset.manifest.digest;
        assert_eq!(digest.streets + digest.walls, 1000);
        assert!(digest.walls > 100, "{} walls", digest.walls);
        assert!(digest.with_pit > 200, "{} pits", digest.with_pit);
        assert!(digest.mixed_pits > 50);
        assert!(digest.layered_pits > 50);
        assert!(digest.moisture_pair_scenes >= 2);
        assert!(digest.objects_to_find > 500);
    }

    const REFERENCE_FINGERPRINT: &str = "551b993ab8bfe0ba";

    #[test]
    fn reference_set_keeps_its_fingerprint() {
        let dataset = generate_dataset(&DatasetSettings::thousand_scenes(2077)).unwrap();
        assert_eq!(dataset.manifest.fingerprint, REFERENCE_FINGERPRINT);
    }

    #[test]
    fn evidence_set_is_saline_and_measured_by_fine_model() {
        let dataset = generate_dataset(&DatasetSettings {
            count: 6,
            ..DatasetSettings::evidence(2077, 6, table())
        })
        .unwrap();
        assert!(dataset.scenes.iter().any(|scene| scene
            .scene
            .objects
            .iter()
            .any(|object| { object.id == "concrete-slab" || object.id.starts_with("cable-") })));
        assert_eq!(dataset.measurements.len(), 6);
        assert!(dataset
            .measurements
            .iter()
            .any(|measurements| measurements.usable_sensor_count() >= 2));
        assert_ne!(dataset.manifest.fingerprint, REFERENCE_FINGERPRINT);
    }

    #[test]
    fn same_set_has_same_fingerprint() {
        let one = generate_dataset(&DatasetSettings {
            count: 60,
            ..DatasetSettings::thousand_scenes(2077)
        })
        .unwrap();
        let two = generate_dataset(&DatasetSettings {
            count: 60,
            ..DatasetSettings::thousand_scenes(2077)
        })
        .unwrap();
        assert_eq!(one.manifest.fingerprint, two.manifest.fingerprint);
        assert_eq!(one.manifest.fingerprint.len(), 16);
    }

    #[test]
    fn two_master_seeds_give_two_fingerprints() {
        let one = generate_dataset(&DatasetSettings {
            count: 40,
            ..DatasetSettings::thousand_scenes(1)
        })
        .unwrap();
        let two = generate_dataset(&DatasetSettings {
            count: 40,
            ..DatasetSettings::thousand_scenes(2)
        })
        .unwrap();
        assert_ne!(one.manifest.fingerprint, two.manifest.fingerprint);
    }

    #[test]
    fn adding_scenes_does_not_change_earlier_ones() {
        let short = generate_dataset(&DatasetSettings {
            count: 20,
            ..DatasetSettings::thousand_scenes(7)
        })
        .unwrap();
        let long = generate_dataset(&DatasetSettings {
            count: 40,
            ..DatasetSettings::thousand_scenes(7)
        })
        .unwrap();
        for (one, two) in short.scenes.iter().zip(long.scenes.iter()) {
            assert_eq!(one.truth, two.truth);
        }
    }

    #[test]
    fn wall_share_is_respected() {
        let dataset = generate_dataset(&DatasetSettings {
            count: 100,
            wall_share: 0.2,
            moisture_pair_share: 0.0,
            ..DatasetSettings::thousand_scenes(3)
        })
        .unwrap();
        assert_eq!(dataset.manifest.digest.walls, 20);
        assert_eq!(dataset.manifest.digest.streets, 80);
    }

    #[test]
    fn set_without_wall_contains_only_streets() {
        let dataset = generate_dataset(&DatasetSettings {
            count: 30,
            wall_share: 0.0,
            ..DatasetSettings::thousand_scenes(3)
        })
        .unwrap();
        assert_eq!(dataset.manifest.digest.walls, 0);
        assert_eq!(dataset.manifest.digest.streets, 30);
    }

    #[test]
    fn cards_say_what_each_scene_tests() {
        let dataset = generate_dataset(&DatasetSettings {
            count: 30,
            ..DatasetSettings::thousand_scenes(5)
        })
        .unwrap();
        for card in &dataset.manifest.cards {
            assert!(!card.what_is_tested.trim().is_empty());
            assert!(!card.id.trim().is_empty());
            if card.with_pit {
                assert!(card.texture.is_some());
            }
        }
        for (rank, card) in dataset.manifest.cards.iter().enumerate() {
            assert_eq!(card.index, rank);
        }
    }

    #[test]
    fn manifest_carries_its_warning() {
        let dataset = generate_dataset(&DatasetSettings {
            count: 5,
            ..DatasetSettings::thousand_scenes(1)
        })
        .unwrap();
        assert!(dataset.manifest.warning.contains("GENERATED"));
        assert!(dataset.manifest.warning.contains("V0"));
        assert_eq!(dataset.manifest.contract_version, base::CONTRACT_VERSION);
    }

    #[test]
    fn small_set_with_measurements_provides_data() {
        let dataset = generate_dataset(&DatasetSettings::with_measurements(
            2077,
            12,
            MeasurementSettings::defaults(table()),
        ))
        .unwrap();
        assert_eq!(dataset.measurements.len(), 12);
        assert!(dataset.manifest.with_measurements);
        let usable: usize = dataset
            .measurements
            .iter()
            .map(|measurement| measurement.usable_sensor_count())
            .sum();
        assert!(usable >= 24, "{usable} sensors in all");
        for card in &dataset.manifest.cards {
            assert!(card.usable_sensors >= 1, "{}", card.id);
        }
    }

    #[test]
    fn set_writes_and_reads_back() {
        let folder = temp_folder("writing");
        let dataset = generate_dataset(&DatasetSettings::with_measurements(
            42,
            4,
            MeasurementSettings::defaults(table()),
        ))
        .unwrap();
        write_dataset(&dataset, &folder).unwrap();

        assert!(folder.join("manifest.json").exists());
        assert!(folder.join("scenes/scene-0000.json").exists());
        assert!(folder.join("truths/truth-0003.json").exists());

        let reread: Manifest = base::storage::read_json(&folder.join("manifest.json")).unwrap();
        assert_eq!(reread, dataset.manifest);

        let scene: base::scene::Scene =
            base::storage::read_json(&folder.join("scenes/scene-0000.json")).unwrap();
        assert!(scene.check().is_ok());
        assert_eq!(scene, dataset.scenes[0].scene);

        let written_measurements = std::fs::read_dir(folder.join("measurements"))
            .unwrap()
            .count();
        assert!(
            written_measurements >= 4,
            "{written_measurements} measurement files"
        );
    }

    #[test]
    fn absurd_settings_are_rejected() {
        assert!(generate_dataset(&DatasetSettings {
            count: 0,
            ..DatasetSettings::thousand_scenes(1)
        })
        .is_err());
        assert!(generate_dataset(&DatasetSettings {
            wall_share: 1.5,
            ..DatasetSettings::thousand_scenes(1)
        })
        .is_err());
    }
}
