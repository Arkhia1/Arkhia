use base::frames::{Exposure, Frame, Point3};
use base::materials::MaterialTable;
use base::measurement::{Axis, Data, Measurement, Noise, Sensor};
use base::traceability::Origin;
use scenes::measurements::MeasurementSet;

use crate::bench::{generate_bench, BenchSettings};
use crate::direct::{FastModel, Template};
use crate::parameters::Parameters;

pub fn table() -> MaterialTable {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../configurations/materials/materials.toml");
    MaterialTable::load(&path).expect("material table of the repository")
}

pub fn reference_model(template: Template) -> FastModel {
    FastModel::new(table(), template, 400e6, 6.0, 3.0).expect("fast model")
}

pub fn radar_reflection_measurement(x_m: f64) -> Measurement {
    Measurement::new(
        "radar-test",
        Sensor::radar_reflection(400e6),
        Frame::france_example(),
        vec![Exposure::from_position(Point3::new(x_m, 3.0, 0.0))],
        vec![Exposure::from_position(Point3::new(x_m + 0.2, 3.0, 0.0))],
        Axis::regular_time(1, 1e-10).expect("axis"),
        Data::new(1, 1, "s", vec![0.0], Origin::Simulation).expect("data"),
        Noise::gaussian(0.2e-9).expect("noise"),
    )
    .expect("test measurement")
}

pub fn case_measurements(seed: u64) -> (FastModel, MeasurementSet, Parameters) {
    let settings = BenchSettings::de_reference(1, seed, table());
    let bench = generate_bench(&settings).expect("single-case bench");
    let case = bench.into_iter().next().expect("a case");
    (
        settings.model().expect("fast model"),
        case.measurements,
        case.truth,
    )
}
