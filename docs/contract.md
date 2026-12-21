# GPR-2077 — common contract (specification, phase 1)

Contract version: **1.0** — 19/10/2026.

The common contract is the "Docker image" of the project: **six standard objects** that
every module can read and write. A new sensor is a module (simulator + likelihood), a new
piece of software is a connector, and the engine does not change.

This document is the reference. The Rust types of `kernel/base/src/` are its literal
translation; if the two disagree, it is a defect to fix, not an interpretation to choose.

## General rules

1. **Strict SI units inside.** Meter, second, kilogram, siemens per meter, radian.
   Customary units (nanosecond, megahertz, g/cm³, inch, foot) only live in input files and
   in `configurations/countries/*.toml`; they are converted as soon as they are read by
   `base::units`.
2. **Free frames.** A pair of EPSG codes — one horizontal, one vertical — plus a local site
   frame. No country is hard-wired into the core. France (EPSG:2154 + EPSG:5720) is only a
   configuration example.
3. **Declared origin.** Every value carries its origin: `Measurement`, `Reconstruction` or
   `Simulation`. An image is never presented as a measurement.
4. **Mandatory traceability.** Versions, random seeds, verification level V0 to V3, and
   the exact scope of what has been checked.
5. **Every object reads back without loss.** A file round trip must give back the same
   bytes, bit for bit, floats included.

## File formats

| Use | Format | Status in phase 1 |
|---|---|---|
| Metadata, scenes, measurements, outcomes | **JSON** (UTF-8, LF, indented, bit-exact reading) | done, bit-exact round trip tested |
| Large arrays (radar traces, volumes) | **Zarr v3** (single chunk, raw bytes, little-endian) | done, writing and reading |
| Tables (samples, object catalogs) | **Parquet** | specified here, wired in phase 10 by the `connectors` crate |

**Requirement on floats.** An `f64` must cross the file without losing a single bit. On
writing, the shortest text that reads back the same number is enough (Ryu algorithm). On
reading, the default fast parser of `serde_json` is only accurate "to within one bit": the
`float_roundtrip` option is therefore **mandatory** and enabled in `kernel/Cargo.toml`. The
number `0.9188580127069649` is the case that revealed it; it now serves as a
non-regression test.

Why Parquet is postponed: it is an **exchange** format with external software, hence the
responsibility of the `connectors` crate (N1 + N10), which arrives in phase 10 with the
real files. The phase 1 "done when" criterion bears on the scene and the measurement,
which are in JSON + Zarr.

### Zarr v3 layout written by the kernel

```
my-array.zarr/
├── zarr.json        metadata: shape, type, codecs, attributes
└── c/0/0            a single chunk, little-endian f64, C order (last dimension contiguous)
```

Limit accepted in phase 1: **a single chunk** per array, no compression. Chunking and
compression arrive with large volumes (phase 9).

---

## 1. Scene — what lies under the street or behind the wall

This is the unknown `S` of the fusion formula. Its dimension is variable: the number of
objects `K` is part of the unknown (phase 5).

| Field | Type | Unit | Role |
|---|---|---|---|
| `id` | text | — | identifier of the site or the scene |
| `contract_version` | text | — | version of this document (`"1.0"`) |
| `frame` | `Frame` | — | horizontal + vertical EPSG, origin and rotation of the local frame |
| `inspected_surface` | `InspectedSurface` | — | `Soil`, `Wall`, `Arch` or `Ceiling`, with its normal |
| `extent` | `Extent` | m | box of the studied domain, in the local frame |
| `background` | `Background` | — | layers stacked along the normal + random field |
| `objects` | list of `Object` | — | `K` objects, `K` variable |
| `residual_field` | `Option<ArrayKey>` | — | reference to a Zarr array: what the objects do not explain |
| `traceability` | `Traceability` | — | versions, seeds, level V0–V3, scope |

### Inspected surface

The normal points **from the sensor towards the matter**. The background is layered along
this normal, and the "depth" of an object is counted on the same axis. That is all that
distinguishes a roadway from a wall: the equations do not change.

| Value | Typical normal | Use case |
|---|---|---|
| `Soil` | downwards | roadway, sidewalk |
| `Wall` | horizontal | facing, pillar, walled-up vault |
| `Arch` | upwards | sewer ceiling (receiver of the croque-monsieur mode) |
| `Ceiling` | upwards | crypt, cellar |

### Background

| Field | Type | Unit | Role |
|---|---|---|---|
| `layers` | list of `Layer` | — | from the surface inwards |
| `random_field` | `Option<RandomField>` | — | heterogeneity: Matérn kernel (`nu`, `correlation_length_m`, `variance`) |

A `Layer` carries a `name`, a `thickness_m` and its `latents`.

### Latents — the hidden variables of a material

This is the input of the petrophysical law `g`.

| Field | Unit | Domain |
|---|---|---|
| `porosity` | — | [0, 1] |
| `water_saturation` | — | [0, 1] |
| `salinity_g_per_liter` | g/L | ≥ 0 |
| `material` | — | key in `configurations/materials/materials.toml` |
| `temperature_c` | °C | optional, informative in phase 1 |

### Object

| Field | Type | Role |
|---|---|---|
| `id` | text | stable identifier within the scene |
| `object_type` | `ObjectType` | see the table below |
| `geometry` | `Geometry` | `Box`, `Cylinder`, `Ellipsoid` or `Polyline` |
| `center`, `rotation_rad` | m, rad | position and orientation in the local frame |
| `latents` | `Latents` | matter of the object |
| `prior_confidence` | number | [0, 1], prior only — **it is not a computed probability** |

Object types: `Utility`, `Pit`, `Coffin`, `Vault`, `Masonry`, `WalledVoid`, `Pillar`,
`Unknown`.

**`Unknown` exists twice, deliberately**: as an object type (a shape seen but not
identified) and as `residual_field` (a spread signal that nothing explains). Both say "I
don't know" at different scales.

---

## 2. Measurement — what was actually measured

| Field | Type | Unit | Role |
|---|---|---|---|
| `id` | text | — | — |
| `contract_version` | text | — | `"1.0"` |
| `sensor` | `Sensor` | — | physics, brand, model, band or energy |
| `frame` | `Frame` | — | the same as for a scene |
| `transmitter_poses` | list of `Pose` | m, rad | **free** geometry |
| `receiver_poses` | list of `Pose` | m, rad | independent lists |
| `axis` | `Axis` | SI | `Time` (s), `Energy` (J), `Angle` (rad) or `Frequency` (Hz) |
| `data` | `Data` | SI | `n_traces × n_samples` array + physical unit |
| `noise` | `Noise` | SI | law (`Gauss`, `Student`, `Poisson` or `Mixture`), standard deviation, degrees of freedom, counting factor, outlier share, systematics, overdispersion of a count (`Var = μ + φμ²`, negative binomial; 0 = Poisson) |
| `calibration` | `Calibration` | SI | gain, `t0_s`, antenna spacing, source wavelet |
| `traceability` | `Traceability` | — | — |

Recognized physics: `RadarReflection`, `RadarTransmission` (the croque-monsieur mode),
`Muons`, `XRays`, `Electric`.

Transmitter and receiver poses are **two independent lists**: this is what allows
reflection (same cart), roadway → sewer transmission, cross-borehole tomography and
measurement in front of a wall, without changing the format.

Noise is **robust by default** (Student): a single spurious echo must not carry away the
reconstruction. The standard deviation used by the likelihood is the **effective** one,
`sqrt(std_dev² + systematic_variance)`: two independent sources, hence two variances that
add up. `systematic_variance` carries the **model error**, what the forward model cannot
represent. Omitting it makes the probabilities uncalibrated: measured in phase 4, 90 %
intervals 4 cm wide that contained the truth only 14 % of the time, against 86 to 96 %
once the model error was declared. Sensors that **count particles** (X-rays, muons) use
`Poisson`: their standard deviation is not a free parameter, it is the square root of the
count. The data stay rates (SI) and `counting_factor` converts a rate into hits.
Systematic errors are described by a Gaussian background field (variance + correlation
length).

---

## 3. Simulator — the forward operator `G_k`

Interface, not data. `G_k = H_k ∘ P_k ∘ g`: petrophysics, then physics, then instrument.

| Function | Role |
|---|---|
| `predict(scene, measurement)` | predicts what the sensor should read |
| `derivatives(scene, measurement)` | derivatives of the prediction (dual numbers), optional |
| `fidelity()` | `Analytic` (1), `Emulator` (2), `Reference` (3: FDTD, Monte Carlo) |
| `estimated_cost(measurement)` | expected computation seconds and memory |
| `validity_domain()` | bounds on permittivity, conductivity, frequency, depth |
| `supported_physics()` | which physics this simulator can handle |
| `version()` | for traceability |

A simulator that leaves its validity domain must **say so**, not extrapolate. When an
extrapolation is unavoidable and quantifiable, the prediction carries
`out_of_domain_share` (0 to 1, worst trace): the share of the value computed outside the
validated domain. First use: the muon spectrum below 0.576 GeV/c.

## 4. Likelihood — `p(d_k | G_k(S))`

| Function | Role |
|---|---|
| `log_likelihood(measurement, prediction)` | natural logarithm, always |
| `law()` | the noise law used |

Fusion is the **product** of the likelihoods of all sensors, hence the **sum** of their
logarithms. This is where, and nowhere else, sensors are combined.

## 5. Prior map — `p(S | A)`

| Field | Unit | Role |
|---|---|---|
| `densities` | objects/m² | density λ per object type |
| `known_utilities` | m | polylines + diameter + position uncertainty |
| `soil_classes` | — | polygons + prior bounds on the latents |
| `excluded_zones` | — | polygons where no search is done |
| `source`, `date`, `confidence_level` | — | where this map comes from |

Filled by the **cadastre AI**, which is a separate project. Here the format and the
connector are fixed (phase 12). A missing map is a normal case: the chain must work
without it.

Mathematical reminder, checked in Lean: two
different subsurfaces can produce exactly the same measurements. **Priors are not a
convenience, they are mathematically mandatory.**

## 6. Outcome — what comes out

| Field | Role |
|---|---|
| `samples` | scenes drawn from the posterior (table, phase 4) |
| `probabilities_per_object` | P(type) per object, **computed** |
| `probabilities_per_zone` | P(burial in Z) + credible interval |
| `reconstructed_volume` | Zarr reference: value and uncertainty per voxel — what feeds the rendering |
| `residual` | unexplained share of the signal |
| `diagnostics` | convergence, log-evidence, unexplained share |
| `traceability.level` | V0 to V3 |
| `traceability.checked_perimeter` | the exact sentence of what has been checked |
| `traceability.warnings` | "too good" alarm, sensor out of domain, missing calibration |
| `agent_log` | what the agent decided, with what, and what left the machine |
| `traceability` | versions and seeds |

Hard rule: **no probability without computation**. In phase 1, no probability field is
filled, since nothing is computed yet.

---

## Verification levels

| Level | Meaning |
|---|---|
| **V0** | hypothesis: plausible, not checked |
| **V1** | consistent with physics and with another implementation (the Python lab) |
| **V2** | blind-calibrated on data whose truth was hidden |
| **V3** | confirmed in the field (trench, micro-borehole) |

Everything phase 1 produces is **V1 at best**: the laws are consistent and checked against
the literature and against the Python oracle, but nothing is calibrated in the field.

## Petrophysical law `g`

Inputs: porosity φ, water saturation S_w, salinity, material.
Outputs: relative permittivity ε, conductivity σ (S/m), density ρ (kg/m³), speed v (m/s).

**Permittivity — CRIM** (Birchak et al. 1974; Roth et al. 1990):

```
sqrt(eps) = (1 - phi) sqrt(eps_s) + phi Sw sqrt(eps_water) + phi (1 - Sw) sqrt(eps_air)
```

**Density — linear mixture of the three phases:**

```
rho = (1 - phi) rho_s + phi Sw rho_water + phi (1 - Sw) rho_air
```

**Conductivity — Archie** (Archie 1942), plus the intrinsic conduction of the matrix:

```
sigma = (1 / a) phi^m Sw^n sigma_water + sigma_s
sigma_water = 0.005 + 0.15 x salinity     (S/m, salinity in g/L, valid up to ~40 g/L)
```

**Radar speed** (non-magnetic, low-loss medium): `v = c / sqrt(eps)`.

**Independent check — Topp et al. 1980**: `eps = 3.03 + 9.3 θ + 146 θ² − 76.7 θ³` with
θ = φ·S_w. Topp is a fit on **mineral soils of porosity ≈ 0.45**: CRIM and Topp meet within
15 % under these conditions (measured: 0.8 % to 11 %). At lower porosity, CRIM legitimately
exceeds Topp — less air for the same water. **Topp checks CRIM, it does not replace it.**

Constants used, with their source:

| Constant | Value | Source |
|---|---|---|
| ε water (20 °C) | 80.1 | CRC Handbook |
| ε air | 1.0 | exact by definition |
| ρ water (20 °C) | 998.2 kg/m³ | CRC Handbook |
| ρ air (20 °C, 1013 hPa) | 1.2 kg/m³ | — |
| σ slightly mineralized water | 0.005 S/m | order of magnitude of groundwater |
| σ per g/L of salt | 0.15 S/m | seawater 35 g/L → 5.26 S/m against ~5.3 measured |

## Reproducible randomness

The kernel does **not** use a library generator: a seed must give the same sequence on
Ubuntu as on Windows, today as in five years, in Rust as in Python. Two public-domain
algorithms with a published reference:

- **SplitMix64** (Steele, Lea, Flood, 2014) unfolds the seed into a 256-bit state;
- **xoshiro256\*\*** (Blackman, Vigna, 2018) produces the sequence.

Floats take the 53 high-order bits: `(integer >> 11) × 2⁻⁵³`, hence in [0, 1). The first
values of five seeds are frozen in `lab/references/reference-values.json` and read back by
the tests on both sides.

## What phase 1 does not do

- **No reprojection between EPSG codes.** The contract carries and checks them; converting
  one EPSG code to another requires PROJ, which will come with `connectors` (phase 10).
- **No physics.** The simulators are empty interfaces (phase 2).
- **No inference, no probability.** No probability field is filled.
- **No AI, no network.** Nothing leaves the machine.
- **No Parquet** (phase 10), no Zarr chunking or compression (phase 9).
