# Lab — mathematical laboratory of GPR-2077

The lab is the **oracle** of the project: formulas are written readably in Python, compared
to the literature, then frozen in a reference values file that the Rust kernel tests read
back. If the two implementations diverge by a hair, the Rust tests fail and it is
immediately clear which one moved.

Nothing here runs in the field. The Rust kernel is the only production code.

## Content

| File | Role |
|---|---|
| `gpr_lab/petrophysics.py` | CRIM, Archie, density mixture, Topp 1980, wave speed |
| `gpr_lab/rng.py` | Reproducible generator (SplitMix64 + xoshiro256\*\*) |
| `gpr_lab/muons.py` | Muon spectrum and range, against published measurements |
| `gpr_lab/resolution.py` | Resolution limits of two graves 1.6 m apart |
| `generate_references.py` | Writes `references/reference-values.json`, read by the Rust tests |
| `references/reference-values.json` | Frozen values: **computed**, never measured (level V1) |
| `tests/` | Tests, each with its source cited |

## Install and run

```bash
python -m pip install -r requirements.txt
python -m pytest lab -q                  # from the repository root
python lab/generate_references.py        # regenerate the reference values
```

JAX arrives with the derivatives and only installs cleanly on Linux or WSL: it is
deliberately absent from `requirements.txt` for now.

## What the tests check

- **Exact limit cases**: zero porosity → the matrix; saturated porosity 1 → water; dry
  porosity 1 → air.
- **CRIM ↔ Topp 1980 cross-agreement**: 0.8 % to 11 % gap for a porosity of 0.45, the one
  Topp was calibrated on.
- **Known limit**: at lower porosity (compact fill), CRIM legitimately exceeds Topp — less
  air for the same water. Topp **checks** CRIM, it does not replace it.
- **Archie**: formation factor computed by hand (φ = 0.3, m = 2 → F = 11.11) and exact
  division by 4 at half saturation (n = 2).
- **Seawater**: 35 g/L → 5.3 S/m within 2 %.
- **Densities**: saturated sand 1989.28 kg/m³ exactly; concrete close to NIST's 2300 kg/m³;
  earth close to the 1.8 g/cm³ used in `calc-tools/`.
- **Radar speed**: ε = 20 → 0.067 m/ns, the usual value in wet clay.
- **Randomness**: same seed → same sequence; floats in [0, 1); mean of 20,000 draws within
  1 % of 0.5.

## Sources cited in the tests

- **[CRIM]** J. R. Birchak et al., *Proc. IEEE* 62(1), 1974; K. Roth et al., *Water
  Resources Research* 26(10), 1990.
- **[T]** G. C. Topp, J. L. Davis, A. P. Annan, *Water Resources Research* 16(3), 1980.
- **[A]** G. E. Archie, *Trans. AIME* 146, 1942.
- **[C]** CRC Handbook of Chemistry and Physics (water at 20 °C).
- **[D]** D. J. Daniels, *Ground Penetrating Radar*, 2nd ed., IET, 2004.
- **[N]** NIST, "Concrete, Ordinary" (already used in `calc-tools/`).
