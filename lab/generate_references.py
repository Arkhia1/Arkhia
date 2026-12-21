import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gpr_lab import rng, petrophysics as pp

REFERENCES_VERSION = "1.0"

def crim_cases():
    cases = []
    cases.append(dict(name="pure_solid_sand", porosity=0.0, saturation=0.0,
                      solid_permittivity=4.7,
                      comment="phi = 0: the matrix must be recovered exactly"))
    cases.append(dict(name="pure_water", porosity=1.0, saturation=1.0,
                      solid_permittivity=4.7,
                      comment="phi = 1, Sw = 1: water must be recovered exactly"))
    cases.append(dict(name="pure_air", porosity=1.0, saturation=0.0,
                      solid_permittivity=4.7,
                      comment="phi = 1, Sw = 0: air must be recovered exactly"))
    cases.append(dict(name="dry_sand", porosity=0.35, saturation=0.0,
                      solid_permittivity=4.7, comment="dry fill sand"))
    cases.append(dict(name="wet_sand", porosity=0.35, saturation=0.57,
                      solid_permittivity=4.7, comment="wet sand, theta ~ 0.20"))
    cases.append(dict(name="wet_clay", porosity=0.50, saturation=0.70,
                      solid_permittivity=5.5, comment="wet clay, theta = 0.35"))
    cases.append(dict(name="urban_fill", porosity=0.30, saturation=0.50,
                      solid_permittivity=5.0, comment="urban fill, theta = 0.15"))
    cases.append(dict(name="concrete", porosity=0.12, saturation=0.30,
                      solid_permittivity=6.0, comment="slightly damp roadway concrete"))
    for c in cases:
        c["permittivity"] = pp.crim_permittivity(
            c["porosity"], c["saturation"], c["solid_permittivity"])
        c["speed_m_per_s"] = pp.wave_speed(c["permittivity"])
    return cases

def topp_cases():
    cases = []
    for theta in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        porosity = 0.45
        saturation = theta / porosity
        crim = pp.crim_permittivity(porosity, saturation, 4.7)
        topp = pp.topp_permittivity(theta)
        cases.append(dict(
            water_content=theta,
            porosity=porosity,
            saturation=saturation,
            solid_permittivity=4.7,
            crim_permittivity=crim,
            topp_permittivity=topp,
            relative_gap=abs(crim - topp) / topp,
        ))
    return cases

def archie_cases():
    cases = []
    cases.append(dict(name="archie_by_hand", porosity=0.30, saturation=1.0, salinity=0.0,
                      factor_a=1.0, exponent_m=2.0, exponent_n=2.0,
                      solid_conductivity=0.0,
                      comment="F = 1/0.3^2 = 11.11; sigma = sigma_water/F"))
    cases.append(dict(name="archie_half_saturation", porosity=0.30, saturation=0.50,
                      salinity=0.0, factor_a=1.0, exponent_m=2.0, exponent_n=2.0,
                      solid_conductivity=0.0,
                      comment="Sw^n = 0.25: the conductivity must be divided by 4"))
    cases.append(dict(name="sand_fresh_water", porosity=0.35, saturation=0.57, salinity=0.3,
                      factor_a=1.0, exponent_m=1.4, exponent_n=2.0,
                      solid_conductivity=1.0e-4, comment="sand, fresh groundwater"))
    cases.append(dict(name="saline_clay", porosity=0.50, saturation=1.0, salinity=35.0,
                      factor_a=1.0, exponent_m=2.2, exponent_n=2.0,
                      solid_conductivity=2.0e-3,
                      comment="clay in seawater: beyond radar budget case (v1.5, § 1.3)"))
    for c in cases:
        c["water_conductivity"] = pp.water_conductivity(c["salinity"])
        c["conductivity"] = pp.archie_conductivity(
            c["porosity"], c["saturation"], c["salinity"],
            c["factor_a"], c["exponent_m"], c["exponent_n"], c["solid_conductivity"])
    return cases

def density_cases():
    cases = []
    cases.append(dict(name="saturated_sand", porosity=0.40, saturation=1.0,
                      solid_density=2650.0,
                      comment="0.6 x 2650 + 0.4 x 998.2 = 1989.28 kg/m3"))
    cases.append(dict(name="dry_sand", porosity=0.40, saturation=0.0,
                      solid_density=2650.0,
                      comment="dry sand: ~1590 kg/m3, usual order of magnitude"))
    cases.append(dict(name="earth_1800", porosity=0.25, saturation=0.30,
                      solid_density=2400.0,
                      comment="must fall close to 1.8 g/cm3, the earth of the v1.5 calculations"))
    cases.append(dict(name="nist_concrete", porosity=0.12, saturation=0.30,
                      solid_density=2500.0,
                      comment="must fall close to 2300 kg/m3 (NIST concrete ordinary)"))
    for c in cases:
        c["density"] = pp.mixture_density(c["porosity"], c["saturation"], c["solid_density"])
    return cases

def rng_cases():
    cases = []
    for seed in (0, 1, 42, 2077, 18446744073709551615):
        g = rng.Generator(seed)
        integers = g.integers(8)
        g2 = rng.Generator(seed)
        g2.integers(8)
        floats = g2.floats(4)
        cases.append(dict(seed=seed,
                          first_integers=[str(x) for x in integers],
                          next_floats=floats))
    return cases

def build():
    return {
        "version": REFERENCES_VERSION,
        "produced_by": "lab/generate_references.py",
        "warning": ("Values COMPUTED by the Python lab, not measurements. "
                          "Verification level V1: physical consistency and agreement "
                          "between the two implementations."),
        "constants": {
            "water_permittivity": pp.WATER_PERMITTIVITY,
            "air_permittivity": pp.AIR_PERMITTIVITY,
            "water_density": pp.WATER_DENSITY,
            "air_density": pp.AIR_DENSITY,
            "pure_water_conductivity": pp.PURE_WATER_CONDUCTIVITY,
            "conductivity_per_gram_per_liter": pp.CONDUCTIVITY_PER_GRAM_PER_LITER,
        },
        "crim": crim_cases(),
        "topp": topp_cases(),
        "archie": archie_cases(),
        "density": density_cases(),
        "rng": rng_cases(),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "references", "reference-values.json")
    parser.add_argument("--output", default=default, help="JSON file to write")
    arguments = parser.parse_args()

    folder = os.path.dirname(os.path.abspath(arguments.output))
    if not os.path.isdir(folder):
        os.makedirs(folder)

    data = build()
    with open(arguments.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=True, indent=2, sort_keys=True)
        f.write("\n")
    print("written: %s" % arguments.output)
    print("  %d CRIM cases, %d Topp cases, %d Archie cases, %d density cases, %d random sequences"
          % (len(data["crim"]), len(data["topp"]), len(data["archie"]),
             len(data["density"]), len(data["rng"])))

if __name__ == "__main__":
    main()
