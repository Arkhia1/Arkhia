import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpr_lab import muons as mu

SOIL_DENSITY_G_PER_CM3 = 2.0
PDG_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "references", "pdg-muE-standard-rock-2024.txt")

def pdg_rows():
    rows = []
    with open(PDG_TABLE, encoding="utf-8") as file:
        for line in file:
            fields = line.split()
            try:
                kinetic_mev, range_ = float(fields[0]), float(fields[8])
            except (IndexError, ValueError):
                continue
            if 10.0 <= kinetic_mev <= 1e7:
                rows.append((kinetic_mev / 1000.0, range_))
    return rows

def gap_to_bess(spectrum, momentum, measurement):
    return spectrum(momentum) * 1e4 / measurement - 1.0

def test_guan_matches_bess_within_fifteen_percent_over_whole_measured_domain():
    for momentum, measurement in mu.BESS_TEV:
        assert abs(gap_to_bess(mu.momentum_differential_flux, momentum, measurement)) < 0.15

def test_guan_matches_bess_within_seven_percent_above_one_gev():
    for momentum, measurement in mu.BESS_TEV:
        if momentum >= 1.0:
            assert abs(gap_to_bess(mu.momentum_differential_flux, momentum, measurement)) < 0.07

def test_guan_is_closer_to_bess_than_reyna_where_reyna_is_valid():
    for momentum, measurement in mu.BESS_TEV:
        if momentum >= 1.0:
            new = abs(gap_to_bess(mu.momentum_differential_flux, momentum, measurement))
            old = abs(gap_to_bess(mu.reyna_spectrum, momentum, measurement))
            assert new < old

def test_integrated_vertical_flux_is_shukla_and_sankrith():
    assert mu.flux_beyond(0.0) == pytest.approx(88.0, abs=2 * 2.4)

def test_range_recovers_pdg_table_nodes():
    for energy, range_ in mu.STANDARD_ROCK_RANGE:
        assert mu.min_kinetic_energy_gev(range_) == pytest.approx(energy, rel=1e-12)

def test_interpolation_matches_whole_pdg_table():
    rows = pdg_rows()
    assert len(rows) > 90
    for energy, range_ in rows:
        tolerance = 4e-3 if energy <= 100.0 else 6.5e-3
        assert mu.min_kinetic_energy_gev(range_) == pytest.approx(energy, rel=tolerance)

def test_one_gev_per_c_needs_498_g_per_cm2_not_409():
    kinetic = mu.momentum_energy(1.0) - mu.MUON_MASS_GEV
    assert mu.min_kinetic_energy_gev(497.9) == pytest.approx(kinetic, rel=2e-3)

def test_flux_decreases_with_depth_between_zero_and_five_meters():
    previous = float("inf")
    for centimeters in range(0, 501, 10):
        mass = centimeters * SOIL_DENSITY_G_PER_CM3
        flux = mu.flux_beyond(mass, points=4000)
        assert flux < previous, f"at {centimeters} cm"
        previous = flux

def test_extrapolated_share_is_returned_and_vanishes_inside_measured_domain():
    assert mu.out_of_domain_share(0.0) == pytest.approx(0.1921, rel=1e-3)
    assert mu.out_of_domain_share(180.0) == pytest.approx(0.0549, rel=1e-2)
    assert mu.out_of_domain_share(257.0) > 0.0
    assert mu.out_of_domain_share(259.0) == 0.0

def test_caprice94_on_the_ground_per_bin():
    expected_values = [1.002, 0.947, 0.904, 0.891, 0.898, 0.897]
    for (low, _, ratio), expected in zip(mu.ratios_to_caprice94(), expected_values):
        assert ratio == pytest.approx(expected, abs=0.005), low

def test_gap_between_sites_grows_as_momentum_drops():
    ratios = dict(mu.caprice94_over_bess())
    assert ratios[1.97] == pytest.approx(1.119, abs=0.01)
    assert ratios[0.599] == pytest.approx(1.186, abs=0.01)
    assert ratios[0.599] > ratios[1.97] + 0.05

def test_five_meters_of_soil_let_forty_three_and_a_half_muons_through():
    assert mu.flux_beyond(5.0 * 100 * SOIL_DENSITY_G_PER_CM3) == pytest.approx(43.545, rel=1e-4)

def test_negative_or_undefined_mass_is_rejected():
    for mass in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            mu.flux_beyond(mass)
