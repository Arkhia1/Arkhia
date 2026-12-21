import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpr_lab import petrophysics as pp

def test_crim_without_porosity_returns_the_matrix():
    assert pp.crim_permittivity(0.0, 0.0, 4.7) == pytest.approx(4.7, rel=1e-15)

def test_crim_all_water_returns_water():
    assert pp.crim_permittivity(1.0, 1.0, 4.7) == pytest.approx(pp.WATER_PERMITTIVITY, rel=1e-15)

def test_crim_all_air_returns_air():
    assert pp.crim_permittivity(1.0, 0.0, 4.7) == pytest.approx(1.0, rel=1e-15)

def test_crim_grows_with_water():
    values = [pp.crim_permittivity(0.4, sw / 10.0, 4.7) for sw in range(11)]
    assert all(b > a for a, b in zip(values, values[1:]))

def test_crim_dry_sand_literature_value():
    eps = pp.crim_permittivity(0.35, 0.0, 4.7)
    assert 2.5 <= eps <= 3.5, eps

def test_crim_rejects_an_absurd_input():
    with pytest.raises(ValueError):
        pp.crim_permittivity(1.5, 0.5, 4.7)
    with pytest.raises(ValueError):
        pp.crim_permittivity(0.3, -0.1, 4.7)
    with pytest.raises(ValueError):
        pp.crim_permittivity(0.3, 0.5, 0.5)

@pytest.mark.parametrize("theta", [0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
def test_crim_agrees_with_topp(theta):
    porosity = 0.45
    crim = pp.crim_permittivity(porosity, theta / porosity, 4.7)
    topp = pp.topp_permittivity(theta)
    gap = abs(crim - topp) / topp
    assert gap < 0.15, "theta = %.2f: CRIM %.2f versus Topp %.2f, gap %.1f %%" % (
        theta, crim, topp, 100.0 * gap)

def test_topp_published_values():
    assert pp.topp_permittivity(0.10) == pytest.approx(5.3433, abs=1e-4)
    assert pp.topp_permittivity(0.30) == pytest.approx(16.8891, abs=1e-4)

def test_topp_zero_water_close_to_dry_soil():
    assert pp.topp_permittivity(0.0) == pytest.approx(3.03, abs=1e-12)

def test_archie_formation_factor_by_hand():
    sigma_water = pp.water_conductivity(0.0)
    expected = sigma_water * 0.3 ** 2
    assert pp.archie_conductivity(0.3, 1.0, 0.0) == pytest.approx(expected, rel=1e-15)
    assert 1.0 / 0.3 ** 2 == pytest.approx(11.1111, abs=1e-4)

def test_archie_partial_saturation_divides_by_four():
    full = pp.archie_conductivity(0.3, 1.0, 0.0)
    half = pp.archie_conductivity(0.3, 0.5, 0.0)
    assert half == pytest.approx(full / 4.0, rel=1e-15)

def test_seawater_conductivity():
    assert pp.water_conductivity(35.0) == pytest.approx(5.3, rel=0.02)

def test_water_conductivity_increasing_and_positive():
    assert pp.water_conductivity(0.0) > 0.0
    assert pp.water_conductivity(10.0) > pp.water_conductivity(1.0)
    with pytest.raises(ValueError):
        pp.water_conductivity(-1.0)

def test_archie_saline_clay_beyond_radar_budget():
    sigma = pp.archie_conductivity(0.50, 1.0, 35.0, exponent_m=2.2, solid_conductivity=2.0e-3)
    assert sigma > 1.0, sigma

def test_saturated_sand_density_by_hand():
    assert pp.mixture_density(0.40, 1.0, 2650.0) == pytest.approx(1989.28, abs=1e-9)

def test_dry_sand_density_usual_order_of_magnitude():
    assert pp.mixture_density(0.40, 0.0, 2650.0) == pytest.approx(1590.0, rel=0.01)

def test_earth_density_of_v15_calculations():
    density = pp.mixture_density(0.25, 0.30, 2400.0)
    assert 1700.0 <= density <= 1900.0, density

def test_concrete_density_close_to_nist():
    density = pp.mixture_density(0.12, 0.30, 2500.0)
    assert density == pytest.approx(2300.0, rel=0.03), density

def test_density_rejects_a_zero_matrix():
    with pytest.raises(ValueError):
        pp.mixture_density(0.3, 0.5, 0.0)

def test_speed_in_vacuum():
    assert pp.wave_speed(1.0) == pytest.approx(299792458.0, rel=1e-15)

def test_speed_in_wet_clay_close_to_0_067_m_per_ns():
    v_m_per_ns = pp.wave_speed(20.0) * 1e-9
    assert v_m_per_ns == pytest.approx(0.067, abs=0.001)

def test_speed_decreases_with_permittivity():
    assert pp.wave_speed(4.0) > pp.wave_speed(9.0) > pp.wave_speed(80.1)

def test_water_content_is_porosity_times_saturation():
    assert pp.water_content(0.4, 0.5) == pytest.approx(0.20, rel=1e-15)
    assert pp.water_content(0.0, 1.0) == 0.0

def test_topp_only_holds_near_its_calibration_porosity():
    theta = 0.15
    topp = pp.topp_permittivity(theta)

    close = pp.crim_permittivity(0.45, theta / 0.45, 4.7)
    assert abs(close - topp) / topp < 0.15

    compact = pp.crim_permittivity(0.30, theta / 0.30, 5.0)
    assert compact > topp
    assert abs(compact - topp) / topp > 0.15

def test_end_to_end_consistency_on_urban_fill():
    eps = pp.crim_permittivity(0.30, 0.50, 5.0)
    assert 8.0 <= eps <= 12.0, eps
    v = pp.wave_speed(eps) * 1e-9
    assert 0.05 <= v <= 0.12, v
    assert not math.isnan(v)
