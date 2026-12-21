import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpr_lab import resolution as r

def test_bench_wavelength_and_fresnel():
    assert abs(r.wavelength_m() - 0.2346) < 5e-4
    assert abs(r.fresnel_radius_m(0.95) - 0.339) < 1e-3
    assert r.SPACING_M - r.LENGTH_M < r.wavelength_m() / 2

def test_picked_times_do_not_carry_the_gap():
    for spacing in (0.83, 0.20, 0.05):
        assert r.picked_times_gap_nats(spacing) < 0.1

def test_waveform_carries_the_gap_at_clutter_level():
    energy, parameters, signature = r.waveform_gap(
        trace_spacing_m=0.1, time_step_ns=0.2, step_m=0.02)
    assert energy > 0.0
    assert abs(parameters[1] - (r.SPACING_M + r.LENGTH_M)) < 0.1
    mean, extreme = r.relative_clutter()
    assert 0.1 < signature < 0.5
    assert mean < signature < 4 * extreme
