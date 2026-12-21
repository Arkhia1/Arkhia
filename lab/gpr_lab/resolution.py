import math

import numpy as np

FILL_PERMITTIVITY = 10.206
FILL_CONDUCTIVITY = 1.6701e-3
SPEED_M_PER_NS = 0.29979 / math.sqrt(FILL_PERMITTIVITY)
FREQUENCY_HZ = 400e6
PICK_GAP_NS = 0.2
OBJECT_PRICE_NATS = 4.7

LENGTH_M = 1.5
SPACING_M = 1.6
TOP_M = 0.95
CENTER_M = 10.0

VACUUM_IMPEDANCE = 376.73

FILL_PERMITTIVITY_LOW = 8.451
FILL_PERMITTIVITY_HIGH = 12.126

def wavelength_m(frequency_hz=FREQUENCY_HZ):
    return SPEED_M_PER_NS * 1e9 / frequency_hz

def fresnel_radius_m(depth_m, frequency_hz=FREQUENCY_HZ):
    lam = wavelength_m(frequency_hz)
    return math.sqrt(lam * depth_m / 2.0 + lam * lam / 16.0)

def attenuation_np_per_m():
    return 0.5 * FILL_CONDUCTIVITY * VACUUM_IMPEDANCE / math.sqrt(FILL_PERMITTIVITY)

def top_coefficient():
    return coefficient(FILL_PERMITTIVITY, 1.0)

def coefficient(permittivity_1, permittivity_2):
    n1, n2 = math.sqrt(permittivity_1), math.sqrt(permittivity_2)
    return (n1 - n2) / (n1 + n2)

def relative_clutter():
    top = top_coefficient()
    return (abs(coefficient(FILL_PERMITTIVITY, FILL_PERMITTIVITY_HIGH)) / top,
            abs(coefficient(FILL_PERMITTIVITY_LOW, FILL_PERMITTIVITY_HIGH)) / top)

def tops(count):
    if count == 2:
        half = 0.5 * SPACING_M
        return [(CENTER_M - half - LENGTH_M / 2, CENTER_M - half + LENGTH_M / 2),
                (CENTER_M + half - LENGTH_M / 2, CENTER_M + half + LENGTH_M / 2)]
    width = SPACING_M + LENGTH_M
    return [(CENTER_M - width / 2, CENTER_M + width / 2)]

def picked_times_ns(segments, depth_m, positions_m):
    shortest = np.full(len(positions_m), np.inf)
    for start, end in segments:
        lateral = np.clip(positions_m, start, end) - positions_m
        shortest = np.minimum(shortest, np.hypot(lateral, depth_m))
    return 2.0 * shortest / SPEED_M_PER_NS

def ricker(t_ns, frequency_hz=FREQUENCY_HZ):
    a = (math.pi * frequency_hz * 1e-9 * t_ns) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)

def traces(segments, depth_m, positions_m, times_ns, step_m=0.01):
    alpha = attenuation_np_per_m()
    r_top = top_coefficient()
    data = np.zeros((len(positions_m), len(times_ns)))
    for start, end in segments:
        n = max(1, int(round((end - start) / step_m)))
        xi = start + (np.arange(n) + 0.5) * (end - start) / n
        dxi = (end - start) / n
        r = np.hypot(xi[None, :] - positions_m[:, None], depth_m)
        weight = r_top * (depth_m / r) * np.exp(-2.0 * alpha * r) / np.sqrt(r) * dxi
        delay = 2.0 * r / SPEED_M_PER_NS
        data += np.einsum(
            "xe,xet->xt", weight, ricker(times_ns[None, None, :] - delay[:, :, None]))
    return data

def fit_single_top(cost, start):
    best = list(start)
    value = cost(*best)
    for step in (0.2, 0.05, 0.01, 0.002):
        improved = True
        while improved:
            improved = False
            for rank in range(3):
                for sign in (-1.0, 1.0):
                    trial = list(best)
                    trial[rank] += sign * step * (0.5 if rank == 2 else 1.0)
                    if trial[1] <= 0.0 or trial[2] <= 0.0:
                        continue
                    v = cost(*trial)
                    if v < value:
                        value, best, improved = v, trial, True
    return value, best

def single_top(center, length, depth):
    return [(center - length / 2, center + length / 2)], depth

def picked_times_gap_nats(trace_spacing_m, pick_gap_ns=PICK_GAP_NS):
    x = np.arange(CENTER_M - 5.0, CENTER_M + 5.0, trace_spacing_m)
    true_times = picked_times_ns(tops(2), TOP_M, x)

    def cost(c, l, z):
        segments, depth = single_top(c, l, z)
        return float(np.sum((true_times - picked_times_ns(segments, depth, x)) ** 2))

    total, _ = fit_single_top(cost, (CENTER_M, SPACING_M + LENGTH_M, TOP_M))
    return total / (2.0 * pick_gap_ns ** 2)

def waveform_gap(trace_spacing_m=0.05, time_step_ns=0.1, step_m=0.01):
    x = np.arange(CENTER_M - 3.0, CENTER_M + 3.0 + 1e-9, trace_spacing_m)
    t = np.arange(15.0, 40.0, time_step_ns)
    true_traces = traces(tops(2), TOP_M, x, t, step_m)
    peak = float(np.max(np.abs(true_traces)))

    def cost(c, l, z):
        segments, depth = single_top(c, l, z)
        return float(np.sum((true_traces - traces(segments, depth, x, t, step_m)) ** 2))

    total, parameters = fit_single_top(cost, (CENTER_M, SPACING_M + LENGTH_M, TOP_M))
    segments, depth = single_top(*parameters)
    signature = float(np.max(np.abs(true_traces - traces(segments, depth, x, t, step_m)))) / peak
    return total / peak ** 2, parameters, signature

def separation_snr(relative_energy, threshold_nats=OBJECT_PRICE_NATS):
    return math.sqrt(2.0 * threshold_nats / relative_energy)

def main():
    lam = wavelength_m()
    print("Two graves 1.6 m apart: theoretical limits, bench fill at 400 MHz")
    print(f"  speed {SPEED_M_PER_NS:.4f} m/ns, wavelength {lam:.3f} m")
    print(f"  earth gap between the graves {SPACING_M - LENGTH_M:.2f} m")
    print(f"  Fresnel radius at the top ({TOP_M} m) {fresnel_radius_m(TOP_M):.3f} m")
    print(f"  Rayleigh lambda/4 {lam / 4:.3f} m, lambda/2 {lam / 2:.3f} m")
    print(f"  attenuation {attenuation_np_per_m():.3f} Np/m")
    for f in (400e6, 900e6):
        print(f"  at {f / 1e6:.0f} MHz: lambda {wavelength_m(f):.3f} m, "
              f"Fresnel {fresnel_radius_m(TOP_M, f):.3f} m")
    print()
    print("Picked times (std dev 0.2 ns): price of the single top, in nats")
    for e in (0.83, 0.40, 0.20, 0.05):
        print(f"  one trace every {e:.2f} m: {picked_times_gap_nats(e):.4f}")
    print()
    energy, parameters, signature = waveform_gap()
    print("Full waveform, one trace every 5 cm, 0.1 ns")
    print(f"  best single top: center {parameters[0]:.3f} m, length "
          f"{parameters[1]:.3f} m, top {parameters[2]:.3f} m")
    print(f"  relative residual energy {energy:.4g}")
    print(f"  gap signature: {signature:.0%} of the echo peak")
    mean, extreme = relative_clutter()
    print(f"  echo of a fill porosity jump: {mean:.0%} (mean to +30 %) to "
          f"{extreme:.0%} (-30 % to +30 %) of that of a grave")
    for snr in (3, 10, 30, 100):
        print(f"  peak/noise {snr:>3}: {energy * snr ** 2 / 2:.2f} nats")
    print(f"  peak/noise to pay {OBJECT_PRICE_NATS} nats: "
          f"{separation_snr(energy):.1f}")

if __name__ == "__main__":
    main()
