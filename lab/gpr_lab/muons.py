import math

MUON_MASS_GEV = 0.10566
MAX_ENERGY_GEV = 1e4

STANDARD_ROCK_RANGE = [
    (0.010, 0.8400), (0.020, 2.854), (0.030, 5.687), (0.050, 13.05), (0.070, 21.92),
    (0.100, 36.95), (0.140, 58.78), (0.200, 93.31), (0.300, 152.3), (0.400, 211.4),
    (0.500, 270.0), (0.700, 385.2), (1.0, 553.4), (1.4, 771.2), (2.0, 1088.0),
    (3.0, 1599.0), (5.0, 2581.0), (7.0, 3531.0), (10.0, 4920.0), (14.0, 6724.0),
    (20.0, 9360.0), (30.0, 13620.0), (50.0, 21800.0), (70.0, 29630.0),
    (100.0, 40840.0), (140.0, 54950.0), (200.0, 74590.0), (300.0, 104100.0),
    (400.0, 130200.0), (500.0, 153800.0), (700.0, 194800.0), (1000.0, 245300.0),
    (1400.0, 299100.0), (2000.0, 361700.0), (3000.0, 438500.0), (4000.0, 495900.0),
    (5000.0, 541600.0), (7000.0, 612000.0), (10000.0, 688100.0),
]

BESS_TEV = [
    (0.599, 25.9), (1.01, 21.6), (1.46, 17.39), (1.97, 13.69), (2.46, 10.93),
    (3.08, 8.31), (3.85, 6.07), (4.47, 4.85), (5.18, 3.77),
]

CAPRICE94_GROUND = [
    (0.30, 0.53, 1.45e-3, 0.04e-3, 1.76e-3, 0.05e-3),
    (0.53, 0.75, 1.36e-3, 0.03e-3, 1.64e-3, 0.03e-3),
    (0.75, 0.97, 1.23e-3, 0.02e-3, 1.53e-3, 0.03e-3),
    (0.97, 1.23, 1.13e-3, 0.02e-3, 1.31e-3, 0.02e-3),
    (1.23, 1.55, 9.42e-4, 0.17e-4, 1.12e-3, 0.02e-3),
    (1.55, 2.00, 7.56e-4, 0.13e-4, 9.36e-4, 0.16e-4),
]

MIN_VALIDATED_MOMENTUM_GEV = 0.576

def guan_spectrum(energy_gev):
    e = energy_gev
    return 0.14 * (e * (1.0 + 3.64 / e)) ** -2.7 * (
        1.0 / (1.0 + 1.1 * e / 115.0) + 0.054 / (1.0 + 1.1 * e / 850.0))

def momentum_energy(momentum_gev):
    return math.sqrt(momentum_gev ** 2 + MUON_MASS_GEV ** 2)

def momentum_differential_flux(momentum_gev):
    energy = momentum_energy(momentum_gev)
    return guan_spectrum(energy) * momentum_gev / energy

def reyna_spectrum(momentum_gev):
    c = (0.00253, 0.2455, 1.288, -0.2555, 0.0209)
    l = math.log10(momentum_gev)
    return c[0] * momentum_gev ** -(c[1] + c[2] * l + c[3] * l * l + c[4] * l ** 3)

def min_kinetic_energy_gev(mass_g_per_cm2):
    if mass_g_per_cm2 <= 0.0:
        return 0.0
    table = STANDARD_ROCK_RANGE
    if mass_g_per_cm2 <= table[0][1]:
        return table[0][0] * mass_g_per_cm2 / table[0][1]
    for (t0, r0), (t1, r1) in zip(table, table[1:]):
        if mass_g_per_cm2 <= r1:
            slope = math.log(r1 / r0) / math.log(t1 / t0)
            return t0 * (mass_g_per_cm2 / r0) ** (1.0 / slope)
    return math.inf

def log_integral(f, a, b, points):
    la, lb = math.log(a), math.log(b)
    step = (lb - la) / (points - 1)
    total = 0.0
    for i in range(points):
        x = math.exp(la + i * step)
        weight = 0.5 if i in (0, points - 1) else 1.0
        total += weight * f(x) * x
    return total * step

def flux_beyond(mass_g_per_cm2, points=20000):
    if not mass_g_per_cm2 >= 0.0:
        raise ValueError(f"areal mass {mass_g_per_cm2}: finite and >= 0 expected")
    energy = MUON_MASS_GEV + min_kinetic_energy_gev(mass_g_per_cm2)
    if energy >= MAX_ENERGY_GEV:
        return 0.0
    return log_integral(guan_spectrum, energy, MAX_ENERGY_GEV, points) * 1e4

def out_of_domain_share(mass_g_per_cm2, points=20000):
    energy = MUON_MASS_GEV + min_kinetic_energy_gev(mass_g_per_cm2)
    floor = momentum_energy(MIN_VALIDATED_MOMENTUM_GEV)
    if energy >= floor:
        return 0.0
    extrapolated = log_integral(guan_spectrum, energy, floor, points) * 1e4
    return extrapolated / flux_beyond(mass_g_per_cm2, points)

def ratios_to_caprice94(points=2000):
    ratios = []
    for low, high, minus, _, plus, _ in CAPRICE94_GROUND:
        step = (high - low) / points
        model = sum(momentum_differential_flux(low + (k + 0.5) * step)
                    for k in range(points)) * step / (high - low)
        ratios.append((low, high, model / (minus + plus)))
    return ratios

def caprice94_over_bess():
    ratios = {(low, high): r for low, high, r in ratios_to_caprice94()}
    output = []
    for momentum, flux in BESS_TEV:
        cell = next((k for k in ratios if k[0] <= momentum < k[1]), None)
        if cell is None:
            continue
        bess = flux / (momentum_differential_flux(momentum) * 1e4)
        output.append((momentum, (1.0 / ratios[cell]) / bess))
    return output
