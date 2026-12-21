import numpy as np

E_tab = np.array([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0,
                  3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0])
mu_tab = np.array([1.738e-1, 1.436e-1, 1.282e-1, 1.097e-1, 9.783e-2, 8.915e-2, 8.236e-2,
                   7.227e-2, 6.495e-2, 5.807e-2, 5.288e-2, 4.557e-2, 3.701e-2, 3.217e-2,
                   2.908e-2, 2.697e-2, 2.432e-2, 2.278e-2, 2.096e-2, 2.030e-2])
muen_tab = np.array([3.649e-2, 2.897e-2, 2.868e-2, 2.969e-2, 3.024e-2, 3.033e-2, 3.015e-2,
                     2.940e-2, 2.843e-2, 2.716e-2, 2.595e-2, 2.395e-2, 2.120e-2, 1.951e-2,
                     1.840e-2, 1.763e-2, 1.669e-2, 1.617e-2, 1.559e-2, 1.539e-2])
lin = lambda x, xt, yt: np.exp(np.interp(np.log(x), np.log(xt), np.log(yt)))
mu_rho = lambda E: lin(E, E_tab, mu_tab)
muen_rho = lambda E: lin(E, E_tab, muen_tab)
MeV_J = 1.602176634e-13

def spectrum(E0, n=3000):
    E = np.linspace(0.1, E0, n)[:-1]
    w = (E0 - E) / E
    return E, w

def normalize(E, w, gy_min_1m):
    kerma_per_unit = np.trapezoid(w * E * MeV_J * muen_rho(E) * 1e3, E)
    return w * (gy_min_1m / 60.0) / kerma_per_unit

default_layers = [(0.08, 2.35), (0.30, 2.20)]

def column(L, layers=default_layers, earth_rho=1.8):
    rest = L - sum(e for e, _ in layers)
    return sum(e * 100 * r for e, r in layers) + rest * 100 * earth_rho

def primaries(E0, gy_min, L, source_height=0.3, threshold=1.0, X_extra=0.0):
    E, w = spectrum(E0)
    phi1 = normalize(E, w, gy_min)
    r = L + source_height
    X = column(L) + X_extra
    phi = phi1 / r**2 * np.exp(-mu_rho(E) * X)
    m = E >= threshold
    flux = np.trapezoid(phi[m], E[m])
    kerma = np.trapezoid(phi * E * MeV_J * muen_rho(E) * 1e3, E) * 3600
    return flux, kerma

print("=== A. \"Croque-monsieur\" transmission: linac on the roadway, detector below ===")
print("(primaries with energy >= 1 MeV, 10 x 10 cm pixel, detector efficiency 30 %)")
eff, pix = 0.30, 100.0
for E0, gy in [(6.0, 3.0), (6.0, 30.0), (9.0, 30.0)]:
    print(f"\nSource {E0:.0f} MV, {gy:.0f} Gy/min at 1 m")
    print(f"{'detector depth':>22}{'mass g/cm²':>13}{'primaries /cm²/s':>18}{'counts/s/pixel':>15}{'primary kerma':>17}")
    for L in [1.5, 2.0, 3.0, 4.0]:
        f, k = primaries(E0, gy, L)
        print(f"{L:>20.1f} m{column(L):>13.0f}{f:>18.2e}{f*pix*eff:>15.2e}{k*1e6:>13.1f} µGy/h")

print("\n=== B. Contrast and exposure time (6 MV, 3 Gy/min, detector at 3 m, 10 x 10 cm pixel) ===")
targets = {
    "Empty vault (1.0 m of air)": -1.0 * 100 * 1.8,
    "Intact coffin (0.4 m of air)": -0.4 * 100 * 1.8,
    "Masonry (0.5 m, +0.6 g/cm³)": +0.5 * 100 * 0.6,
    "Filled pit (0.5 m, -0.15 g/cm³)": -0.5 * 100 * 0.15,
}
f0, _ = primaries(6.0, 3.0, 3.0)
rate = f0 * pix * eff
print(f"{'target':<38}{'contrast':>10}" + "".join(f"{'S/P=' + str(sp):>13}" for sp in (1, 10, 30)))
for name, dX in targets.items():
    f1, _ = primaries(6.0, 3.0, 3.0, X_extra=dX)
    r = f1 / f0 - 1
    line = f"{name:<38}{r*100:>+9.1f}%"
    for sp in (1, 10, 30):
        P = 25 * (1 + sp) / r**2
        t = P / rate
        line += f"{(f'{t:.1f} s' if t < 120 else f'{t/60:.1f} min'):>13}"
    print(line)

print("\n=== C. Loi « puissance -> profondeur » ===")
for E in (1.0, 2.0, 6.0, 20.0):
    mu = mu_rho(E) * 1.8
    print(f"X-rays {E:>4.0f} MeV in earth (1.8): x10 intensity = +{np.log(10)/mu:.0f} cm of soil")
print("Ground-penetrating radar, wet clay (~36 dB/m round trip): x10 power = +27 cm (note v1.1)")

c = (0.00253, 0.2455, 1.288, -0.2555, 0.0209)
I_v = lambda p: c[0] * p ** (-(c[1] + c[2] * np.log10(p) + c[3] * np.log10(p)**2 + c[4] * np.log10(p)**3))
def muon_flux(X):
    p0 = max(np.sqrt((0.10566 + 2.2e-3 * X)**2 - 0.10566**2), 1.0)
    p = np.logspace(np.log10(p0), 4, 6000)
    return np.trapezoid(I_v(p), p) * 1e4
print("\nMuons (1 m² detector, 0.03 sr cone ~ 10° x 10°): time for 10,000 muons")
for name, X in [("3 m of earth", 540), ("10 m of earth", 1800), ("30 m of rock (Shenzhen)", 30*100*2.3),
                ("100 m of rock", 100*100*2.5)]:
    F = muon_flux(X)
    t = 1e4 / (F * 1.0 * 0.03)
    print(f"  {name:<26} flux {F:7.2f} m-2 s-1 sr-1 -> {t/3600:7.1f} h   (ratio to the surface: {F/muon_flux(0):.3f})")
