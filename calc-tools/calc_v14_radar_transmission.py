import numpy as np
soils = {"Wet sand": (20, 3.7), "Urban fill / silt": (12, 19), "Wet clay": (20, 36), "Clay + salts": (25, 97)}
print(f"{'soil':<24}{'one way (dB/m)':>15}{'transmission 3 m':>18}{'transmission 4 m':>18}{'reflection pit at 2 m':>23}")
for name, (er, a_rt) in soils.items():
    a1 = a_rt / 2
    tr = lambda L: a1 * L + 20 * np.log10(L / 0.3)
    rf = a1 * 4 + 20 * np.log10(4 / 0.3) + 23
    ok = lambda x: f"{x:5.0f} dB {'OK' if x <= 100 else 'NO'}"
    print(f"{name:<24}{a1:>15.1f}{ok(tr(3)):>18}{ok(tr(4)):>18}{ok(rf):>23}")

print("\nTravel time anomalies (direct, through the target):")
c = 0.3
for soil_name, er in [("soil er=9", 9), ("clay er=20", 20)]:
    n0 = np.sqrt(er)
    for target, e_c, th in [("filled pit er+3", er + 3, 0.5), ("empty coffin (air)", 1, 0.4), ("vault (air)", 1, 1.0)]:
        dt = th * (np.sqrt(e_c) - n0) / c
        print(f"  {soil_name:<14}{target:<22}{th:.1f} m crossed -> {dt:+.2f} ns")
lam = (c / np.sqrt(20)) / 0.4
print(f"\nFresnel zone halfway along a 3 m path (clay, 400 MHz): radius ~ {np.sqrt(lam*3/4):.2f} m")
