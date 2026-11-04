"""
Compare the GP drag prediction with Maxsurf Resistance (slender-body method) for the
sweep-optimal hull. Maxsurf numbers are in hull/maxsurf/maxsurf_slender_body.csv.

    python src/compare_maxsurf.py      # needs outputs/gp_model.joblib (run train_gp.py first)
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # repo root
L, LB, BT, MASS, S_L, S_WET = 1.80, 9.264, 1.90, 28.0, 0.398, 0.865
RHO, NU, G = 1000.0, 1.139e-6, 9.81

ms = pd.read_csv(HERE / "hull" / "maxsurf" / "maxsurf_slender_body.csv", comment="#")
m = joblib.load(HERE / "outputs" / "gp_model.joblib")
gp, sc, bounds = m["gp"], m["scaler"], m["bounds"]
V = np.linspace(0.6, 3.0, 49)
Fn = V / np.sqrt(G * L)
L_vol = L / (MASS / RHO / 2) ** (1 / 3)
X = np.column_stack([Fn, np.full_like(V, S_L), np.full_like(V, L_vol), np.full_like(V, BT)])
cr, sd = gp.predict(sc.transform(X), return_std=True)
cf = 1000 * 0.075 / (np.log10(V * L / NU) - 2) ** 2
q = 0.5 * RHO * V ** 2 * S_WET / 1000
R, band = (cr + cf) * q, 2 * sd * q

for v in [1.0, 1.5, 2.0, 2.5]:
    r_gp, r_ms = np.interp(v, V, R), np.interp(v, ms.speed_mps, ms.R_N)
    print(f"V = {v:.1f} m/s   GP {r_gp:5.2f} N   Maxsurf {r_ms:5.2f} N   diff {100 * (r_gp - r_ms) / r_ms:+5.1f}%")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.fill_between(V, R - band, R + band, color="tab:blue", alpha=0.15, label="GP ± 2σ")
ax.plot(V, R, color="tab:blue", lw=2, label="GP surrogate (Molland 1994 data)")
ax.plot(ms.speed_mps, ms.R_N, "o-", color="tab:red", ms=3, lw=1, label="Maxsurf slender body (1+k = 1.357)")
ax2 = ax.secondary_xaxis("top", functions=(lambda v: v / np.sqrt(G * L), lambda f: f * np.sqrt(G * L)))
ax2.set_xlabel("Fn")
ax.set(xlabel="Speed [m/s]", ylabel="Total calm-water drag, both hulls [N]", xlim=(0.6, 3.0), ylim=(0, None),
       title="Sweep-optimal hull (L 1.8 m, 28 kg): GP vs Maxsurf")
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(HERE / "docs" / "figures" / "gp_vs_maxsurf.png", dpi=140)
print("saved docs/figures/gp_vs_maxsurf.png")
