"""
Three-way check on the best_sweep catamaran (design hull): OpenFOAM vs GP vs Maxsurf.

    python cfd/three_way.py      -> cfd/figures/three_way_cat.png

CFD points: fixed and free (sinkage + trim) at 1.5 m/s. The shaded bar is the free CFD value
corrected by the 5b free-run bias against the tank (CFD 12-16 % low at Fn 0.4-0.8).
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root
CFD = HERE / "cfd"
FIG = CFD / "figures"
FIG.mkdir(exist_ok=True)
RHO, NU, G = 999.1, 1.139e-6, 9.81
hyd = pd.read_csv(CFD / "hull_cat" / "hydro_cat.csv", index_col=0).iloc[:, 0]
L, S, T, B, V = hyd["L"], hyd["S"], hyd["T"], hyd["B"], hyd["V"]   # S both hulls, V one demi-hull
S_L = 2 * abs(hyd["yG"]) / L

m = joblib.load(HERE / "outputs" / "gp_model.joblib")
u = np.linspace(0.6, 3.0, 121)
fn = u / np.sqrt(G * L)
feat = {"Fn": fn, "S_L": np.full_like(u, S_L), "L_vol": np.full_like(u, L / V ** (1 / 3)),
        "B_T": np.full_like(u, B / T)}
X = m["scaler"].transform(np.c_[[feat[k] for k in m["inputs"]]].T)
cr, sd = m["gp"].predict(X, return_std=True)
cf = 1000 * 0.075 / (np.log10(u * L / NU) - 2) ** 2
q = 0.5 * RHO * u ** 2 * S / 1000
R_gp, R_sd = (cr + cf) * q, sd * q
inr = np.all([(feat[k] >= lo - 1e-9) & (feat[k] <= hi + 1e-9) for k, (lo, hi) in m["bounds"].items()], 0)
print(f"S/L {S_L:.3f}, L/vol^1/3 {L / V ** (1/3):.2f}, B/T {B / T:.2f}; GP at 1.5 m/s "
      f"{np.interp(1.5, u, R_gp):.2f} N")

ms = pd.read_csv(HERE / "hull" / "maxsurf" / "maxsurf_slender_body.csv", comment="#")
fixed, free = 5.40, 6.44

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(u, R_gp, color="tab:blue", label="GP (Molland 1994 data)")
ax.fill_between(u, R_gp - 2 * R_sd, R_gp + 2 * R_sd, color="tab:blue", alpha=0.15, label="GP +/-2 sigma")
ax.plot(ms.speed_mps, ms.R_N, "--", color="tab:orange", label="Maxsurf slender body (1+k 1.357)")
ax.plot(1.5, fixed, "s", mfc="none", color="k", ms=7, label="OpenFOAM, fixed")
ax.plot(1.5, free, "s", color="k", ms=7, label="OpenFOAM, free sinkage + trim")
ax.errorbar(1.5, free / (1 - 0.14), yerr=[[free / (1 - 0.14) - free / 0.88], [free / 0.84 - free / (1 - 0.14)]],
            fmt="D", color="tab:green", ms=6, capsize=4, label="OpenFOAM free, corrected for 5b bias (12-16 %)")
lo = fn < 0.2
ax.axvspan(u[0], u[lo][-1] if lo.any() else u[0], color="gray", alpha=0.08)
ax.set(xlim=(0.6, 3.0), ylim=(0, None), xlabel="Speed (m/s)", ylabel="Total resistance, both hulls (N)",
       title=f"Design hull catamaran (L {L:.1f} m, S/L {S_L:.2f}): three-way check")
sec = ax.secondary_xaxis("top", functions=(lambda v: v / np.sqrt(G * L), lambda f: f * np.sqrt(G * L)))
sec.set_xlabel("Fn")
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "three_way_cat.png", dpi=150)
print("saved three_way_cat.png")
