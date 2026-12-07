"""C_T x1000 vs Froude number for the Molland 5b monohull: CFD runs against the tank curve."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# CFD results, C_T x1000 on the rebuilt hull's own wetted area
# (Fn, C_T x1000)
FIXED = [(0.3, 6.341), (0.4, 5.798), (0.5, 5.359), (0.8, 4.299)]   # Spalding, fixed attitude
FREE = [(0.3, 6.341), (0.4, 6.557), (0.5, 6.383), (0.8, 4.582)]    # free sinkage and trim (Fn 0.3 same as fixed: motion negligible)

df = pd.read_csv(os.path.join(HERE, "..", "data", "molland1994_all.csv"))
tank = df[(df["model"] == "5b") & (df["S_L"].isna())].sort_values("Fn")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(tank["Fn"], tank["Ct_x1000"], "k-o", ms=4, label="Tank (Molland et al. 1994)")

fx, fy = zip(*FIXED)
ax.plot(fx, fy, "s--", color="tab:blue", mfc="none", ms=8, label="CFD fixed attitude")
rx, ry = zip(*FREE)
ax.plot(rx, ry, "o-", color="tab:red", ms=7, label="CFD free sinkage + trim")

# ITTC-57 friction line over the tank's Fn range
fn = np.linspace(tank["Fn"].min(), tank["Fn"].max(), 100)
re = fn * np.sqrt(9.81 * 1.6) * 1.6 / 1.139e-6
cf = 1000 * 0.075 / (np.log10(re) - 2) ** 2
ax.plot(fn, cf, "-.", color="grey", lw=0.8, label="ITTC-57 C_F")

ax.set_xlabel("Froude number Fn")
ax.set_ylabel("C_T x 1000")
ax.set_title("Molland 5b monohull: CFD vs tank")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
out = os.path.join(HERE, "figures", "ct_vs_fn.png")
fig.savefig(out, dpi=130)
print("saved", out)
