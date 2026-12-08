"""
Multi-fidelity resistance curve for the best_sweep catamaran (design hull).

  low fidelity : GP trained on Molland 1994 (many hulls, not this one)        C_T,GP(Fn)
  high fidelity: OpenFOAM, free sinkage + trim, on this hull, at 4 speeds,
                 bias-corrected by the 5b tank comparison                     C_T,CFD(Fn)

  C_T,HF(Fn) = rho * C_T,GP(Fn) + delta(Fn),   delta ~ GP(0, s^2 RBF(Fn; l)) + known point noise

rho is chosen by maximising the marginal likelihood of delta (Kennedy & O'Hagan 2000, AR(1) form).
Work is in C_T so the correction is speed-independent in scale; plotted as resistance in N.

CFD bias vs the tank on 5b grows with speed: ~0 % at Fn 0.15 (CFD 1+k 1.28 vs Molland 1.26),
7.3 % at Fn 0.3 (fixed), 12.4 / 12.8 / 16.4 % at Fn 0.4 / 0.5 / 0.8 (free). Corrected value =
CFD / (1 - bias(Fn)), bias interpolated linearly; 1-sigma noise 4.5 % = bias spread + mesh U_V (3.8 %).
Fn 0.15 uses the fixed run (motions are negligible there: Fn 0.20 free and fixed differ by 0.7 %).

    python cfd/multi_fidelity.py   -> cfd/figures/multi_fidelity_cat.png, cfd/multi_fidelity_cat.csv
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import runpy
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

HERE = Path(__file__).resolve().parent          # cfd/
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
tw = runpy.run_path(str(HERE / "three_way.py"))          # GP curve, hull data, Maxsurf
u, R_gp, R_sd, L, S, RHO, G = (tw[k] for k in ("u", "R_gp", "R_sd", "L", "S", "RHO", "G"))
fn = u / np.sqrt(G * L)
q = 0.5 * RHO * u ** 2 * S
ct_gp, ct_gp_sd = 1e3 * R_gp / q, 1e3 * R_sd / q

NOISE = 0.045
BIAS_FN, BIAS = [0.15, 0.3, 0.4, 0.5, 0.8], [0.0, 0.073, 0.124, 0.128, 0.164]
cfd = pd.DataFrame({"U": [0.6303, 0.8405, 1.0506, 1.2607, 1.5, 2.1012, 2.9416],
                    "R_cfd_free": [0.771, 1.323, 2.308, 3.980, 6.444, 16.978, 24.90]})
cfd["Fn"] = cfd.U / np.sqrt(G * L)
cfd["bias"] = np.interp(cfd.Fn, BIAS_FN, BIAS)
cfd["R_hf"] = cfd.R_cfd_free / (1 - cfd.bias)
cfd["ct_hf"] = 1e3 * cfd.R_hf / (0.5 * RHO * cfd.U ** 2 * S)
cfd["ct_gp"] = np.interp(cfd.Fn, fn, ct_gp)
X = cfd[["Fn"]].to_numpy()
noise = (NOISE * cfd.ct_hf.to_numpy()) ** 2


def fit(rho, idx):
    k = ConstantKernel(0.5, (1e-3, 1e2)) * RBF(0.2, (0.08, 2.0))
    gp = GaussianProcessRegressor(k, alpha=noise[idx], normalize_y=False, n_restarts_optimizer=3,
                                  random_state=0)
    return gp.fit(X[idx], (cfd.ct_hf - rho * cfd.ct_gp).to_numpy()[idx])


def best(idx):
    rhos = np.linspace(0.5, 1.3, 81)
    lml = [fit(r, idx).log_marginal_likelihood_value_ for r in rhos]
    r = rhos[int(np.argmax(lml))]
    return r, fit(r, idx)


allidx = np.arange(len(cfd))
rho, gp = best(allidx)
d_mu, d_sd = gp.predict(fn[:, None], return_std=True)
ct_mf = rho * ct_gp + d_mu
ct_mf_sd = np.sqrt((rho * ct_gp_sd) ** 2 + d_sd ** 2)
print(f"rho = {rho:.2f}, delta kernel {gp.kernel_}")

# leave-one-speed-out: predict each CFD point from the other three
rows = []
for i in allidx:
    r_i, g_i = best(np.delete(allidx, i))
    mu, sd = g_i.predict(X[i:i + 1], return_std=True)
    ct = r_i * cfd.ct_gp[i] + mu[0]
    rows.append({"Fn": cfd.Fn[i], "HF": cfd.ct_hf[i], "GP only": cfd.ct_gp[i], "MF (held out)": ct,
                 "GP err %": 100 * (cfd.ct_gp[i] / cfd.ct_hf[i] - 1),
                 "MF err %": 100 * (ct / cfd.ct_hf[i] - 1)})
loo = pd.DataFrame(rows)
print("\nLeave-one-speed-out, C_T x10^3 (error vs bias-corrected CFD):")
print(loo.round(2).to_string(index=False))
print(f"mean |err|: GP only {loo['GP err %'].abs().mean():.1f} %, MF {loo['MF err %'].abs().mean():.1f} %")

R_mf, R_mf_sd = ct_mf * q / 1e3, ct_mf_sd * q / 1e3
pd.DataFrame({"U": u, "Fn": fn, "R_gp": R_gp, "R_mf": R_mf, "R_mf_2sd": 2 * R_mf_sd}).to_csv(
    HERE / "multi_fidelity_cat.csv", index=False, float_format="%.4f")
loo.to_csv(HERE / "multi_fidelity_loo.csv", index=False, float_format="%.3f")

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(u, R_gp, color="tab:blue", label="GP, Molland data only")
ax.fill_between(u, R_gp - 2 * R_sd, R_gp + 2 * R_sd, color="tab:blue", alpha=0.12)
ax.plot(u, R_mf, color="tab:red", label=f"multi-fidelity (rho = {rho:.2f} + delta)")
ax.fill_between(u, R_mf - 2 * R_mf_sd, R_mf + 2 * R_mf_sd, color="tab:red", alpha=0.15,
                label="multi-fidelity +/-2 sigma")
ax.plot(cfd.U, cfd.R_cfd_free, "ks", mfc="none", label="OpenFOAM free (raw)")
ax.errorbar(cfd.U, cfd.R_hf, yerr=2 * NOISE * cfd.R_hf, fmt="ks", ms=6, capsize=3,
            label="OpenFOAM free, bias-corrected (+/-2 sigma)")
ax.set(xlim=(0.6, 3.0), ylim=(0, None), xlabel="Speed (m/s)", ylabel="Total resistance, both hulls (N)",
       title="Design hull catamaran: GP corrected with 7 CFD points")
sec = ax.secondary_xaxis("top", functions=(lambda v: v / np.sqrt(G * L), lambda f: f * np.sqrt(G * L)))
sec.set_xlabel("Fn")
ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "multi_fidelity_cat.png", dpi=150)
print("saved multi_fidelity_cat.png")
