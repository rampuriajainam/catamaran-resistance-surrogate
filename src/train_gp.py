"""
Gaussian Process surrogate for catamaran residuary resistance.

Data    : data/data.csv, built by build_dataset.py from Molland et al. (1994), Ship Science Report 71
Inputs  : Fn, S_L (hull spacing / L), L_vol (L / displacement^(1/3)), B_T (beam / draught)
Output  : Cr_x1000 = (C_T - C_F,ITTC57) x 10^3   -> size-independent, transfers to a 1 m hull

Usage:
    python src/build_dataset.py     # once, creates data/data.csv
    python src/train_gp.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parents[1]   # repo root
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

INPUTS = ["Fn", "S_L", "L_vol", "B_T"]
OUTPUT = "Cr_x1000"
GROUP = ["model", "S_L"]          # one resistance curve = one (hull, spacing) pair


def make_gp(d, restarts=10):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 1e0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=restarts, random_state=0)


def leave_one_curve_out(X, y, groups, fitted_kernel):
    """Hold out a whole (hull, spacing) curve, predict it from the others.
    Hyperparameters fixed at the full-data optimum."""
    mu, sd = np.zeros_like(y), np.zeros_like(y)
    for g in np.unique(groups):
        test = groups == g
        gp = GaussianProcessRegressor(kernel=fitted_kernel, normalize_y=True, optimizer=None)
        gp.fit(X[~test], y[~test])
        mu[test], sd[test] = gp.predict(X[test], return_std=True)
    return mu, sd


def metrics(y, mu, sd):
    err = mu - y
    return {"R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE": np.mean(np.abs(err)),
            "within_2sigma_%": 100 * np.mean(np.abs(err) <= 2 * sd)}


def main():
    df = pd.read_csv(HERE / "data" / "data.csv")
    print(f"Loaded {len(df)} points, {df.groupby(GROUP).ngroups} curves, "
          f"{df['model'].nunique()} hulls")
    X_raw, y = df[INPUTS].to_numpy(float), df[OUTPUT].to_numpy(float)
    groups = (df["model"] + "_" + df["S_L"].astype(str)).to_numpy()
    scaler = MinMaxScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    gp = make_gp(len(INPUTS)).fit(X, y)
    print("\nLearned kernel:", gp.kernel_)
    ls = gp.kernel_.k1.k2.length_scale
    print("\nInput relevance (smaller length scale = output more sensitive):")
    for name, l in sorted(zip(INPUTS, ls), key=lambda t: t[1]):
        print(f"  {name:6s} length scale = {l:.3f}")

    # --- validation -------------------------------------------------------
    mu, sd = leave_one_curve_out(X, y, groups, gp.kernel_)
    m = metrics(y, mu, sd)
    print("\nLeave-one-curve-out (each curve predicted without ever seeing it):")
    print("  " + "   ".join(f"{k} = {v:.3f}" for k, v in m.items()))
    df["Cr_pred"], df["Cr_std"] = mu, sd
    per_curve = (df.assign(abs_err=np.abs(mu - y))
                   .groupby(GROUP)["abs_err"].mean().sort_values(ascending=False))
    print("\nWorst-predicted curves (mean |error| in Cr x1000):")
    print(per_curve.head(5).round(3).to_string())
    df.to_csv(OUT / "loco_predictions.csv", index=False, float_format="%.4f")

    # --- parity plot ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.errorbar(y, mu, yerr=2 * sd, fmt="o", ms=3, capsize=0, alpha=0.4, elinewidth=0.6)
    lim = [min(y.min(), mu.min()) - 0.3, max(y.max(), mu.max()) + 0.3]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlim=lim, ylim=lim, xlabel="Measured Cr x1000",
           ylabel="Predicted Cr x1000 (curve held out)",
           title=f"Leave-one-curve-out, R2 = {m['R2']:.3f}")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "parity_loco.png", dpi=150)

    # --- held-out curves vs measurements, one panel per hull --------------
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
    for ax, mdl in zip(axes.flat, models):
        for sl, g in df[df["model"] == mdl].groupby("S_L"):
            g = g.sort_values("Fn")
            pts = ax.plot(g["Fn"], g[OUTPUT], "o", ms=3, label=f"S/L={sl}")[0]
            ax.plot(g["Fn"], g["Cr_pred"], "-", color=pts.get_color(), lw=1.2)
            ax.fill_between(g["Fn"], g["Cr_pred"] - 2 * g["Cr_std"],
                            g["Cr_pred"] + 2 * g["Cr_std"], color=pts.get_color(), alpha=0.12)
        p = df[df["model"] == mdl].iloc[0]
        ax.set_title(f"{mdl}: L/vol={p.L_vol}, B/T={p.B_T}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[1]: ax.set_xlabel("Fn")
    for ax in axes[:, 0]: ax.set_ylabel("Cr x1000")
    fig.suptitle("Dots = measured (Molland 1994); lines = GP prediction with that curve held out")
    fig.tight_layout(); fig.savefig(OUT / "curves_loco.png", dpi=130)

    # --- where to add data next (max predictive uncertainty) --------------
    cand = qmc.LatinHypercube(d=len(INPUTS), seed=1).random(5000)
    _, s = gp.predict(cand, return_std=True)
    best = np.argsort(s)[::-1][:5]
    sugg = pd.DataFrame(scaler.inverse_transform(cand[best]), columns=INPUTS)
    sugg["pred_std"] = s[best]
    print("\nSuggested next CFD cases (highest GP uncertainty inside the data range):")
    print(sugg.round(3).to_string(index=False))
    sugg.to_csv(OUT / "next_cfd_cases.csv", index=False)

    joblib.dump({"gp": gp, "scaler": scaler, "inputs": INPUTS, "output": OUTPUT,
                 "bounds": dict(zip(INPUTS, zip(X_raw.min(0), X_raw.max(0))))},
                OUT / "gp_model.joblib")
    print(f"\nSaved plots, predictions, suggestions and model to {OUT}")


if __name__ == "__main__":
    main()
