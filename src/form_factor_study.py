"""
Form-factor study: is the Delft 372 low-speed gap a viscous (form factor) problem?

The baseline GP learns C_R = C_T - C_F, so Molland's viscous excess k*C_F sits inside C_R and is
carried over unchanged to any other hull and Reynolds number. Here the GP instead learns the wave
part C_W = C_T - (1+beta k) C_F, with Molland's own 1+beta k per hull and spacing (Table III), and
the Delft prediction adds back (1 + k_D) C_F,Delft with three choices of k_D:

  A   baseline       C_T = C_R,GP + C_F                         (current model)
  B1  Molland k      k_D from a linear fit of Table III on L_vol, B_T, S_L
  B2  Delft's own k  k_D from Delft's own Fr 0.10-0.15 points (Prohaska-style, as a tank would);
                     those points are below the GP range, so the scored range Fr >= 0.2 stays unseen
  B3  CFD k          monohull 1+k from our 5b Fn 0.15 CFD (1.28) with no catamaran interference
                     (beta = 1): a lower bound on what Molland's beta adds

    python src/form_factor_study.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gp import INPUTS, make_gp, leave_one_curve_out, metrics

HERE = Path(__file__).resolve().parents[1]  # repo root
OUT = HERE / "outputs" / "form_factor"
OUT.mkdir(parents=True, exist_ok=True)
L, B, T, MASS, RHO, NU, G = 3.00, 0.24, 0.15, 87.07, 999.1, 1.139e-6, 9.81
K_CFD_MONO = 0.28            # 5b, Fn 0.15, C_T/C_F from interFoam (Molland Table III: 0.26)


def ittc57(fn, length):
    re = fn * np.sqrt(G * length) * length / NU
    return 1000 * 0.075 / (np.log10(re) - 2) ** 2


def main():
    df = pd.read_csv(HERE / "data" / "data.csv")
    ff = pd.read_csv(HERE / "data" / "raw" / "molland1994_tableIII_form_factors.csv", comment="#")
    cat = ff.dropna(subset=["S_L"])
    df = df.merge(cat[["model", "S_L", "one_plus_k"]], on=["model", "S_L"], how="left")
    assert df.one_plus_k.notna().all(), "missing form factor"
    df["Cw_x1000"] = df.Ct_x1000 - df.one_plus_k * df.Cf_x1000

    # linear fit of Molland's catamaran 1+beta k on the hull features, for B1
    A = np.c_[np.ones(len(cat)), cat[["L_vol", "B_T", "S_L"]].to_numpy(float)]
    coef, *_ = np.linalg.lstsq(A, cat.one_plus_k.to_numpy(float), rcond=None)

    groups = (df["model"] + "_" + df["S_L"].astype(str)).to_numpy()
    X_raw = df[INPUTS].to_numpy(float)
    sc = MinMaxScaler().fit(X_raw)
    X = sc.transform(X_raw)

    fits = {}
    for target in ("Cr_x1000", "Cw_x1000"):
        y = df[target].to_numpy(float)
        gp = make_gp(len(INPUTS), restarts=5).fit(X, y)
        mu, sd = leave_one_curve_out(X, y, groups, gp.kernel_)
        m = metrics(y, mu, sd)
        ct_err = 100 * np.abs(mu - y) / df.Ct_x1000          # same y offset, so C_T error = target error
        print(f"{target}: LOCO R2 {m['R2']:.3f}  RMSE {m['RMSE']:.3f}  mean |C_T err| {ct_err.mean():.1f}%  "
              f"inside 2sigma {m['within_2sigma_%']:.0f}%")
        fits[target] = gp

    # --- Delft 372 ------------------------------------------------------
    raw = pd.read_csv(HERE / "data" / "raw" / "delft372_broglia2014_fig5.csv", comment="#")
    d = raw.melt(id_vars="Fr", var_name="HL", value_name="Ct_x1000")
    d["S_L"] = d.HL.str.replace("HL_", "").astype(float)
    d["Fn"] = d.Fr
    d["L_vol"] = L / (MASS / RHO / 2) ** (1 / 3)
    d["B_T"] = B / T
    d["Cf_x1000"] = ittc57(d.Fn, L)
    k_low = (d[d.Fn <= 0.15].assign(r=lambda x: x.Ct_x1000 / x.Cf_x1000)
             .groupby("S_L").r.mean())
    k_B1 = coef[0] + coef[1] * d.L_vol + coef[2] * d.B_T + coef[3] * d.S_L
    print(f"\nDelft 1+k: B1 Molland-fit {k_B1.mean():.2f}, B2 own low-speed {k_low.mean():.2f} "
          f"({k_low.min():.2f}-{k_low.max():.2f}), B3 CFD monohull {1 + K_CFD_MONO:.2f}")

    Xd = sc.transform(d[INPUTS].to_numpy(float))
    cr, cr_sd = fits["Cr_x1000"].predict(Xd, return_std=True)
    cw, cw_sd = fits["Cw_x1000"].predict(Xd, return_std=True)
    variants = {
        "A baseline": (cr + d.Cf_x1000, cr_sd),
        "B1 Molland k": (cw + k_B1 * d.Cf_x1000, cw_sd),
        "B2 Delft low-speed k": (cw + d.S_L.map(k_low) * d.Cf_x1000, cw_sd),
        "B3 CFD k, beta=1": (cw + (1 + K_CFD_MONO) * d.Cf_x1000, cw_sd),
    }
    scored = (d.Fn >= 0.2 - 1e-9) & (d.S_L >= 0.2 - 1e-9)
    bands = [(0.2, 0.35, "Fr 0.20-0.35"), (0.4, 0.6, "Fr 0.40-0.60"), (0.65, 0.8, "Fr 0.65-0.80")]
    rows = []
    for name, (ct, sd) in variants.items():
        d[name] = ct
        e = 100 * (ct - d.Ct_x1000) / d.Ct_x1000
        r = {"variant": name, "all mean err %": e[scored].mean(), "all mean |err| %": e[scored].abs().mean()}
        for lo, hi, lab in bands:
            s = scored & (d.Fn >= lo - 1e-9) & (d.Fn <= hi + 1e-9)
            r[f"{lab} mean err %"] = e[s].mean()
        r["inside 2sigma %"] = 100 * (np.abs(ct - d.Ct_x1000)[scored] <= 2 * sd[scored]).mean()
        rows.append(r)
    res = pd.DataFrame(rows).set_index("variant")
    print("\nDelft 372 C_T error, S/L 0.2-0.3, Fr >= 0.2 (positive = over-predicts):")
    print(res.round(1).to_string())
    res.to_csv(OUT / "delft_form_factor_summary.csv", float_format="%.2f")
    d.to_csv(OUT / "delft_form_factor_points.csv", index=False, float_format="%.4f")

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (sl, g) in zip(axes, d[d.S_L >= 0.2 - 1e-9].groupby("S_L")):
        g = g.sort_values("Fn")
        ax.plot(g.Fn, g.Ct_x1000, "ko", ms=4, label="measured (Broglia 2014)")
        for name, c in zip(variants, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            ax.plot(g.Fn, g[name], "-", color=c, label=name)
        ax.axvspan(0.08, 0.2, color="gray", alpha=0.08)
        ax.set_title(f"S/L = {sl:.3f}"); ax.set_xlabel("Fn"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("C_T x 10^3"); axes[0].legend(fontsize=7)
    fig.suptitle("Delft 372: GP on C_R (A) vs GP on wave part C_W with different form factors (B)")
    fig.tight_layout(); fig.savefig(OUT / "delft_form_factor.png", dpi=130)
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
