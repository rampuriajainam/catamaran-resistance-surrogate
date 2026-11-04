"""
External validation: predict the Delft 372 catamaran (Broglia et al. 2014, a different lab and
hull from Molland 1994) with the trained GP and compare against the measured C_T.

    python src/external_delft372.py

Same conventions as training: C_R = C_T - C_F(ITTC-57) at the model's own length, 15 C fresh water.
GP features: Fn, S/L (centreline spacing / L), L / vol^(1/3) per demi-hull, B/T.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # repo root
L, B, T, MASS, RHO, NU, G = 3.00, 0.24, 0.15, 87.07, 999.1, 1.139e-6, 9.81


def ittc57(fr):
    re = fr * np.sqrt(G * L) * L / NU
    return 1000 * 0.075 / (np.log10(re) - 2) ** 2


def main():
    raw = pd.read_csv(HERE / "data" / "raw" / "delft372_broglia2014_fig5.csv", comment="#")
    df = raw.melt(id_vars="Fr", var_name="HL", value_name="Ct_x1000")
    df["S_L"] = df["HL"].str.replace("HL_", "").astype(float)
    vol = MASS / RHO / 2
    df["Fn"] = df["Fr"]
    df["L_vol"] = L / vol ** (1 / 3)
    df["B_T"] = B / T
    df["Cf_x1000"] = ittc57(df["Fn"])
    df["Cr_meas"] = df["Ct_x1000"] - df["Cf_x1000"]

    m = joblib.load(HERE / "outputs" / "gp_model.joblib")
    gp, sc, bounds = m["gp"], m["scaler"], m["bounds"]
    X = df[m["inputs"]].to_numpy(float)
    df["Cr_pred"], df["Cr_std"] = gp.predict(sc.transform(X), return_std=True)
    df["Ct_pred"] = df["Cr_pred"] + df["Cf_x1000"]
    df["err_Ct_%"] = 100 * (df["Ct_pred"] - df["Ct_x1000"]) / df["Ct_x1000"]
    df["inside_2sigma"] = np.abs(df["Cr_pred"] - df["Cr_meas"]) <= 2 * df["Cr_std"]
    df["in_range"] = np.all([(df[k] >= lo - 1e-9) & (df[k] <= hi + 1e-9)
                             for k, (lo, hi) in bounds.items()], axis=0)

    print(f"Delft 372 features: L/vol^(1/3) = {df.L_vol.iloc[0]:.2f}, B/T = {df.B_T.iloc[0]:.2f}, "
          f"S/L = 0.167-0.300  (GP range: " +
          ", ".join(f"{k} {lo:.2f}-{hi:.2f}" for k, (lo, hi) in bounds.items()) + ")")
    r = df[df.in_range]
    print(f"\nIn-range points: {len(r)} of {len(df)}  (out of range: Fr < 0.2 or S/L = 0.167)")

    def summary(d, label):
        e = d["err_Ct_%"]
        print(f"  {label:26s} n={len(d):3d}  mean err {e.mean():+6.1f}%  mean |err| {e.abs().mean():5.1f}%  "
              f"max |err| {e.abs().max():5.1f}%  inside 2sigma {100 * d.inside_2sigma.mean():4.0f}%")

    print("\nC_T prediction error (positive = GP over-predicts):")
    summary(r, "all in-range")
    for lo, hi, name in [(0.2, 0.35, "low speed  Fr 0.20-0.35"), (0.4, 0.6, "hump       Fr 0.40-0.60"),
                         (0.65, 0.8, "high speed Fr 0.65-0.80")]:
        summary(r[(r.Fn >= lo - 1e-9) & (r.Fn <= hi + 1e-9)], name)
    print("\nBy hull spacing (in-range Fr only):")
    for sl, d in df[df.Fn >= 0.2 - 1e-9].groupby("S_L"):
        summary(d, f"S/L = {sl:.3f}" + ("  (extrapolation)" if sl < 0.2 else ""))
    print("\nMean C_R offset (pred - meas, x10^3) at Fr 0.20-0.35:",
          f"{(r[r.Fn <= 0.35].Cr_pred - r[r.Fn <= 0.35].Cr_meas).mean():+.2f}")

    out = HERE / "outputs" / "external"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "delft372_comparison.csv", index=False, float_format="%.4f")

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
    for ax, (sl, d) in zip(axes, df.groupby("S_L")):
        d = d.sort_values("Fn")
        ax.plot(d.Fn, d.Ct_x1000, "ko", ms=4, label="measured (Broglia 2014)")
        ax.plot(d.Fn, d.Ct_pred, "-", color="tab:blue", label="GP prediction")
        ax.fill_between(d.Fn, d.Ct_pred - 2 * d.Cr_std, d.Ct_pred + 2 * d.Cr_std,
                        color="tab:blue", alpha=0.15, label="GP +/-2 sigma")
        ax.plot(d.Fn, d.Cf_x1000, ":", color="gray", label="ITTC friction C_F")
        ax.axvspan(0.08, 0.2, color="gray", alpha=0.08)
        ax.set_title(f"S/L = {sl:.3f}" + (" (outside GP range)" if sl < 0.2 else ""))
        ax.set_xlabel("Fn"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("C_T x 10^3"); axes[0].legend(fontsize=7)
    fig.suptitle("External test: Delft 372 catamaran (CNR-INSEAN, 3 m model) vs GP trained on Molland 1994")
    fig.tight_layout(); fig.savefig(out / "delft372_vs_gp.png", dpi=130)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
