"""
Turn the transcribed Molland et al. (1994) tables into data/data.csv for train_gp.py.

Source : Molland, Wellicome & Couser (1994), Ship Science Report 71, Univ. of Southampton.
         Tables 1-10 (C_T x 10^3) and Table II (model particulars).
Models : 1.6 m round-bilge NPL-derived demi-hulls, tested in fresh water at 15 C.

Adds:
  Cf_x1000 : ITTC-1957 friction coefficient at the model's Reynolds number
  Cr_x1000 : residuary resistance  C_R = C_T - C_F   (better surrogate target than C_T,
             because it is nearly independent of hull size -> transfers to a 1 m boat)
  suspect  : True where a catamaran value is identical to the monohull value
             (gaps in the original report filled with monohull data)
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # repo root
RAW = HERE / "data" / "raw" / "molland1994_ct_raw.txt"

# Table II: Details of the Models (L = 1.6 m, C_B = 0.397, C_P = 0.693, C_M = 0.565, LCB = -6.4 %L)
PARTICULARS = {
    #       L/B   B/T  L/vol^(1/3)  wetted area A [m^2] per demi-hull
    "3b": (7.0, 2.0, 6.27, 0.434),
    "4a": (10.4, 1.5, 7.40, 0.348),
    "4b": (9.0, 2.0, 7.41, 0.338),
    "4c": (8.0, 2.5, 7.39, 0.340),
    "5a": (12.8, 1.5, 8.51, 0.282),
    "5b": (11.0, 2.0, 8.50, 0.276),
    "5c": (9.9, 2.5, 8.49, 0.277),
    "6a": (15.1, 1.5, 9.50, 0.240),
    "6b": (13.1, 2.0, 9.50, 0.233),
    "6c": (11.7, 2.5, 9.50, 0.234),
}
L_MODEL = 1.6          # m
NU = 1.139e-6          # m^2/s, fresh water 15 C
G = 9.81
CONFIGS = [None, 0.2, 0.3, 0.4, 0.5]   # None = monohull


def ittc57(fn, L):
    re = fn * np.sqrt(G * L) * L / NU
    return 0.075 / (np.log10(re) - 2) ** 2


def parse_raw():
    rows, model = [], None
    for line in RAW.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("MODEL"):
            model = line.split()[1]
            continue
        fn, *cts = map(float, line.split())
        mono = cts[0]
        for sl, ct in zip(CONFIGS, cts):
            rows.append({"model": model, "Fn": fn, "S_L": sl, "Ct_x1000": ct,
                         "suspect": sl is not None and ct == mono})
    return pd.DataFrame(rows)


def smoothness_check(df):
    """Flag points that jump away from both neighbours (likely transcription typos)."""
    issues = []
    for (m, sl), g in df.groupby(["model", df["S_L"].fillna(0)]):
        y = g.sort_values("Fn")["Ct_x1000"].to_numpy()
        fn = g.sort_values("Fn")["Fn"].to_numpy()
        for i in range(1, len(y) - 1):
            dev = y[i] - 0.5 * (y[i - 1] + y[i + 1])
            if abs(dev) > 1.5 and abs(dev) > 0.15 * y[i]:
                issues.append((m, sl or "mono", fn[i], y[i], round(dev, 3)))
    return issues


def main():
    df = parse_raw()
    p = pd.DataFrame(PARTICULARS, index=["L_B", "B_T", "L_vol", "A_m2"]).T
    df = df.join(p, on="model")
    df["Cf_x1000"] = 1000 * ittc57(df["Fn"], L_MODEL)
    df["Cr_x1000"] = df["Ct_x1000"] - df["Cf_x1000"]
    df["source"] = "Molland1994_SSR71"

    n_models = df["model"].nunique()
    print(f"Parsed {len(df)} points from {n_models} models "
          f"({df['S_L'].isna().sum()} monohull, {df['S_L'].notna().sum()} catamaran)")
    print(f"Suspect (copied-monohull) catamaran points: {df['suspect'].sum()}")
    print(df[df["suspect"]].groupby(["model", "S_L"])["Fn"].agg(["min", "max", "count"]))

    issues = smoothness_check(df)
    print(f"\nSmoothness check: {len(issues)} spiky points")
    for i in issues:
        print("  ", i)

    cols = ["source", "model", "L_B", "B_T", "L_vol", "S_L", "Fn",
            "Ct_x1000", "Cf_x1000", "Cr_x1000", "suspect"]
    df[cols].to_csv(HERE / "data" / "molland1994_all.csv", index=False, float_format="%.4f")
    cat = df[df["S_L"].notna() & ~df["suspect"]][cols[:-1]]
    cat.to_csv(HERE / "data" / "data.csv", index=False, float_format="%.4f")
    print(f"\nWrote molland1994_all.csv ({len(df)} rows, incl. monohull + suspect flag)")
    print(f"Wrote data.csv ({len(cat)} clean catamaran rows) -> training set")


if __name__ == "__main__":
    main()
