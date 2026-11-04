"""
Leak-free validation of the GP surrogate: hyperparameters are re-fitted inside every fold,
so the held-out data never influences the model that predicts it.

    python src/validate_gp.py

Two schemes:
  leave-one-curve-out : hide one (hull, spacing) curve        -> 40 folds
  leave-one-hull-out  : hide all 4 spacings of one hull shape -> 10 folds (new-hull test)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from train_gp import INPUTS, OUTPUT, make_gp, metrics
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parents[1]   # repo root


def cv(df, groups):
    X_raw, y = df[INPUTS].to_numpy(float), df[OUTPUT].to_numpy(float)
    mu, sd = np.zeros_like(y), np.zeros_like(y)
    for g in np.unique(groups):
        test = groups == g
        scaler = MinMaxScaler().fit(X_raw[~test])          # scaler fitted on train only too
        gp = make_gp(len(INPUTS), restarts=3).fit(scaler.transform(X_raw[~test]), y[~test])
        mu[test], sd[test] = gp.predict(scaler.transform(X_raw[test]), return_std=True)
    return y, mu, sd


def main():
    df = pd.read_csv(HERE / "data" / "data.csv")
    rows = []
    for name, groups in [("leave-one-curve-out", (df["model"] + "_" + df["S_L"].astype(str)).to_numpy()),
                         ("leave-one-hull-out", df["model"].to_numpy())]:
        y, mu, sd = cv(df, groups)
        m = metrics(y, mu, sd)
        m["MAPE_%"] = 100 * np.mean(np.abs(mu - y) / y)
        rows.append({"scheme": name, **m})
        per = (pd.DataFrame({"g": df["model"], "e": np.abs(mu - y), "y": y})
                 .groupby("g").apply(lambda d: 100 * (d.e / d.y).mean(), include_groups=False))
        print(f"\n{name}: per-hull mean |error| %:\n" + per.round(1).to_string())
    out = pd.DataFrame(rows)
    print("\n" + out.round(3).to_string(index=False))
    out.to_csv(HERE / "outputs" / "validation_leakfree.csv", index=False)


if __name__ == "__main__":
    main()
