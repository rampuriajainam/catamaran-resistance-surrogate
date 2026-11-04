"""
Kernel comparison for the GP surrogate, judged on the honest new-hull test.

    python src/compare_kernels.py

Every variant is scored with leak-free leave-one-hull-out CV (10 folds: hide all 4 spacings
of one hull, refit scaler + hyperparameters on the other 9 hulls, predict the hidden one).

Scores
  R2, RMSE, MAPE_%     : accuracy of the mean prediction
  within_2sigma_%      : how often the truth falls inside +/-2 sigma (ideal ~95%)
  NLPD                 : mean negative log predictive density -> rewards being accurate AND
                         honest about uncertainty (lower is better)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic, WhiteKernel
from sklearn.preprocessing import MinMaxScaler

from train_gp import INPUTS, OUTPUT

HERE = Path(__file__).resolve().parents[1]   # repo root
D = len(INPUTS)
LS = dict(length_scale_bounds=(1e-2, 1e2))


def C():
    return ConstantKernel(1.0, (1e-3, 1e3))


def noise():
    return WhiteKernel(1e-2, (1e-6, 1e0))


VARIANTS = {
    "Matern2.5 + ARD + noise (current)": lambda: C() * Matern(np.ones(D), nu=2.5, **LS) + noise(),
    "Matern1.5 + ARD + noise":           lambda: C() * Matern(np.ones(D), nu=1.5, **LS) + noise(),
    "RBF + ARD + noise":                 lambda: C() * RBF(np.ones(D), **LS) + noise(),
    "Matern2.5 + one length scale + noise": lambda: C() * Matern(1.0, nu=2.5, **LS) + noise(),
    "RationalQuadratic + noise":         lambda: C() * RationalQuadratic(1.0, 1.0, **LS) + noise(),
    "Matern2.5 + ARD, NO noise":         lambda: C() * Matern(np.ones(D), nu=2.5, **LS),
}


def loho(df, make_kernel):
    X_raw, y = df[INPUTS].to_numpy(float), df[OUTPUT].to_numpy(float)
    groups = df["model"].to_numpy()
    mu, sd = np.zeros_like(y), np.zeros_like(y)
    for g in np.unique(groups):
        test = groups == g
        sc = MinMaxScaler().fit(X_raw[~test])
        gp = GaussianProcessRegressor(kernel=make_kernel(), normalize_y=True, alpha=1e-8,
                                      n_restarts_optimizer=3, random_state=0)
        gp.fit(sc.transform(X_raw[~test]), y[~test])
        mu[test], sd[test] = gp.predict(sc.transform(X_raw[test]), return_std=True)
    return y, mu, np.maximum(sd, 1e-9)


def score(y, mu, sd):
    e = mu - y
    return {"R2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE_%": 100 * np.mean(np.abs(e) / y),
            "within_2sigma_%": 100 * np.mean(np.abs(e) <= 2 * sd),
            "NLPD": -np.mean(norm.logpdf(y, mu, sd))}


def main():
    df = pd.read_csv(HERE / "data" / "data.csv")
    rows = []
    for name, mk in VARIANTS.items():
        y, mu, sd = loho(df, mk)
        r = {"kernel": name, **score(y, mu, sd)}
        rows.append(r)
        print(f"{name:40s} R2={r['R2']:.3f}  MAPE={r['MAPE_%']:.1f}%  "
              f"2sig={r['within_2sigma_%']:.0f}%  NLPD={r['NLPD']:.2f}", flush=True)
    out = pd.DataFrame(rows).sort_values("NLPD")
    print("\nRanked by NLPD (accuracy + honest uncertainty, lower = better):")
    print(out.round(3).to_string(index=False))
    out.to_csv(HERE / "outputs" / "kernel_comparison.csv", index=False)


if __name__ == "__main__":
    main()
