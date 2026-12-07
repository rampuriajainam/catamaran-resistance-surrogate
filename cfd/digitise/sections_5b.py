"""
Turn the traced 5b points into clean sections and check them against Molland's Table II.

Each station becomes a half-breadth curve y(z), z from the keel up to the deck:
  * bin the traced points every 1 mm in z, take the median y
  * force y to be non-decreasing with z (all 5b sections flare out or are wall sided)
  * PCHIP through the bins, which also bridges the gaps where the trace had no points
  * forward stations (5-9) close at the keel point (0, 0); aft stations close at the
    centreline height where their bottom line meets it (keel rises aft towards the transom)
Stations sit at x = i * L/10 from the transom (station 0) to the stem (station 10, zero area).

Writes offsets_5b.csv (station, x, z, y) and prints C_B, C_P, C_M, LCB, wetted area.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simpson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
L, B = 1.6, 1.6 / 11.0
T = B / 2.0
D = 0.1653                              # deck height from the trace
NZ = 161
TABLE2 = dict(CB=0.397, CP=0.693, CM=0.565, S=0.276, LCB=-6.4)


def station_curve(q, s):
    q = q.sort_values("z")
    zb = np.round(q.z.values, 3)
    g = pd.DataFrame(dict(z=zb, y=q.y.values)).groupby("z").y.median()
    z, y = g.index.values, g.values
    if s == 10:                                # FP: zero width up to the WL, raked stem above
        z, y = np.r_[0.0, T, z], np.r_[0.0, 0.0, y]
    elif s >= 5:                               # forward: close at the keel
        z, y = np.r_[0.0, z], np.r_[0.0, y]
    else:                                      # aft: extend the bottom line to the centreline
        k = np.polyfit(y[:8], z[:8], 1)
        z0 = np.polyval(k, 0.0)
        z, y = np.r_[z0, z], np.r_[0.0, y]
    y = np.maximum.accumulate(y)
    keep = np.r_[True, np.diff(z) > 0]
    z, y = z[keep], y[keep]
    zz = np.linspace(z[0], D, NZ)
    f = PchipInterpolator(z, y, extrapolate=True)
    yy = np.clip(f(zz), 0, None)
    yy = np.maximum.accumulate(yy)
    return zz, yy


def section_props(z, y, T):
    m = z <= T
    zz = np.r_[z[m], T]
    yy = np.r_[y[m], np.interp(T, z, y)]
    area = 2 * np.trapezoid(yy, zz)
    girth = 2 * np.sum(np.hypot(np.diff(zz), np.diff(yy)))
    keel = z[0]
    return area, girth, keel, yy[-1]


def main():
    tr = pd.read_csv(HERE / "offsets_5b_traced.csv")
    rows, props = [], []
    curves = {}
    for s in range(11):
        z, y = station_curve(tr[tr.station == s], s)
        curves[s] = (z, y)
        x = s * L / 10
        if s == 10:
            a, g, k, bwl = 0.0, 0.0, T, 0.0
        else:
            a, g, k, bwl = section_props(z, y, T)
        props.append(dict(station=s, x=x, area=a, girth=g, keel=k, half_bwl=bwl))
        rows += [dict(station=s, x=x, z=zi, y=yi) for zi, yi in zip(z, y)]
    P = pd.DataFrame(props)
    pd.DataFrame(rows).to_csv(HERE / "offsets_5b.csv", index=False)

    x, A = P.x.values, P.area.values
    V = simpson(A, x=x)
    Am = A.max()
    lcb = simpson(A * x, x=x) / V
    S = simpson(P.girth.values, x=x) + A[0]          # + transom isn't wetted; girth only
    S = simpson(P.girth.values, x=x)
    res = dict(CB=V / (L * B * T), CP=V / (Am * L), CM=Am / (B * T), S=S,
               LCB=(lcb - L / 2) / L * 100)
    print(P.round(5).to_string(index=False))
    print(f"\nvolume {V*1e3:.3f} L   displacement {V*1000:.2f} kg   L/vol^1/3 {L/V**(1/3):.3f}")
    print(f"{'':6s}{'traced':>10s}{'Table II':>10s}{'diff %':>9s}")
    for k, v in res.items():
        t = TABLE2[k]
        d = (v - t) if k == "LCB" else (v / t - 1) * 100
        print(f"{k:6s}{v:10.4f}{t:10.4f}{d:9.2f}{' (pts of L)' if k == 'LCB' else ''}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for s, (z, y) in curves.items():
        sign = -1 if s < 5 else 1
        ax[0].plot(sign * y, z, lw=1)
    ax[0].axhline(T, color="k", lw=0.5); ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set_aspect("equal"); ax[0].set_title("5b body plan (rebuilt)")
    ax[1].plot(P.x, P.area / Am, "o-")
    ax[1].set_xlabel("x from transom (m)"); ax[1].set_ylabel("A / A_max")
    ax[1].set_title("sectional area curve")
    fig.tight_layout(); fig.savefig(HERE / "sections_5b.png", dpi=130)


if __name__ == "__main__":
    main()
