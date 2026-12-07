"""
How far a fixed-attitude run is from free equilibrium.

    python balance.py molland5b_fn030_sp molland5b_fn050

Prints the full-hull vertical force against the weight (rho * V * g) and the pitch moment
about the centre of gravity (LCB, waterline height). A free hull would sink until the
vertical force matches the weight and trim until the moment is zero.

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(r"\\wsl.localhost\Ubuntu-22.04\root\runs")
HERE = Path(__file__).parent
RHO, G = 999.1, 9.81


def tail_mean(f):
    rows = []
    for line in f.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rows.append([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)][:10])
    a = np.array(rows)
    return a[int(len(a) * 0.8):].mean(0)


def main():
    for case in sys.argv[1:]:
        info = (RUNS / case / "case_info.txt").read_text()
        hull = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("hull:")),
                    "hull_5b")
        hyd = pd.read_csv(next((HERE / hull).glob("hydro*.csv")), index_col=0).iloc[:, 0]
        # full boat: twice the body in the half domain (half monohull, or one demi-hull)
        weight = 2 * hyd["mass_body"] * G if "mass_body" in hyd else RHO * hyd["V"] * G
        xg = hyd["L"] / 2 + hyd["LCB_pct"] / 100 * hyd["L"]
        d = RUNS / case / "postProcessing" / "forces"
        newest = lambda pat: max(d.rglob(pat), key=lambda p: p.stat().st_mtime)
        F, M = tail_mean(newest("force*.dat")), tail_mean(newest("moment*.dat"))
        fz, my_c = 2 * F[3], 2 * M[2]
        my_g = my_c - (hyd["L"] / 2 - xg) * fz   # CofR (L/2, 0, T) -> CoG (xg, ., T)
        print(f"{case}: Fz {fz:.2f} N vs weight {weight:.2f} N (short by {weight - fz:+.2f} N), "
              f"pitch moment about CoG {my_g:+.3f} N m")


if __name__ == "__main__":
    main()
