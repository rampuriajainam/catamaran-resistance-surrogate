"""
Compare an interFoam 5b run with Molland's tank C_T.

    python compare_tank.py molland5b_fn030

* drag = -Fx on the half hull, x2 for the full hull; averaged over the last 20 % of iterations
* C_T is shown two ways: on the rebuilt hull's own static wetted area (the fair comparison, the
  small area mismatch mostly cancels) and on Molland's Table II area 0.276 m2
* the tank C_T is interpolated in Fn from molland1994_all.csv (5b monohull)
Writes figures/<case>_history.png (needs the CFD run folders in WSL) and prints the table.

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = Path(r"\\wsl.localhost\Ubuntu-22.04\root\runs")
RHO = 999.1
S_TABLE = 0.276


def read_info(case):
    info = {}
    for line in (RUNS / case / "case_info.txt").read_text().splitlines():
        k, v = line.split(":", 1)
        try:
            info[k.strip()] = float(v)
        except ValueError:
            info[k.strip()] = v.strip()
    return info


def read_forces(case):
    files = (RUNS / case / "postProcessing/forces").rglob("force*.dat")
    f = max(files, key=lambda p: p.stat().st_mtime)            # newest run's file
    rows = []
    for line in f.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)]
        rows.append(nums[:10])
    d = pd.DataFrame(rows, columns=["it", "Fx", "Fy", "Fz", "px", "py", "pz", "vx", "vy", "vz"])
    return d.drop_duplicates("it", keep="last")


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "molland5b_fn030"
    info = read_info(case)
    d = read_forces(case)
    tail = d[d.it >= d.it.max() * 0.8]
    R = -2 * tail.Fx.mean()
    Rp, Rv = -2 * tail.px.mean(), -2 * tail.vx.mean()
    osc = 2 * tail.Fx.std()
    U, S_own, Fn = info["U"], info["S_hull_static"], info["Fn"]
    q = 0.5 * RHO * U ** 2

    tank = pd.read_csv(HERE.parents[1] / "data" / "molland1994_all.csv")
    tank = tank[(tank.model == "5b") & (tank.S_L.isna())].sort_values("Fn")
    ct_tank = np.interp(Fn, tank.Fn, tank.Ct_x1000) / 1000
    R_tank = ct_tank * q * S_TABLE

    ct_own = R / (q * S_own)
    ct_tab = R / (q * S_TABLE)
    print(f"{case}: Fn {Fn}, U {U:.4f} m/s, {int(d.it.max())} iterations")
    print(f"  CFD drag (full hull)   {R:.4f} N   (pressure {Rp:.4f}, viscous {Rv:.4f}, +-{osc:.4f})")
    print(f"  tank drag (Table II S) {R_tank:.4f} N")
    print(f"  C_T x1000: CFD on own S {ct_own*1000:.3f} | CFD on Table S {ct_tab*1000:.3f} | "
          f"tank {ct_tank*1000:.3f}")
    print(f"  error on own S {100*(ct_own/ct_tank-1):+.1f} %   on Table S {100*(ct_tab/ct_tank-1):+.1f} %")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(d.it, -2 * d.Fx, lw=0.8, label="CFD total")
    ax.plot(d.it, -2 * d.vx, lw=0.8, label="viscous")
    ax.plot(d.it, -2 * d.px, lw=0.8, label="pressure")
    ax.axhline(ct_tank * q * S_own, color="k", ls="--", lw=0.8, label="tank C_T on own S")
    ax.set_ylim(0, 3 * R_tank)
    ax.set_xlabel("iteration"); ax.set_ylabel("drag, full hull (N)")
    ax.set_title(f"Molland 5b, Fn {Fn}")
    ax.legend(); fig.tight_layout()
    fig.savefig(HERE / "figures" / f"{case}_history.png", dpi=120)


if __name__ == "__main__":
    main()
