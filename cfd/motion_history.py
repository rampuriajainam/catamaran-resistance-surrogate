"""
Sinkage, trim and drag history of a free (sinkage + trim) run.

    python motion_history.py molland5b_fn050_free

Reads the rigid-body report from log.interFoam (centre of rotation and orientation after each
time step) and the force file. Sinkage is the drop of the centre of gravity from its static
height; trim is the pitch angle, positive bow up (stern down). The orientation OpenFOAM prints
is the body's transform from global to body axes, so its (0, 2) entry is +sin(bow-up angle).
Writes figures/<case>_motion.png (needs the CFD run folders in WSL) and prints the mean over the last 20 % of the run.

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import sys
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_tank import RUNS, read_info, read_forces

HERE = Path(__file__).parent
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def read_motion(case):
    t, z, trim = [], [], []
    now = None
    for line in (RUNS / case / "log.interFoam").read_text().splitlines():
        if line.startswith("Time = "):
            now = float(line.split("=")[1])
        elif "Centre of rotation" in line and now is not None:
            zc = float(re.findall(NUM, line)[2])
        elif "Orientation" in line and now is not None:
            r = [float(x) for x in re.findall(NUM, line)]
            t.append(now); z.append(zc); trim.append(np.degrees(np.arcsin(r[2])))
    return np.array(t), np.array(z), np.array(trim)


def main():
    case = sys.argv[1] if len(sys.argv) > 1 else "molland5b_fn050_free"
    info = read_info(case)
    t, z, trim = read_motion(case)
    sink = (info["zG"] - z) * 1000                     # mm, positive down
    f = read_forces(case)
    tail = t >= 0.8 * t.max()
    print(f"{case}: sinkage {sink[tail].mean():.2f} mm ({sink[tail].mean()/1000/info['L']*100:.3f} %L, "
          f"{sink[tail].mean()/1000/info['T']*100:.1f} %T), trim {trim[tail].mean():+.3f} deg bow up")

    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    ax[0].plot(f.it, -2 * f.Fx, lw=0.8); ax[0].set_ylabel("drag, full hull (N)")
    ax[0].set_ylim(0, 2 * (-2 * f.Fx.iloc[-1]))
    ax[1].plot(t, sink, lw=0.8); ax[1].set_ylabel("sinkage of CoG (mm)")
    ax[2].plot(t, trim, lw=0.8); ax[2].set_ylabel("trim, bow up (deg)")
    ax[2].set_xlabel("time (s)")
    ax[0].set_title(f"Molland 5b, Fn {info['Fn']}, free to sink and trim")
    fig.tight_layout(); fig.savefig(HERE / "figures" / f"{case}_motion.png", dpi=120)


if __name__ == "__main__":
    main()
