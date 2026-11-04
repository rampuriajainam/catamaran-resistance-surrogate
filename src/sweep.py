"""
Main-dimension sweep: hullgen hull family + GP drag prediction.

    python src/sweep.py

Fixed: total mass, hull family (C_P, C_M, LCB, transom as in hullgen defaults = Molland/NPL-like).
Varied: length L, demi-hull B/T, overall beam (-> hull spacing S/L).
Scored: total calm-water drag R [N] at cruise and sprint speed (C_T = C_R(GP) + C_F(ITTC-57)).

Fast because the family is affine: one unit demi-hull (L = b = T = 1) is built and clipped at
the waterline once; every design is that mesh stretched by (L, b, T), so volume = V1*L*b*T
exactly and the wetted area is the stretched surface area.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh

import hullgen

HERE = Path(__file__).resolve().parents[1]   # repo root
OUT = HERE / "outputs" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)

MASS, RHO, NU, G = 28.0, 1000.0, 1.139e-6, 9.81
V_CRUISE, V_SPRINT, W_CRUISE = 1.5, 2.5, 0.7
CP, CM, LCB, TRANSOM = 0.693, 0.565, -6.4, 0.15
L_GRID = np.round(np.arange(1.40, 1.831, 0.05), 3)
BT_GRID = np.round(np.arange(1.5, 2.51, 0.2), 2)
BOA_GRID = [0.60, 0.68, 0.76, 0.84, 0.91]


def unit_wetted_surface():
    sac, _, _ = hullgen.solve_sac(CP, LCB, CM, TRANSOM)
    mesh, _, _ = hullgen.build_demihull(1.0, 1.0, 1.0, 1.6, sac, TRANSOM, CM, nx=161, nz=34)
    sub = trimesh.intersections.slice_mesh_plane(mesh, [0, 0, -1], [0, 0, 1.0], cap=True)
    c, n = sub.triangles_center, sub.face_normals
    cap = (np.abs(c[:, 2] - 1.0) < 1e-7) & (n[:, 2] > 0.999)
    transom = (c[:, 0] < 1e-6) & (n[:, 0] < -0.999)
    wet = sub.submesh([np.where(~cap & ~transom)[0]], append=True)
    return sub.volume, wet


def cf(V, L):
    return 1000 * 0.075 / (np.log10(V * L / NU) - 2) ** 2


def parse_args():
    """Override the defaults above, e.g. for a lighter, shorter boat:
    python src/sweep.py --name light --mass 14 --L 1.10 1.30 0.05 --boa 0.60 0.66 0.72 0.80 --v 1.0 1.5"""
    import argparse
    global MASS, V_CRUISE, V_SPRINT, L_GRID, BOA_GRID, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--mass", type=float)
    ap.add_argument("--L", type=float, nargs=3, metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--boa", type=float, nargs="+")
    ap.add_argument("--v", type=float, nargs=2, metavar=("CRUISE", "SPRINT"))
    a = ap.parse_args()
    if a.mass: MASS = a.mass
    if a.L: L_GRID = np.round(np.arange(a.L[0], a.L[1] + 1e-6, a.L[2]), 3)
    if a.boa: BOA_GRID = a.boa
    if a.v: V_CRUISE, V_SPRINT = a.v
    if a.name:
        OUT = HERE / "outputs" / f"sweep_{a.name}"
        OUT.mkdir(parents=True, exist_ok=True)


def main():
    parse_args()
    V1, wet = unit_wetted_surface()
    print(f"Unit hull: C_B = {V1:.4f} (volume of the L=b=T=1 demi-hull)")
    gpd = joblib.load(HERE / "outputs" / "gp_model.joblib")
    gp, sc, bounds = gpd["gp"], gpd["scaler"], gpd["bounds"]
    vol = MASS / RHO / 2

    rows = []
    for L in L_GRID:
        for BT in BT_GRID:
            T = np.sqrt(vol / (V1 * L * BT)); b = BT * T
            w = wet.copy(); w.apply_transform(np.diag([L, b, T, 1.0])); S_wet = 2 * w.area
            for boa in BOA_GRID:
                sep = boa - b
                rows.append(dict(L=L, BT=BT, Boa=boa, b=b, T=T, sep=sep, S_L=sep / L,
                                 L_vol=L / vol ** (1 / 3), S_wet=S_wet))
    df = pd.DataFrame(rows)

    for tag, V in [("cruise", V_CRUISE), ("sprint", V_SPRINT)]:
        df[f"Fn_{tag}"] = V / np.sqrt(G * df.L)
        X = np.column_stack([df[f"Fn_{tag}"], df.S_L, df.L_vol, df.BT])
        cr, sd = gp.predict(sc.transform(X), return_std=True)
        q = 0.5 * RHO * V ** 2 * df.S_wet / 1000
        df[f"Cr_{tag}"] = cr
        df[f"Cf_{tag}"] = cf(V, df.L)
        df[f"R_{tag}"] = (cr + df[f"Cf_{tag}"]) * q
        df[f"R_{tag}_2sd"] = 2 * sd * q
    df["R_mix"] = W_CRUISE * df.R_cruise + (1 - W_CRUISE) * df.R_sprint
    inr = np.ones(len(df), bool)
    for col, key in [("S_L", "S_L"), ("L_vol", "L_vol"), ("BT", "B_T")]:
        lo, hi = bounds[key]; inr &= (df[col] >= lo - 1e-9) & (df[col] <= hi + 1e-9)
    for tag in ["cruise", "sprint"]:
        lo, hi = bounds["Fn"]; inr &= (df[f"Fn_{tag}"] >= lo - 1e-9) & (df[f"Fn_{tag}"] <= hi + 1e-9)
    df["in_range"] = inr
    df.to_csv(OUT / "sweep_results.csv", index=False, float_format="%.5f")

    ok = df[df.in_range]
    print(f"\n{len(df)} designs, {len(ok)} inside the GP's data range "
          f"({len(df) - len(ok)} flagged: mostly S/L > 0.5 or L/vol < 6.27)")
    cols = ["L", "BT", "Boa", "b", "T", "S_L", "L_vol", "S_wet", "R_cruise", "R_sprint", "R_mix"]
    for obj in ["R_cruise", "R_sprint", "R_mix"]:
        print(f"\nBest 5 by {obj}:")
        print(ok.nsmallest(5, obj)[cols].round(3).to_string(index=False))

    # sensitivities around the best mixed design
    best = ok.loc[ok.R_mix.idxmin()]
    print("\nSensitivity around the best mixed design "
          f"(L={best.L}, B/T={best.BT}, Boa={best.Boa}):")
    for col in ["L", "Boa", "BT"]:
        sub = ok.copy()
        for other in {"L", "BT", "Boa"} - {col}:
            sub = sub[sub[other] == best[other]]
        sub = sub.sort_values(col)
        print(f"  vary {col:3s}: " + ", ".join(f"{v}->{rc:.1f}/{rs:.1f} N" for v, rc, rs in
                                                zip(sub[col], sub.R_cruise, sub.R_sprint)))

    # maps: R_cruise and R_sprint vs L and B/T, one row per overall beam
    fig, axes = plt.subplots(2, len(BOA_GRID), figsize=(4 * len(BOA_GRID), 7.5), sharex=True, sharey=True)
    for j, boa in enumerate(BOA_GRID):
        d = df[df.Boa == boa]
        for i, (obj, cmap) in enumerate([("R_cruise", "viridis"), ("R_sprint", "magma")]):
            Z = d.pivot(index="BT", columns="L", values=obj)
            M = d.pivot(index="BT", columns="L", values="in_range")
            ax = axes[i, j]
            vmin, vmax = df[obj].quantile([0.02, 0.98])
            im = ax.pcolormesh(Z.columns, Z.index, Z.values, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
            ax.contour(Z.columns, Z.index, Z.values, levels=8, colors="w", linewidths=0.5)
            ys, xs = np.where(~M.values.astype(bool))
            ax.scatter(Z.columns[xs], Z.index[ys], marker="x", c="r", s=14)
            ax.set_title(f"{obj.replace('R_', '').capitalize()} drag, beam {boa} m", fontsize=9)
            if i == 1: ax.set_xlabel("Length L [m]")
            if j == 0: ax.set_ylabel("Demi-hull B/T")
            if j == len(BOA_GRID) - 1: fig.colorbar(im, ax=axes[i, :], label=f"{obj} [N]", shrink=0.8)
    fig.suptitle(f"Drag of a {MASS:.0f} kg Molland-family catamaran: cruise {V_CRUISE} m/s, sprint {V_SPRINT} m/s "
                 "(red x = outside GP data range)")
    fig.savefig(OUT / "sweep_maps.png", dpi=120, bbox_inches="tight")
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
