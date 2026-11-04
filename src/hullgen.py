"""
Parametric round-bilge catamaran demi-hull generator (NPL / Molland-like family).

You give the design targets, it builds a watertight hull whose hydrostatics hit them:

    python src/hullgen.py                                   # defaults: 28 kg catamaran
    python src/hullgen.py --mass 28 --L 1.75 --BT 2.0 --Cp 0.693 --lcb -6.4 --Cm 0.565
    python src/hullgen.py --name v2 --Cp 0.65 --lcb -4 --L 1.8

How the shape is built (all along xi = x / L, 0 = transom/AP, 1 = stem/FP):
  * sectional area curve a(xi) = A(x)/A_max: transom value a_t, max section at xi_m,
    exponents q_aft / q_fwd solved so the hull hits the target C_P and LCB exactly
  * waterline beam  B(xi) = b * a^gb      (fuller than the area curve -> wall-sided shoulders)
  * section draft   t(xi) = T * a^gt      (keel rises towards stem and transom)
  * section shape   superellipse  h(z) = B/2 * (1 - (z/t)^p)^(1/p), p set per station so the
    section area coefficient is C_M * a^e  (round bilge midships, finer V towards the ends)
  * wall-sided topsides up to the deck, plumb stem, flat transom
Outputs (outputs/hullgen/<name>/): STL of both hulls, offsets CSV, lines plan PNG, summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import brentq, least_squares
from scipy.special import gamma

HERE = Path(__file__).resolve().parents[1]   # repo root
RHO = 1000.0
GB, GT, GE = 0.45, 0.30, 0.25          # beam / draft / section-coefficient exponents (sum = 1)
C_MIN, C_MAX = 0.30, 0.99


# ---------------------------------------------------------------------------
# section family
# ---------------------------------------------------------------------------
def c_of_p(p):
    return gamma(1 + 1 / p) ** 2 / gamma(1 + 2 / p)


_P = np.geomspace(0.45, 40, 600)
_C = c_of_p(_P)


def p_of_c(c):
    return np.interp(np.clip(c, C_MIN, C_MAX), _C, _P)


# ---------------------------------------------------------------------------
# sectional area curve
# ---------------------------------------------------------------------------
def a_nominal(xi, qa, qf, xm, at):
    aft = at + (1 - at) * (1 - np.clip(1 - xi / xm, 0, 1) ** qa)
    fwd = 1 - np.clip((xi - xm) / (1 - xm), 0, 1) ** qf
    return np.where(xi <= xm, aft, fwd)


def a_realised(xi, qa, qf, xm, at, Cm):
    a = a_nominal(xi, qa, qf, xm, at)
    c = np.clip(Cm * a ** GE, C_MIN, C_MAX)
    return a, c, (c / Cm) * a ** (GB + GT)


def solve_sac(Cp, lcb_pct, Cm, at):
    xi = np.linspace(0, 1, 2001)

    def res(v):
        qa, qf, xm = v
        _, _, ar = a_realised(xi, qa, qf, xm, at, Cm)
        cp = np.trapezoid(ar, xi)
        lcb = 100 * (np.trapezoid(ar * xi, xi) / cp - 0.5)
        return [(cp - Cp) * 50, (lcb - lcb_pct) * 0.5, (xm - 0.45) * 0.5]

    sol = least_squares(res, [1.5, 1.8, 0.45], bounds=([0.3, 0.3, 0.25], [12, 12, 0.7]))
    qa, qf, xm = sol.x
    _, _, ar = a_realised(xi, qa, qf, xm, at, Cm)
    cp = np.trapezoid(ar, xi)
    lcb = 100 * (np.trapezoid(ar * xi, xi) / cp - 0.5)
    return (qa, qf, xm), cp, lcb


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def build_demihull(L, b, T, D, sac, at, Cm, nx=141, nz=28):
    qa, qf, xm = sac
    s = np.linspace(0, 1, nx)
    xi = 0.5 * (1 - np.cos(np.pi * s))                 # cluster stations at both ends
    xi[-1] = 1 - 1e-4
    a, c, _ = a_realised(xi, qa, qf, xm, at, Cm)
    B = b * a ** GB
    t = T * a ** GT
    p = p_of_c(c)
    zeta = (1 - np.cos(np.linspace(0, np.pi / 2, nz))) # depth fraction, clustered at keel
    n_top = 6
    rings, offsets = [], []
    for i in range(nx):
        x = xi[i] * L
        z_keel = T - t[i]
        dz = zeta * t[i]                               # depth below WL
        h = 0.5 * B[i] * np.clip(1 - (zeta) ** p[i], 0, 1) ** (1 / p[i])
        z_wet = T - dz
        top = np.linspace(D, T, n_top, endpoint=False)  # topsides, wall-sided
        z_side = np.concatenate([top, z_wet])
        y_side = np.concatenate([np.full(n_top, 0.5 * B[i]), h])
        y_side[-1] = 0.0                                # keel point on centreline
        # ring: outboard side down to keel, inboard side back up (keel shared)
        ring_y = np.concatenate([y_side, -y_side[-2::-1]])
        ring_z = np.concatenate([z_side, z_side[-2::-1]])
        rings.append(np.column_stack([np.full(len(ring_y), x), ring_y, ring_z]))
        for zz, yy in zip(z_wet, h):
            offsets.append((x, zz, yy))
    rings = np.array(rings)                             # (nx, m, 3)
    m = rings.shape[1]
    V = rings.reshape(-1, 3)
    F = []
    idx = lambda i, j: i * m + j
    for i in range(nx - 1):
        for j in range(m):                              # closed ring: last -> first is the deck edge
            j2 = (j + 1) % m
            F += [[idx(i, j), idx(i + 1, j), idx(i + 1, j2)], [idx(i, j), idx(i + 1, j2), idx(i, j2)]]
    # end caps (transom and stem) as fans around their centroids
    V = list(V)
    for i, flip in [(0, True), (nx - 1, False)]:
        cidx = len(V)
        V.append(rings[i].mean(axis=0))
        for j in range(m):
            j2 = (j + 1) % m
            f = [cidx, idx(i, j), idx(i, j2)]
            F.append(f[::-1] if flip else f)
    mesh = trimesh.Trimesh(np.array(V), np.array(F), process=True)
    trimesh.repair.fix_normals(mesh)
    off = pd.DataFrame(offsets, columns=["x_m", "z_m", "half_breadth_m"])
    return mesh, off, dict(xi=xi, a=a, B=B, t=t, p=p, c=c)


# ---------------------------------------------------------------------------
# hydrostatics of a closed demi-hull (z up, keel ~ 0)
# ---------------------------------------------------------------------------
def hydro(mesh, T):
    sub = trimesh.intersections.slice_mesh_plane(mesh, [0, 0, -1], [0, 0, T], cap=True)
    vol = sub.volume
    wp = mesh.section(plane_origin=[0, 0, T - 1e-7], plane_normal=[0, 0, 1])
    v = wp.vertices
    Lwl = np.ptp(v[:, 0]); B = np.ptp(v[:, 1])
    x_aft = v[:, 0].min()
    xs = np.linspace(sub.bounds[0, 0] + 1e-5, sub.bounds[1, 0] - 1e-5, 120)
    A = []
    for x in xs:
        s = sub.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        A.append(0 if s is None else sum(p.area for p in s.to_2D()[0].polygons_full))
    Am = max(A)
    Awp = sum(p.area for p in wp.to_2D()[0].polygons_full)
    cap = (np.abs(sub.triangles_center[:, 2] - T) < 1e-7) & (sub.face_normals[:, 2] > 0.999)
    transom = (sub.triangles_center[:, 0] < x_aft + 1e-6) & (sub.face_normals[:, 0] < -0.999)
    S = sub.area_faces[~cap & ~transom].sum()
    lcb = sub.center_mass[0]
    return {"T": T, "Lwl": Lwl, "B": B, "vol": vol, "Cb": vol / (Lwl * B * T),
            "Cp": vol / (Am * Lwl), "Cm": Am / (B * T), "Cwp": Awp / (Lwl * B),
            "LCB_pct": 100 * (lcb - (x_aft + Lwl / 2)) / Lwl, "S_demi": S,
            "transom_A_Am": A[0] / Am if xs[0] < x_aft + 0.01 else 0.0}


# ---------------------------------------------------------------------------
def lines_plot(geo, mesh, L, b, T, D, S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 8))
    ax1 = fig.add_subplot(2, 3, (1, 2)); ax2 = fig.add_subplot(2, 3, (4, 5))
    ax3 = fig.add_subplot(2, 3, 3); ax4 = fig.add_subplot(2, 3, 6)
    xi = geo["xi"]
    ax1.plot(xi * L, T - geo["t"], "k", lw=1.5, label="keel")
    ax1.plot([0, 0, L, L], [T - geo["t"][0], D, D, T - geo["t"][-1]], "k", lw=1)
    ax1.axhline(T, color="tab:blue", ls="--", lw=1, label="DWL")
    ax1.set(title="Profile", xlabel="x from transom [m]", ylabel="z [m]"); ax1.set_aspect("equal"); ax1.legend()
    ax2.plot(xi * L, 0.5 * geo["B"], "k", lw=1.5); ax2.plot(xi * L, -0.5 * geo["B"], "k", lw=1.5)
    ax2.set(title="Waterline (one demi-hull)", xlabel="x [m]", ylabel="y [m]"); ax2.set_aspect("equal")
    for frac in np.linspace(0.0, 1.0, 11):
        x = np.clip(frac, 0.005, 0.995) * L
        s = mesh.section(plane_origin=[x, 0, 0], plane_normal=[1, 0, 0])
        if s is None: continue
        fwd = frac > 0.5                             # convention: aft half left, fwd half right
        for e in s.discrete:
            half = e[e[:, 1] >= -1e-9]
            half = half[np.argsort(half[:, 2])]
            ax3.plot((1 if fwd else -1) * half[:, 1], half[:, 2], lw=1,
                     color="tab:red" if fwd else "tab:blue")
    ax3.axhline(T, color="gray", ls="--", lw=0.8)
    ax3.axvline(0, color="gray", lw=0.6)
    ax3.set(title="Body plan (left = aft, right = fwd)", xlabel="y [m]"); ax3.set_aspect("equal")
    ax4.plot(xi, geo["B"] * geo["t"] * geo["c"] / (geo["B"] * geo["t"] * geo["c"]).max(), "k")
    ax4.set(title="Sectional area curve A/A_max", xlabel="x / L", ylim=(0, 1.05)); ax4.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v1")
    ap.add_argument("--mass", type=float, default=28.0, help="total boat mass [kg]")
    ap.add_argument("--L", type=float, default=1.75, help="waterline length = hull length [m]")
    ap.add_argument("--BT", type=float, default=2.0, help="demi-hull B/T")
    ap.add_argument("--Cp", type=float, default=0.693)
    ap.add_argument("--lcb", type=float, default=-6.4, help="LCB %%L, + fwd of midships")
    ap.add_argument("--Cm", type=float, default=0.565)
    ap.add_argument("--transom", type=float, default=0.15, help="A_transom / A_max")
    ap.add_argument("--freeboard", type=float, default=0.12, help="deck height above DWL [m]")
    ap.add_argument("--overall-beam", type=float, default=0.90)
    a = ap.parse_args()

    out = HERE / "outputs" / "hullgen" / a.name
    out.mkdir(parents=True, exist_ok=True)
    vol = a.mass / RHO / 2
    sac, cp_r, lcb_r = solve_sac(a.Cp, a.lcb, a.Cm, a.transom)
    T = np.sqrt(vol / (a.Cm * a.BT * a.L * cp_r))
    b = a.BT * T
    D = T + a.freeboard
    S = a.overall_beam - b
    print(f"SAC solved: q_aft={sac[0]:.2f} q_fwd={sac[1]:.2f} x_max={sac[2]:.3f}L "
          f"-> Cp {cp_r:.4f} (target {a.Cp}), LCB {lcb_r:+.2f}% (target {a.lcb:+})")
    mesh, off, geo = build_demihull(a.L, b, T, D, sac, a.transom, a.Cm)
    print(f"Demi-hull mesh: {len(mesh.faces)} faces, watertight={mesh.is_watertight}")

    # check against the targets, and find the exact draft for the mass
    T_eq = brentq(lambda tt: 2 * hydro(mesh, tt)["vol"] * RHO - a.mass, 0.3 * T, min(1.6 * T, D - 1e-3))
    h = hydro(mesh, T_eq)
    res = {
        "mass_kg": a.mass, "LOA_m": a.L, "Lwl_m": h["Lwl"], "b_wl_m": h["B"], "T_m": h["T"],
        "depth_m": D, "freeboard_m": D - h["T"], "hull_sep_m": S, "overall_beam_m": S + b,
        "L_B": h["Lwl"] / h["B"], "B_T": h["B"] / h["T"], "L_vol": h["Lwl"] / h["vol"] ** (1 / 3),
        "S_L": S / h["Lwl"], "C_B": h["Cb"], "C_P": h["Cp"], "C_M": h["Cm"], "C_WP": h["Cwp"],
        "LCB_pctL": h["LCB_pct"], "transom_A_Am": h["transom_A_Am"],
        "wetted_area_total_m2": 2 * h["S_demi"],
    }
    mol = {"L_B": (7.0, 15.1), "B_T": (1.5, 2.5), "L_vol": (6.27, 9.5), "S_L": (0.2, 0.5)}
    print(f"\n{'parameter':22s}{'value':>10s}   target / Molland")
    tgt = {"C_P": a.Cp, "C_M": a.Cm, "LCB_pctL": a.lcb, "B_T": a.BT}
    for k, v in res.items():
        note = f"target {tgt[k]}" if k in tgt else ""
        if k in mol:
            lo, hi = mol[k]; note += f"  Molland {lo}-{hi} {'OK' if lo <= v <= hi else 'OUTSIDE'}"
        print(f"{k:22s}{v:10.4f}   {note}")

    # exports: both hulls, Z up, X fwd from transom, metres
    port = mesh.copy(); port.apply_translation([0, -S / 2, 0])
    stbd = mesh.copy(); stbd.apply_translation([0, S / 2, 0])
    trimesh.util.concatenate([port, stbd]).export(out / f"cat_{a.name}.stl")
    mesh.export(out / f"demihull_{a.name}.stl")
    off.to_csv(out / f"offsets_{a.name}.csv", index=False, float_format="%.5f")
    (out / f"summary_{a.name}.json").write_text(json.dumps(
        {"inputs": vars(a), "result": res}, indent=2, default=float))
    lines_plot(geo, mesh, a.L, b, T, D, S, out / f"lines_{a.name}.png")
    print(f"\nSaved to {out}")
    print(f"GP check:  python src/predict.py --length {h['Lwl']:.3f} --LB {res['L_B']:.2f} "
          f"--BT {res['B_T']:.2f} --mass {a.mass} --spacing {res['S_L']:.3f} "
          f"--wetted-area {res['wetted_area_total_m2']:.4f}")


if __name__ == "__main__":
    main()
