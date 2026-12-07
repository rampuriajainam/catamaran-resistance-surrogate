"""
Loft the digitised Molland 5b sections into a closed STL for snappyHexMesh, then check it.

Lofting:
  * every station curve (keel/centreline -> deck edge) is resampled at N points evenly in girth
  * each of those N "lines" is interpolated along x with PCHIP through the 11 stations
  * rings = starboard curve + deck + port mirror; transom (x = 0) is capped flat
  * station 10 (FP) has zero width below the WL, so the bow closes on the centreline there;
    above the WL it keeps the small flat face the raked stem leaves at station 10 (no profile
    drawing in the report, so the stem rake beyond the FP is not modelled)
Coordinates: x from the transom forward, y to starboard, z up from the keel. Metres.

The hull floats at the draft that gives the Table II displacement (C_B L B T), which comes out
about 1 mm less than the nominal T because the traced sections are a little full.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

HERE = Path(__file__).parent
OUT = HERE / "hull_5b"
L, B = 1.6, 1.6 / 11.0
T_NOM = B / 2.0
V_TARGET = 0.397 * L * B * T_NOM
S_TABLE = 0.276
NG, NX = 60, 161


def resample(z, y, n):
    s = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(y)))]
    t = np.linspace(0, s[-1], n)
    return np.interp(t, s, z), np.interp(t, s, y)


def build():
    off = pd.read_csv(HERE / "digitise" / "offsets_5b.csv")
    st = sorted(off.station.unique())
    xs = np.array([s * L / 10 for s in st])
    Z = np.zeros((len(st), NG)); Y = np.zeros((len(st), NG))
    for i, s in enumerate(st):
        q = off[off.station == s].sort_values("z")
        Z[i], Y[i] = resample(q.z.values, q.y.values, NG)
    xx = np.linspace(0, L, NX)
    Zx = PchipInterpolator(xs, Z, axis=0)(xx)
    Yx = np.clip(PchipInterpolator(xs, Y, axis=0)(xx), 0, None)

    D = Z[:, -1].max()
    verts, rings = [], []
    for k, x in enumerate(xx):
        stb = [(x, Yx[k, j], Zx[k, j]) for j in range(NG)]
        port = [(x, -Yx[k, j], Zx[k, j]) for j in range(NG - 1, 0, -1)]   # skip keel dup
        ring = stb + port                                                    # closed loop
        rings.append(np.arange(len(verts), len(verts) + len(ring)))
        verts += ring
    verts = np.array(verts)
    m = len(rings[0])
    faces = []
    for a, b in zip(rings[:-1], rings[1:]):
        for j in range(m):
            j2 = (j + 1) % m
            faces += [[a[j], b[j], b[j2]], [a[j], b[j2], a[j2]]]
    # end caps: fan from the ring centroid
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        c = len(verts)
        verts = np.vstack([verts, verts[ring].mean(0)])
        for j in range(m):
            f = [c, ring[j], ring[(j + 1) % m]]
            faces.append(f[::-1] if flip else f)
    mesh = trimesh.Trimesh(verts, np.array(faces), process=True)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh, D


def below(mesh, T):
    return mesh.slice_plane([0, 0, T], [0, 0, -1], cap=True)


def wetted(mesh, T):
    """Hull area under z = T, without the transom (dry at speed, and Molland leaves it out)."""
    sub = mesh.slice_plane([0, 0, T], [0, 0, -1], cap=False)
    on_transom = np.all(sub.vertices[sub.faces][:, :, 0] < 1e-6, axis=1)
    return sub.area_faces[~on_transom].sum()


def main():
    OUT.mkdir(exist_ok=True)
    mesh, D = build()
    print(f"watertight {mesh.is_watertight}, faces {len(mesh.faces)}, depth {D*1000:.1f} mm, "
          f"bounds {np.round(mesh.bounds, 4).tolist()}")
    T = brentq(lambda t: below(mesh, t).volume - V_TARGET, 0.05, 0.09)
    sub = below(mesh, T)
    S = wetted(mesh, T)
    xb = sub.center_mass[0]
    bwl = 2 * np.abs(mesh.slice_plane([0, 0, T], [0, 0, -1]).vertices[:, 1]).max()
    lcb = (xb - L / 2) / L * 100
    print(f"draft for Table II displacement: {T*1000:.2f} mm (nominal {T_NOM*1000:.2f})")
    print(f"volume {sub.volume*1e3:.3f} L, S {S:.4f} m2 (Table II {S_TABLE}, {100*(S/S_TABLE-1):+.1f}%)")
    print(f"LCB {lcb:.2f} %L (Table II -6.4), B_wl {bwl*1000:.1f} mm (Table II {B*1000:.1f}), "
          f"L/vol^1/3 {L/sub.volume**(1/3):.3f} (Table II 8.50)")
    mesh.export(OUT / "hull_5b.stl")
    pd.Series(dict(T=T, D=D, L=L, B=B, V=sub.volume, S=S, LCB_pct=lcb)).to_csv(OUT / "hydro_5b.csv")
    print("wrote", OUT / "hull_5b.stl")


if __name__ == "__main__":
    main()
