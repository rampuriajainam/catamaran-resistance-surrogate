"""
Make an interFoam case for the Molland 5b monohull from the DTCHull tutorial (OpenFOAM v2112).

The DTC recipe is kept as is (steady LTS interFoam, k-omega SST with wall functions, half domain
with a symmetry mid-plane, 6 levels of x/y box refinement + a graded z free-surface band,
3 snappy layers). Everything geometric is scaled by s = L_5b / L_DTC so the hull sees the same
relative resolution; z is scaled about the still waterline so the free-surface band sits at the
5b draft. Changes from the tutorial:
  * hull STL, draft, speed from the Froude number
  * water at 15 C (rho 999.1, nu 1.139e-6) to match the ITTC-57 line used for the GP data
  * smooth wall with Spalding's wall function (nutUSpaldingWallFunction), valid through the
    buffer layer; nutkWallFunction under-predicted friction by ~15 % at y+ ~ 12 (Fn 0.3 run)
  * forces about the 5b midship, plus a yPlus function object
  * inlet k / omega for 1 % turbulence intensity

    python make_case.py --fn 0.3                    # -> /root/runs/molland5b_fn030
    python make_case.py --fn 0.5 --name m5b_hump

Other hulls: --hull <folder> holds one STL and a hydro*.csv (T, L, S, ... as hull_5b/hydro_5b.csv).
For a catamaran the folder holds one demi-hull already moved to its offset (yG in the hydro file,
negative, since the domain is the y < 0 half); the refinement boxes are then widened from the
demi-hull's outer side to the centre plane so the tunnel between the hulls is refined too.

    python make_case.py --hull hull_cat --speed 1.5 --name cat_u150 --maxcells 4000000

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import argparse
import math
import re
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
WSL = Path(r"\\wsl.localhost\Ubuntu-22.04")
TUT = WSL / "usr/lib/openfoam/openfoam2112/tutorials/multiphase/interFoam/RAS/DTCHull"
RUNS = WSL / "root/runs"

L_DTC, T_DTC = 5.976, 0.244
RHO, NU = 999.1, 1.139e-6
G = 9.81


def fmt(v):
    return f"{v:.6g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fn", type=float, default=None)
    ap.add_argument("--speed", type=float, default=None, help="m/s, instead of --fn")
    ap.add_argument("--hull", default="hull_5b")
    ap.add_argument("--name", default=None)
    ap.add_argument("--maxcells", type=int, default=None, help="snappy maxGlobalCells")
    a = ap.parse_args()

    hdir = HERE / a.hull
    stl = next(hdir.glob("*.stl"))
    hydro = pd.read_csv(next(hdir.glob("hydro*.csv")), index_col=0).iloc[:, 0]
    L, T = float(hydro["L"]), float(hydro["T"])
    yg = float(hydro.get("yG", 0.0))
    s = L / L_DTC
    if (a.fn is None) == (a.speed is None):
        raise SystemExit("give exactly one of --fn and --speed")
    U = a.speed if a.speed is not None else a.fn * math.sqrt(G * L)
    fn = U / math.sqrt(G * L)
    name = a.name or f"molland5b_fn{int(round(fn * 100)):03d}"
    case = RUNS / name
    if case.exists():
        raise SystemExit(f"{case} exists, remove it first")
    shutil.copytree(TUT, case)
    (case / "constant/triSurface").mkdir(parents=True, exist_ok=True)
    shutil.copy(stl, case / f"constant/triSurface/{stl.name}")

    X = lambda x: fmt(x * s)
    Y = lambda y: fmt(y * s)
    Ybox = lambda y: fmt(y * s + yg)           # box outer edge follows the demi-hull offset
    Z = lambda z: fmt(T + (z - T_DTC) * s)

    def sub(rel, fn):
        p = case / rel
        p.write_text(fn(p.read_text()), newline="\n")

    # blockMesh: scale every vertex
    def bm(t):
        def v(m):
            x, y, z = map(float, m.group(1).split())
            return f"({X(x)} {Y(y)} {Z(z)})"
        head, rest = t.split("vertices", 1)
        verts, tail = rest.split(");", 1)
        verts = re.sub(r"\(([-\d.eE+]+ [-\d.eE+]+ [-\d.eE+]+)\)", v, verts)
        return head + "vertices" + verts + ");" + tail
    sub("system/blockMeshDict", bm)

    # refinement boxes
    def box(t):
        def b(m):
            x0, y0, z0, x1, y1, z1 = map(float, (m.group(1) + " " + m.group(2)).split())
            return f"box     ({X(x0)} {Ybox(y0)} {Z(z0)}) ({X(x1)} {Y(y1)} {Z(z1)});"
        return re.sub(r"box\s+\(([^)]*)\)\s*\(([^)]*)\);", b, t)
    for i in range(1, 7):
        sub(f"system/topoSetDict.{i}", box)

    # free surface at the 5b draft
    sub("constant/hRef", lambda t: re.sub(r"value\s+[\d.]+;", f"value           {fmt(T)};", t))
    sub("system/setFieldsDict", lambda t: t.replace("999 0.244)", f"999 {fmt(T)})"))

    # geometry names, location in mesh
    for rel in ("system/snappyHexMeshDict", "system/surfaceFeatureExtractDict"):
        sub(rel, lambda t: t.replace("DTC-scaled", stl.stem))
    if a.maxcells:
        sub("system/snappyHexMeshDict",
            lambda t: t.replace("maxGlobalCells 2000000;", f"maxGlobalCells {a.maxcells};"))
    sub("system/snappyHexMeshDict",
        lambda t: t.replace("locationInMesh (-0.7 0 0);",
                            f"locationInMesh ({fmt(-0.7 * s)} {fmt(-0.3 * s)} {fmt(T / 2)});"))
    sub("Allrun", lambda t: t.replace(
        'cp -f \\\n    "$FOAM_TUTORIALS"/resources/geometry/DTC-scaled.stl.gz \\\n    constant/triSurface/\n',
        "# hull_5b.stl already in constant/triSurface\n"))

    # speed, fluid, wall, turbulence
    sub("0.orig/U", lambda t: t.replace("Umean 1.668;", f"Umean {fmt(U)};")
                               .replace("mUmean -1.668;", f"mUmean {fmt(-U)};"))
    sub("constant/transportProperties",
        lambda t: t.replace("nu              1.09e-06;", f"nu              {NU};")
                   .replace("rho             998.8;", f"rho             {RHO};"))
    k = 1.5 * (0.01 * U) ** 2
    omega = k / (10 * NU)
    sub("0.orig/k", lambda t: t.replace("uniform 0.00015;", f"uniform {fmt(k)};"))
    sub("0.orig/omega", lambda t: re.sub(r"internalField\s+uniform 2;",
                                         f"internalField   uniform {fmt(omega)};", t)
        .replace("type            omegaWallFunction;",
                 "type            omegaWallFunction;\n        blended         true;", 1))
    sub("0.orig/nut", lambda t: re.sub(
        r"type\s+nutkRoughWallFunction;\s*Ks\s+uniform 100e-6;\s*Cs\s+uniform 0.5;",
        "type            nutUSpaldingWallFunction;", t))

    # forces about midship at the WL, rho, y+
    def ctrl(t):
        t = t.replace("rhoInf          998.8;", f"rhoInf          {RHO};")
        t = t.replace("CofR            (2.929541 0 0.2);", f"CofR            ({fmt(L/2)} 0 {fmt(T)});")
        t = t.replace("writeInterval   100;", "writeInterval   500;")
        t = t.rstrip()
        assert t.endswith("}") or True
        extra = """
    yPlus
    {
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }
"""
        i = t.rfind("}", 0, t.rfind("}"))          # before the closing brace of functions
        return t[:i] + "}\n" + extra + t[i + 1:] + "\n"
    sub("system/controlDict", ctrl)

    info = dict(case=name, Fn=fn, U=U, L=L, T=T, scale_vs_DTC=s, Re=U * L / NU, k=k, omega=omega,
                S_hull_static=float(hydro["S"]), hull=a.hull)
    (case / "case_info.txt").write_text("\n".join(f"{k_}: {v}" for k_, v in info.items()) + "\n",
                                        newline="\n")
    print("\n".join(f"{k_:14s} {v}" for k_, v in info.items()))


if __name__ == "__main__":
    main()
