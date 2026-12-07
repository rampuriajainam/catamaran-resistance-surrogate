"""
Turn a fixed-attitude 5b case into one that is free to sink and trim (DTCHullMoving recipe).

    python make_free_case.py molland5b_fn050          -> /root/runs/molland5b_fn050_free

What changes compared with the fixed case:
* transient Euler time stepping with PIMPLE (2 outer correctors) instead of local time stepping;
  fvSolution is taken from the DTCHullMoving tutorial as it is
* rigid-body mesh motion: heave (Pz) and pitch (Ry) free, everything else held
* mass = rho * V / 2 (half hull on the symmetry plane; mass_body from the hydro file for a
  catamaran demi-hull), centre of gravity at the LCB
  and at waterline height (the tow force acts through the CoG in the CFD, so this is
  where the "tow point" sits)
* pitch radius of gyration 0.25 L, the usual value for a slender model
* the dampers, inner/outer motion distances and time limits are the tutorial values
  scaled from the DTC model to this hull (mass, length and Froude time)
The mesh is the fixed case's mesh; the run itself starts from the fixed case's converged
flow (mapped in run_free.sh), so only the motion has to settle.

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import sys
import shutil
from pathlib import Path

import pandas as pd

RUNS = Path(r"\\wsl.localhost\Ubuntu-22.04\root\runs")
TUT = Path(r"\\wsl.localhost\Ubuntu-22.04\usr\lib\openfoam\openfoam2112\tutorials"
           r"\multiphase\interFoam\RAS\DTCHullMoving")
HERE = Path(__file__).parent
RHO = 999.1

# DTCHullMoving tutorial values (half model, L = 5.976 m)
DTC_L, DTC_MASS = 5.976, 412.73
DTC_TRANS_DAMP, DTC_ROT_DAMP = 8596.0, 11586.0
DTC_INNER, DTC_OUTER = 0.3, 1.0
DTC_END, DTC_MAXDT = 35.0, 0.05


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "molland5b_fn050"
    src, dst = RUNS / base, RUNS / f"{base}_free"
    hull = "hull_5b"                           # hull folder recorded by make_case.py
    for line in (src / "case_info.txt").read_text().splitlines():
        if line.startswith("hull:"):
            hull = line.split(":", 1)[1].strip()
    hyd = pd.read_csv(next((HERE / hull).glob("hydro*.csv")), index_col=0).iloc[:, 0]
    L, B, T, V = hyd["L"], hyd["B"], hyd["T"], hyd["V"]

    if dst.exists():
        shutil.rmtree(dst)
    skip = shutil.ignore_patterns("processor*", "postProcessing", "log.*", "[1-9]*", "0")
    shutil.copytree(src, dst, ignore=skip)

    s = L / DTC_L                              # length ratio
    # body inside the half domain: half a monohull, or one whole demi-hull of a catamaran
    mass = float(hyd["mass_body"]) if "mass_body" in hyd else RHO * V / 2
    yg = float(hyd["yG"]) if "yG" in hyd else 0.0
    m_ratio = mass / DTC_MASS
    t_ratio = s ** 0.5                         # Froude time scaling
    xg = L / 2 + hyd["LCB_pct"] / 100 * L        # x = 0 at the transom
    zg = T
    iyy = mass * (0.25 * L) ** 2
    ixx = mass * (0.4 * B) ** 2
    c_trans = DTC_TRANS_DAMP * m_ratio / t_ratio          # N/(m/s)
    c_rot = DTC_ROT_DAMP * m_ratio * s ** 2 / t_ratio     # N m/(rad/s)

    # numerics: transient scheme and the tutorial's fvSolution
    sch = (dst / "system/fvSchemes").read_text()
    (dst / "system/fvSchemes").write_text(sch.replace("localEuler", "Euler"))
    shutil.copy(TUT / "system/fvSolution", dst / "system/fvSolution")

    # boundary conditions that differ in the moving tutorial
    u = (dst / "0.orig/U").read_text()
    if "tangentialVelocity" not in u:
        u = u.replace("type            pressureInletOutletVelocity;",
                      "type            pressureInletOutletVelocity;\n"
                      "        tangentialVelocity $internalField;", 1)
    (dst / "0.orig/U").write_text(u)
    om = (dst / "0.orig/omega").read_text()
    if "blended" not in om:
        om = om.replace("type            omegaWallFunction;",
                        "type            omegaWallFunction;\n        blended         true;", 1)
    (dst / "0.orig/omega").write_text(om)

    # time control
    end = round(10.0, 3)                       # starts from converged flow; 10 s is ~25 heave periods
    cd = (dst / "system/controlDict").read_text()
    cd = (cd.replace("endTime         4000;", f"endTime         {end};")
            .replace("deltaT          1;", "deltaT          0.0001;")
            .replace("writeControl    timeStep;", "writeControl    adjustable;", 1)
            .replace("writeInterval   500;", "writeInterval   1;"))
    cd = cd.replace("runTimeModifiable yes;",
                    "runTimeModifiable yes;\n\nadjustTimeStep  yes;\n\nmaxCo           25;\n\n"
                    f"maxAlphaCo      15;\n\nmaxDeltaT       {DTC_MAXDT * t_ratio:.4f};", 1)
    (dst / "system/controlDict").write_text(cd)

    dyn = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      dynamicMeshDict;
}}

dynamicFvMesh   dynamicMotionSolverFvMesh;
motionSolverLibs (rigidBodyMeshMotion);
motionSolver    rigidBodyMotion;
report          on;

solver
{{
    type Newmark;
}}

accelerationRelaxation 0.4;

bodies
{{
    hull
    {{
        type            rigidBody;
        parent          root;
        centreOfMass    (0 0 0);
        mass            {mass:.5f};
        inertia         ({ixx:.6f} 0 0 {iyy:.6f} 0 {iyy:.6f});
        transform       (1 0 0 0 1 0 0 0 1) ({xg:.5f} {yg:.5f} {zg:.5f});
        joint
        {{
            type    composite;
            joints
            (
                {{ type Pz; }}
                {{ type Ry; }}
            );
        }}
        patches         (hull);
        innerDistance   {DTC_INNER * s:.4f};
        outerDistance   {DTC_OUTER * s:.4f};
    }}
}}

restraints
{{
    translationDamper
    {{
        type linearDamper;
        body hull;
        coeff {c_trans:.3f};
    }}
    rotationDamper
    {{
        type sphericalAngularDamper;
        body hull;
        coeff {c_rot:.4f};
    }}
}}
"""
    (dst / "constant/dynamicMeshDict").write_text(dyn)

    info = (dst / "case_info.txt").read_text().replace(f"case: {base}",
                                                       f"case: {base}_free")
    info += f"mass_half: {mass}\nxG: {xg}\nzG: {zg}\nIyy_half: {iyy}\n"
    (dst / "case_info.txt").write_text(info)
    print(info)
    print(f"dampers {c_trans:.2f} N/(m/s), {c_rot:.3f} N m/(rad/s); "
          f"inner/outer {DTC_INNER*s:.3f}/{DTC_OUTER*s:.3f} m")


if __name__ == "__main__":
    main()
