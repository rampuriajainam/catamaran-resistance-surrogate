"""
Grid convergence index for the Molland 5b three-mesh resistance study (Fn 0.30).

    python gci.py                                  # default meshes, writes gci_fn030.csv
    python gci.py FINE MEDIUM COARSE [--n N1 N2 N3] [--csv out.csv]
    python gci.py --selftest                       # Celik et al. 2008 worked example

Method: Celik et al. (2008), J. Fluids Eng. 130, 078001 (unequal refinement ratios).
h_i ~ N_i^(-1/3) in 3-D (same domain volume). Iterative uncertainty is taken from the
last 500 iterations of the force history. Drag is the full hull: -2*Fx (half-hull run).

Note: reads/writes the OpenFOAM run folders in WSL (Ubuntu-22.04, /root/runs); needs the CFD runs.
oot
uns); needs the CFD runs.
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_tank import RUNS, RHO, read_info, read_forces

HERE = Path(__file__).parent
DEFAULT_CASES = ("molland5b_fn030_fine", "molland5b_fn030_sp", "molland5b_fn030_coarse")
DEFAULT_N = (2524181, 902281, 315597)
TANK_CT_FN030 = 6.840          # x1000, fallback if the csv cannot be read
U_D_PCT = 2.0                  # assumed, not given by Molland
N_ITER_WINDOW = 500


# ---------------------------------------------------------------- GCI core
def gci_core(h1, h2, h3, phi1, phi2, phi3):
    """Celik 2008 procedure. h1 < h2 < h3 (fine, medium, coarse). Returns a dict."""
    r21, r32 = h2 / h1, h3 / h2
    eps21, eps32 = phi2 - phi1, phi3 - phi2
    out = dict(phi1=phi1, phi2=phi2, phi3=phi3, r21=r21, r32=r32,
               eps21=eps21, eps32=eps32)
    nan = float("nan")
    if eps21 == 0 or eps32 == 0:
        out.update(R=nan, convergence="undefined (zero difference)", p=nan, phi_ext21=nan,
                   e_a21=nan, e_ext21=nan, gci_fine21=nan, gci_cons=nan, p_cons=nan,
                   U_range=nan, iters=0)
        return out

    s = np.sign(eps32 / eps21)
    R = eps21 / eps32
    if R >= 1:
        conv = "divergent"
    elif R > 0:
        conv = "monotone"
    else:
        conv = "oscillatory"

    # fixed-point iteration for the apparent order
    p, n_it = 2.0, 0
    try:
        for n_it in range(1, 201):
            q = np.log((r21 ** p - s) / (r32 ** p - s))
            p_new = abs(np.log(abs(eps32 / eps21)) + q) / np.log(r21)
            if abs(p_new - p) < 1e-8:
                p = p_new
                break
            p = p_new
        else:
            conv += " (p iteration not converged)"
    except (ValueError, ZeroDivisionError, FloatingPointError):
        p = nan
    if not np.isfinite(p):
        p = nan

    if np.isfinite(p) and r21 ** p != 1:
        phi_ext = (r21 ** p * phi1 - phi2) / (r21 ** p - 1)
        e_ext = abs((phi_ext - phi1) / phi_ext)
        gci = 1.25 * abs((phi1 - phi2) / phi1) / (r21 ** p - 1)
    else:
        phi_ext = e_ext = gci = nan
    e_a = abs((phi1 - phi2) / phi1)

    # conservative variant: Fs = 3, p limited to [0.5, 2]
    need_cons = (conv.startswith(("oscillatory", "divergent"))
                 or not np.isfinite(p) or p > 3 or p < 0.5)
    p_cons = gci_cons = nan
    if need_cons:
        p_cons = float(np.clip(p, 0.5, 2.0)) if np.isfinite(p) else 0.5
        gci_cons = 3.0 * e_a / (r21 ** p_cons - 1)
    U_range = 0.5 * (max(phi1, phi2, phi3) - min(phi1, phi2, phi3))

    out.update(R=R, convergence=conv, p=p, phi_ext21=phi_ext, e_a21=e_a, e_ext21=e_ext,
               gci_fine21=gci, gci_cons=gci_cons, p_cons=p_cons, U_range=U_range, iters=n_it)
    return out


def selftest():
    """Celik et al. 2008 worked example: 2-D, h = N^(-1/2)."""
    N1, N2, N3 = 18000, 8000, 4500
    res = gci_core(N1 ** -0.5, N2 ** -0.5, N3 ** -0.5, 6.063, 5.972, 5.863)
    print("Self-test: Celik et al. 2008 worked example (2-D, h = N^-1/2)")
    rows = [("r21", res["r21"], 1.5, 0.02), ("r32", res["r32"], 1.333, 0.02),
            ("p", res["p"], 1.53, 0.03), ("phi_ext21", res["phi_ext21"], 6.1685, 0.002),
            ("e_a21 (%)", 100 * res["e_a21"], 1.5, 0.05),
            ("e_ext21 (%)", 100 * res["e_ext21"], 1.7, 0.1),
            ("GCI_fine21 (%)", 100 * res["gci_fine21"], 2.2, 0.1)]
    ok = True
    print(f"  convergence: {res['convergence']}, fixed-point iterations: {res['iters']}")
    print(f"  {'quantity':<16}{'computed':>10}{'expected':>10}   check")
    for name, got, exp, tol in rows:
        good = abs(got - exp) <= tol
        ok &= good
        print(f"  {name:<16}{got:>10.4f}{exp:>10.4f}   {'ok' if good else 'FAIL'}")
    print("  PASS" if ok else "  FAIL")
    return ok


# ---------------------------------------------------------------- iterative check
def drag_series(d):
    return {"total drag (N)": (d.it.values, -2 * d.Fx.values),
            "pressure drag (N)": (d.it.values, -2 * d.px.values),
            "viscous drag (N)": (d.it.values, -2 * d.vx.values)}


def iterative(it, y):
    """value (last 20 % mean), drift and half-range over last 500 iterations, U_I."""
    value = y[it >= it.max() * 0.8].mean()
    m = it > it.max() - N_ITER_WINDOW
    t, v = it[m], y[m]
    slope = np.polyfit(t, v, 1)[0]
    drift = abs(slope) * N_ITER_WINDOW
    half_pp = 0.5 * (v.max() - v.min())
    return value, drift, half_pp, max(drift, half_pp)


def tank_ct(Fn):
    try:
        tank = pd.read_csv(HERE.parents[1] / "data" / "molland1994_all.csv")
        tank = tank[(tank.model == "5b") & (tank.S_L.isna())].sort_values("Fn")
        return float(np.interp(Fn, tank.Fn, tank.Ct_x1000))
    except Exception:
        return TANK_CT_FN030


# ---------------------------------------------------------------- main run
def run(cases, Ns, csv_path):
    h = [n ** (-1.0 / 3.0) for n in Ns]
    data, infos = [], []
    for c in cases:
        infos.append(read_info(c))
        data.append(read_forces(c))
    Fn = infos[0]["Fn"]

    # per-case, per-quantity: value and iterative stats
    names = ["total drag (N)", "pressure drag (N)", "viscous drag (N)", "C_T x1000"]
    stats = {n: [] for n in names}
    for d, info in zip(data, infos):
        q = 0.5 * RHO * info["U"] ** 2 * info["S_hull_static"]
        for n, (it, y) in drag_series(d).items():
            stats[n].append(iterative(it, y))
        it, y = drag_series(d)["total drag (N)"]
        v, dr, hp, ui = iterative(it, y)
        k = 1000 / q
        stats["C_T x1000"].append((v * k, dr * k, hp * k, ui * k))

    labels = ["fine", "medium", "coarse"]
    print("Meshes: " + ", ".join(f"{l} {c} (N={n}, h={hh:.5f})"
                                 for l, c, n, hh in zip(labels, cases, Ns, h)))
    print("\nIterative check, last %d iterations" % N_ITER_WINDOW)
    print(f"  {'quantity':<19}{'mesh':<8}{'value':>11}{'drift':>11}{'half_pp':>11}{'U_I':>11}")
    for n in names:
        for l, s in zip(labels, stats[n]):
            print(f"  {n:<19}{l:<8}{s[0]:>11.5f}{s[1]:>11.5f}{s[2]:>11.5f}{s[3]:>11.5f}")

    rows, results = [], {}
    for n in names:
        phis = [s[0] for s in stats[n]]
        r = gci_core(h[0], h[1], h[2], *phis)
        ui_fine = stats[n][0][3]
        ratio = ui_fine / abs(r["eps21"]) if r["eps21"] != 0 else float("nan")
        r["ui_ratio"] = ratio
        results[n] = r
        notes = []
        if r["convergence"] != "monotone":
            notes.append(r["convergence"])
        if np.isfinite(r["p"]) and (r["p"] > 3 or r["p"] < 0.5):
            notes.append(f"p={r['p']:.2f} outside [0.5, 3]")
        if np.isfinite(r["gci_cons"]):
            notes.append(f"conservative GCI (Fs=3, p={r['p_cons']:.2f}) = {100*r['gci_cons']:.2f} %")
        if r["convergence"].startswith("oscillatory"):
            notes.append(f"range-based U = {r['U_range']:.5g}")
        notes.append(f"U_I/|eps21| = {ratio:.2f}" + (" (>0.2)" if ratio > 0.2 else ""))
        rows.append(dict(quantity=n, phi1=r["phi1"], phi2=r["phi2"], phi3=r["phi3"],
                         r21=r["r21"], r32=r["r32"], R=r["R"], convergence=r["convergence"],
                         p=r["p"], phi_ext21=r["phi_ext21"], e_a21_pct=100 * r["e_a21"],
                         e_ext21_pct=100 * r["e_ext21"], GCI_fine21_pct=100 * r["gci_fine21"],
                         notes="; ".join(notes)))

    print("\nGCI (Celik 2008), phi1 = fine, phi2 = medium, phi3 = coarse")
    print(f"  r21 = {results[names[0]]['r21']:.4f}, r32 = {results[names[0]]['r32']:.4f}")
    print(f"  {'quantity':<19}{'phi1':>10}{'phi2':>10}{'phi3':>10}{'R':>8}  {'conv.':<12}"
          f"{'p':>6}{'phi_ext':>10}{'e_a%':>7}{'e_ext%':>8}{'GCI%':>7}")
    for n in names:
        r = results[n]
        print(f"  {n:<19}{r['phi1']:>10.4f}{r['phi2']:>10.4f}{r['phi3']:>10.4f}{r['R']:>8.3f}  "
              f"{r['convergence'].split(' (')[0]:<12}{r['p']:>6.2f}{r['phi_ext21']:>10.4f}"
              f"{100*r['e_a21']:>7.2f}{100*r['e_ext21']:>8.2f}{100*r['gci_fine21']:>7.2f}")
    print("\nNotes per quantity")
    for n in names:
        r = results[n]
        print(f"  {n}")
        if np.isfinite(r["gci_cons"]):
            print(f"    conservative GCI: Fs = 3, p capped to [0.5, 2] -> p = {r['p_cons']:.2f}, "
                  f"GCI = {100*r['gci_cons']:.2f} %")
        if r["convergence"].startswith("oscillatory"):
            print(f"    oscillatory: range-based U = 0.5*(max-min) = {r['U_range']:.5g} "
                  f"({100*r['U_range']/abs(r['phi1']):.2f} % of fine)")
        flag = "  ** > 0.2: iterative error not negligible **" if r["ui_ratio"] > 0.2 else ""
        print(f"    U_I(fine)/|eps21| = {r['ui_ratio']:.3f}{flag}")

    # validation on C_T
    r = results["C_T x1000"]
    ct_tank = tank_ct(Fn)
    ct_cfd = r["phi1"]
    E = (ct_tank - ct_cfd) / ct_tank * 100
    gci_pct = 100 * (r["gci_cons"] if np.isfinite(r["gci_cons"]) else r["gci_fine21"])
    gci_src = "conservative (Fs=3)" if np.isfinite(r["gci_cons"]) else "standard (Fs=1.25)"
    ui_pct = 100 * stats["C_T x1000"][0][3] / abs(ct_cfd)
    U_SN = float(np.hypot(gci_pct, ui_pct))
    U_V = float(np.hypot(U_SN, U_D_PCT))
    print(f"\nValidation, C_T x1000 at Fn {Fn}")
    print(f"  tank {ct_tank:.3f}, CFD fine {ct_cfd:.3f}, E = {E:+.2f} %")
    print(f"  GCI used: {gci_pct:.2f} % [{gci_src}], iterative U_I = {ui_pct:.2f} %")
    print(f"  U_SN = {U_SN:.2f} %, U_D = {U_D_PCT:.1f} % (assumed, not given by Molland), "
          f"U_V = {U_V:.2f} %")
    print(f"  |E| = {abs(E):.2f} % {'>' if abs(E) > U_V else '<='} U_V = {U_V:.2f} %  ->  "
          + ("|E| > U_V: modelling error not resolved by the uncertainty estimate"
             if abs(E) > U_V else "|E| <= U_V: comparison within validation uncertainty"))

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", help="fine medium coarse case names (in RUNS)")
    ap.add_argument("--n", nargs=3, type=int, metavar=("N1", "N2", "N3"),
                    help="cell counts fine medium coarse")
    ap.add_argument("--csv", default=str(HERE / "gci_fn030.csv"))
    ap.add_argument("--selftest", action="store_true", help="run Celik 2008 worked example")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    cases = tuple(a.cases) if a.cases else DEFAULT_CASES
    if len(cases) != 3:
        ap.error("give exactly three case names (fine medium coarse)")
    Ns = tuple(a.n) if a.n else (DEFAULT_N if cases == DEFAULT_CASES else None)
    if Ns is None:
        ap.error("--n N1 N2 N3 is required with custom cases")
    run(cases, Ns, a.csv)


if __name__ == "__main__":
    main()
