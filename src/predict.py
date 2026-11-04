"""
Predict calm-water resistance of YOUR catamaran with the trained GP (outputs/gp_model.joblib).

    C_T(your hull) = C_R(GP, size-independent) + C_F(ITTC-57 at your hull's Reynolds number)
    R_T = C_T * 0.5 * rho * V^2 * S_total          (S_total = wetted area of BOTH hulls)

Example:
    python src/predict.py --length 1.0 --LB 9 --BT 2 --mass 6 --spacing 0.30
    python src/predict.py --length 1.0 --LB 9 --BT 2 --mass 6 --spacing 0.30 --speeds 0.5 1 1.5 2 2.5
    python src/predict.py ... --wetted-area 0.27 --water salt

Arguments:
    --length       waterline length L [m]
    --LB, --BT     demi-hull length/beam and beam/draught
    --mass         TOTAL boat mass [kg] (both hulls + payload)
    --spacing      S/L, centreline-to-centreline hull separation divided by L
    --wetted-area  total wetted area of both hulls [m^2]; estimated from the series if omitted
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # repo root
G = 9.81
WATER = {"fresh": (999.1, 1.139e-6), "salt": (1025.9, 1.188e-6)}   # rho, nu at 15 C
CB_SERIES = 0.397

# Table II of Molland et al. (1994): (L_vol, B_T, wetted area per demi-hull [m^2]) at L = 1.6 m
SERIES = [(6.27, 2.0, 0.434), (7.40, 1.5, 0.348), (7.41, 2.0, 0.338), (7.39, 2.5, 0.340),
          (8.51, 1.5, 0.282), (8.50, 2.0, 0.276), (8.49, 2.5, 0.277),
          (9.50, 1.5, 0.240), (9.50, 2.0, 0.233), (9.50, 2.5, 0.234)]


def wetted_area_coeff(L_vol, B_T):
    """S / vol^(2/3) for one demi-hull, by linear fit over the Molland series."""
    a = np.array(SERIES)
    k = a[:, 2] * a[:, 0] ** 2 / 1.6 ** 2            # S / vol^(2/3)
    A = np.column_stack([np.ones(len(a)), a[:, 0], a[:, 1]])
    coef, *_ = np.linalg.lstsq(A, k, rcond=None)
    return coef @ [1, L_vol, B_T]


def ittc57(re):
    return 0.075 / (np.log10(re) - 2) ** 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=float, required=True)
    ap.add_argument("--LB", type=float, required=True)
    ap.add_argument("--BT", type=float, required=True)
    ap.add_argument("--mass", type=float, required=True)
    ap.add_argument("--spacing", type=float, required=True)
    ap.add_argument("--wetted-area", type=float)
    ap.add_argument("--speeds", type=float, nargs="+", help="speeds in m/s (default: Fn 0.2-1.0)")
    ap.add_argument("--water", choices=WATER, default="fresh")
    a = ap.parse_args()

    m = joblib.load(HERE / "outputs" / "gp_model.joblib")
    gp, scaler, bounds = m["gp"], m["scaler"], m["bounds"]
    rho, nu = WATER[a.water]

    L = a.length
    vol_demi = a.mass / rho / 2
    L_vol = L / vol_demi ** (1 / 3)
    B = L / a.LB
    T = B / a.BT
    Cb = vol_demi / (L * B * T)
    S_total = a.wetted_area or 2 * wetted_area_coeff(L_vol, a.BT) * vol_demi ** (2 / 3)

    print(f"\nHull: L = {L:.3f} m, B = {B * 1000:.1f} mm, T = {T * 1000:.1f} mm per demi-hull")
    print(f"      L/vol^(1/3) = {L_vol:.2f}   B/T = {a.BT:.2f}   S/L = {a.spacing:.2f}   "
          f"C_B = {Cb:.3f}")
    print(f"      wetted area (both hulls) = {S_total:.4f} m^2"
          f"{'' if a.wetted_area else '  (estimated from series; pass --wetted-area for your CAD value)'}")

    # --- range / similarity checks ------------------------------------------
    warn = []
    for name, val in [("L_vol", L_vol), ("B_T", a.BT), ("S_L", a.spacing)]:
        lo, hi = bounds[name]
        if not lo - 1e-9 <= val <= hi + 1e-9:
            warn.append(f"{name} = {val:.2f} is OUTSIDE the training range [{lo:.2f}, {hi:.2f}] "
                        f"-> extrapolation, treat results with caution")
    if abs(Cb - CB_SERIES) > 0.05:
        warn.append(f"C_B = {Cb:.3f} differs from the series C_B = {CB_SERIES} "
                    f"(check L/B, B/T, mass; or your hull is fuller/finer than the NPL forms)")
    for w in warn:
        print("  WARNING:", w)

    # --- predict ------------------------------------------------------------
    if a.speeds:
        V = np.array(a.speeds)
        Fn = V / np.sqrt(G * L)
    else:
        Fn = np.round(np.arange(0.20, 1.0001, 0.05), 3)
        V = Fn * np.sqrt(G * L)
    lo, hi = bounds["Fn"]
    X = np.column_stack([Fn, np.full_like(Fn, a.spacing), np.full_like(Fn, L_vol),
                         np.full_like(Fn, a.BT)])
    Cr, Cr_sd = gp.predict(scaler.transform(X), return_std=True)
    Cf = 1000 * ittc57(V * L / nu)
    Ct = Cr + Cf
    q = 0.5 * rho * V ** 2 * S_total / 1000
    R = Ct * q
    out = pd.DataFrame({
        "V_m/s": V, "V_knots": V / 0.5144, "Fn": Fn,
        "Cr_x1000": Cr, "Cf_x1000": Cf, "Ct_x1000": Ct,
        "R_total_N": R, "R_95%_band_N": 2 * Cr_sd * q, "P_eff_W": R * V,
        "in_range": (Fn >= lo - 1e-9) & (Fn <= hi + 1e-9),
    })
    pd.set_option("display.width", 140)
    print("\n" + out.round({"V_m/s": 3, "V_knots": 2, "Fn": 3, "Cr_x1000": 3, "Cf_x1000": 3,
                            "Ct_x1000": 3, "R_total_N": 3, "R_95%_band_N": 3,
                            "P_eff_W": 2}).to_string(index=False))
    print("\nR_95%_band_N = +/- 2 sigma GP uncertainty on R_total (C_R part only).")
    print("P_eff_W = effective (towing) power; shaft power ~ P_eff / 0.4-0.6 for small ASVs.")

    out_file = HERE / "outputs" / "my_hull_prediction.csv"
    out.to_csv(out_file, index=False, float_format="%.5f")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
