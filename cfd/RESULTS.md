# Molland 5b validation: interFoam vs tank

Hull rebuilt from the Molland et al. (1994) body plan (`digitise/`, `build_hull_5b.py`), half domain on the
DTCHull recipe, 902k cells, k-omega SST, water at 15 C. C_T is taken on the rebuilt hull's own static wetted
area (0.2884 m2, 4.5 % above Table II), against the tank C_T for the 5b monohull.

| Case | Wall function | Attitude | Drag, full hull (N) | pressure / viscous (N) | C_T x1000 | tank | error |
|---|---|---|---|---|---|---|---|
| Fn 0.3 | nutk | fixed | 1.243 | 0.514 / 0.729 | 6.107 | 6.840 | -10.7 % |
| Fn 0.3 | Spalding | fixed | 1.291 | 0.506 / 0.785 | 6.341 | 6.840 | -7.3 % |
| Fn 0.4 | Spalding | fixed | 2.098 | 0.815 / 1.283 | 5.798 | 7.483 | -22.5 % |
| Fn 0.4 | Spalding | free sinkage + trim | 2.372 | 1.046 / 1.326 | 6.557 | 7.483 | -12.4 % |
| Fn 0.5 | Spalding | fixed | 3.030 | 1.163 / 1.867 | 5.359 | 7.317 | -26.8 % |
| Fn 0.5 | Spalding | free sinkage + trim | 3.609 | 1.648 / 1.961 | 6.383 | 7.317 | -12.8 % |
| Fn 0.8 | Spalding | fixed | 6.222 | 1.928 / 4.294 | 4.299 | 5.482 | -21.6 % |
| Fn 0.8 | Spalding | free sinkage + trim | 6.631 | 2.169 / 4.462 | 4.582 | 5.482 | -16.4 % |

![C_T vs Fn](figures/ct_vs_fn.png)

Free runs (`motion_history.py`, `balance.py`):

* Fn 0.4: sinkage 3.13 mm (4.4 % of draft), trim 0.40 deg bow up; 8 s of physical time.
* Fn 0.5: sinkage of the CoG 4.75 mm (6.6 % of draft), trim 0.95 deg bow up.
* Fn 0.8: sinkage 0.08 mm (essentially none: the hull has started to lift), trim 1.36 deg bow up; the Fn 0.8 free run was 6 s of physical time.
* In both, vertical force and pitch moment balance to within 0.02 N and 0.02 N m at the end.

## What the runs show

* **Wall function.** With `nutkWallFunction` the pressure drag at Fn 0.3 matched the tank residual
  (C_T - C_F,ITTC) almost exactly, 0.514 vs 0.513 N, and the whole gap was friction. Mean hull y+ was about
  12, where nutk switches to its laminar branch. Spalding's law covers the buffer layer and raised the viscous
  drag by 8 %. All cases now use it (`make_case.py`).
* **Sinkage and trim matter from Fn 0.5 up.** Held at the static attitude, the Fn 0.5 hull carried 8.6 N less
  than its weight and a -4 N m pitch moment. Letting it sink and trim (`make_free_case.py`, DTCHullMoving
  recipe) raised the drag by 19 % and halved the error. At Fn 0.8 the fixed hull was 6.6 N short of its weight with a
  -6.7 N m pitch moment, and freeing it raised the drag by 7 % (error -21.6 % to -16.4 %).
* **Still under the tank.** This holds at all three speeds, and the viscous C_F stays roughly 10 % under
  ITTC-57 across the range. Candidates: the
  wall resolution (y+ 12 to 18 is awkward for any wall function), mesh resolution, the flat bow face at
  station 10 in the rebuilt hull, and turbulence stimulators on the tank models. The mesh study below
  rules out mesh resolution as the main cause at Fn 0.3.

## Mesh study (Fn 0.3, fixed, Spalding)

Base blockMesh divisions scaled by 1/sqrt2 and sqrt2; refinement boxes and snappy levels unchanged.
Effective ratios from cell counts: r21 = 1.409, r32 = 1.419. Coarse and fine started from the medium flow.

| Mesh | Cells | Layers (cover / avg / thick.) | Total (N) | Pressure (N) | Viscous (N) | C_T x1000 |
|---|---|---|---|---|---|---|
| Coarse | 315,597 | 95.4 % / 2.54 / 83 % | 1.217 | 0.514 | 0.703 | 5.979 |
| Medium | 902,281 | 97.5 % / 2.69 / 88 % | 1.291 | 0.506 | 0.785 | 6.341 |
| Fine | 2,524,181 | 98.9 % / 2.77 / 92 % | 1.284 | 0.481 | 0.803 | 6.310 |

* **Viscous drag converges monotonically** (R = 0.23), extrapolated 0.810 N, GCI_fine 0.9 %. Part of this
  trend is the wall treatment, not only discretisation: layers get thinner with the mesh, so y+ falls through
  the buffer region where Spalding's law is used.
* **Pressure drag keeps falling** (R = 3.2, not in the asymptotic range) and on the fine mesh it oscillates
  slowly, about +-0.017 N with a period of a few hundred iterations, so the fine value is a 700-iteration mean.
* **Total drag is oscillatory** (R = -0.09): medium and fine agree to 0.5 %, which is inside the fine mesh's
  own iterative scatter, so the formal GCI (1.5 % even with Fs = 3) is optimistic. The range over the three
  meshes, 2.9 % of the fine value, is the honest numerical uncertainty.
* **Validation (ITTC 7.5-03-01-01):** E = 7.7 % (tank 6.840, fine 6.310). U_SN = sqrt(2.9^2 + 1.3^2) = 3.2 %
  (mesh range + iterative), U_D = 2 % assumed (Molland give none), U_V = 3.8 %. |E| is about twice U_V, so the
  shortfall at Fn 0.3 is modelling error, not mesh error. Remaining suspects: the rebuilt geometry (flat bow
  face, transom), the wall-function treatment of friction, and turbulence stimulation on the tank models.

`gci.py` does the Celik et al. (2008) procedure and writes `gci_fn030.csv`.

## Assumptions in the free case

* Mass rho V / 2 (half hull), CoG at the LCB and at waterline height. The CFD restrains surge at the CoG, so
  this is effectively the tow point. Molland do not state the tow height; it changes the trim a little.
* Pitch radius of gyration 0.25 L; dampers and motion zones scaled from the DTCHullMoving tutorial.
* Started from the converged fixed-attitude flow and run for 10 s (Fn 0.5) or 6 s (Fn 0.8) of physical time.

## Scripts

* `make_case.py --fn X` builds a fixed case; `wsl/mesh_case.sh` meshes it; `wsl/run_case.sh` runs it (WSL).
* `make_free_case.py <case>` turns a fixed case into a free one; `wsl/run_free.sh <free> <fixed>` maps the fixed
  case's converged flow onto it and runs.
* `compare_tank.py <case>` prints the tank comparison and saves the force history.
* `plot_ct_fn.py` plots C_T vs Fn, CFD against the tank curve (`figures/ct_vs_fn.png`).
* `motion_history.py` plots the sinkage, trim and drag history of a free run.
* `balance.py` checks the vertical force and pitch moment balance of a run.

## Overnight runs (5 Dec 2026)

| Case | Drag, full boat (N) | C_T x10^3 | C_T / C_F |
|---|---|---|---|
| 5b monohull, Fn 0.15, fixed | 0.317 | 6.23 | 1.28 (Molland Table III 1+k: 1.26) |
| Design hull catamaran, 1.5 m/s (Fn 0.36), fixed | 5.40 | 5.56 | 1.42 |
| Design hull catamaran, 1.5 m/s, free | 6.44 | 6.63 | 1.69 |

Free run: sinkage 5.4 mm, trim 0.56 deg bow up, lift = weight at the end. GP 8.16 N, Maxsurf 8.08 N.
With the 5b free-run bias (CFD 12-16 % low) the CFD estimate is 7.3-7.7 N, so the GP is 6-11 % high. Plot: `three_way.py` -> `figures/three_way_cat.png`.

## Form-factor study (`../src/form_factor_study.py`)

GP retrained on the wave part C_W = C_T - (1+beta k) C_F (Molland Table III per hull and spacing),
then Delft 372 predicted as C_W,GP + (1+k_D) C_F. Mean C_T error, S/L 0.2-0.3, Fr >= 0.2:

| Variant | 1+k_D | Fr 0.20-0.35 | Fr 0.40-0.60 | Fr 0.65-0.80 | All |
|---|---|---|---|---|---|
| A baseline (GP on C_R) | - | +51 % | +18 % | +10 % | +26 % |
| B1 Molland k (fit of Table III) | 1.45 | +45 % | +14 % | +6 % | +21 % |
| B3 CFD monohull k, beta = 1 | 1.28 | +32 % | +6 % | -3 % | +11 % |
| B2 Delft's own Fr 0.10-0.15 points | 0.97 | +7 % | -9 % | -21 % | -8 % |

Reading: Reynolds scaling alone (B1) moves little. Most of the gap follows the form factor.
Delft's low-speed C_T sits at or below the ITTC-57 line (1+k < 1), likely laminar flow at Re ~ 1.5e6,
so B2 over-corrects at high speed. The true Delft form factor lies between ~1.0 and 1.28, well below
Molland's catamaran 1.45. LOCO on C_W: R2 0.976 (C_R: 0.986), so the split costs little in-sample.

## Design hull, four speeds, free sinkage + trim (6-7 Dec 2026)

| U (m/s) | Fn | CFD free (N) | CFD / 0.86 (N) | GP (N) | Maxsurf (N) | trim (deg) |
|---|---|---|---|---|---|---|
| 1.05 | 0.25 | 2.31 | 2.68 | 3.59 | 4.18 | - |
| 1.50 | 0.36 | 6.44 | 7.49 | 8.16 | 8.08 | 0.56 |
| 2.10 | 0.50 | 16.98 | 19.74 | 19.69 | 19.69 | - |
| 2.94 | 0.70 | 24.90 | 28.95 | ~27.4 | ~29.6 | 2.50 |

Fn 0.7 free stopped at t = 5.05 s; drag flat at 24.9 N from 3.5 s. GP error vs corrected CFD:
+34 % / +9 % / 0 % / -5 %: largest at low speed, the same form-factor signature as Delft 372.

## Multi-fidelity GP (`multi_fidelity.py`)

C_T,HF = rho C_T,GP + delta(Fn), delta a GP (RBF), rho by marginal likelihood: rho = 0.93.
The curve follows the CFD points and its 2-sigma band covers them (`figures/multi_fidelity_cat.png`).
Leave-one-speed-out with 4 points: mean |err| 14.1 % (MF) vs 12.0 % (GP alone). With 4 points,
holding one out is mostly extrapolation (Fn 0.25 and 0.7 sit at the ends), so this does not show
a gain; a form-factor-shaped correction (delta = dk C_F) did no better (16 %). More CFD speeds,
especially Fn 0.15-0.3, are what would make the correction testable.
Caveat: the 14 % bias is from 5b at Fn 0.4-0.8; at Fn 0.3 the fixed 5b run was only 7 % low,
so the Fn 0.25 corrected value may be high by a few per cent.

## Low-speed runs on the design hull (7-8 Dec 2026)

| Case | Drag, full boat (N) | C_T x10^3 | C_T / C_F | motions |
|---|---|---|---|---|
| Fn 0.15, fixed (3000 its) | 0.771 | 4.49 | 0.96 | - |
| Fn 0.20, fixed | 1.332 | 4.36 | 0.99 | - |
| Fn 0.20, free (10 s) | 1.323 | 4.33 | 0.98 | 1.3 mm, 0.08 deg |
| Fn 0.30, fixed | 4.087 | 5.95 | 1.47 | - |
| Fn 0.30, free (8 s) | 3.980 | 5.80 | 1.43 | 3.6 mm, 0.34 deg |

CFD form factor of the design hull at Fn 0.15: 1 + beta k = 0.96 (5b monohull at Fn 0.15: 1.28; Molland
catamarans ~1.45). Pressure drag 0.08 C_F on the design hull against 0.32 C_F on 5b (immersed transom).

CFD bias now taken as speed-dependent (5b): ~0 % at Fn 0.15, 7.3 % at 0.3, 12.4 / 12.8 / 16.4 % at 0.4 / 0.5 / 0.8,
interpolated in Fn. This supersedes the flat 14 % used above.

Multi-fidelity GP with 7 points: rho = 0.91. Leave-one-speed-out mean |err| 5.8 % (MF) against 30.2 % (GP alone);
GP alone is +53 / +59 / +48 / +30 / +14 / +1 / -7 % at Fn 0.15 / 0.20 / 0.25 / 0.30 / 0.36 / 0.50 / 0.70.
