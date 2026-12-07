# Catamaran resistance surrogate

I needed drag numbers for a small catamaran ASV, and running CFD every time I changed the hull
was way too slow. So I trained a Gaussian Process on old towing tank data, tried to figure out how
much I can actually trust it, and then used it to pick the main dimensions of a hull.

<p align="center"><img src="docs/figures/hull_render.png" width="700"></p>

More detail: [docs/details.md](docs/details.md)

Quick summary:

- Trained on 666 towing tank points from Molland et al. (1994): 10 hulls, 4 hull spacings, Fn 0.2 to 1.0.
- On a hull shape it never saw during training it gets R² = 0.905, about 6% error. On another lab's
  catamaran (Delft 372) the trends are right but the drag comes out 10 to 50% too high.
- I wrote a hull generator and swept 270 designs. Length matters most, hull spacing helps up to
  S/L of about 0.3, B/T hardly matters.
- I rebuilt the best hull in Maxsurf. Hydrostatics match within 1 to 2%, and Maxsurf's drag is
  within 6% of the GP between 1.5 and 2.5 m/s. Low speed is the weak spot.
- I checked OpenFOAM against the tank on Molland's hull 5b (12 to 16% low with free sinkage and trim,
  mesh error ruled out), then ran the design hull at four speeds. The GP matches the corrected CFD at
  the hump and is 34% high at Fn 0.25.
- That low-speed gap, here and on Delft 372, traces back to the form factor: Molland's catamarans carry
  about 1.45 × C_F of viscous drag, and swapping in a CFD-based 1.28 cuts the Delft error from +26% to +11%.

## Data and model

Data is from Molland, Wellicome & Couser (1994), Ship Science Report 71, University of Southampton
([link](https://eprints.soton.ac.uk/46442/)). I typed the C_T tables in by hand from the scanned PDF
and dropped 14 copied monohull values, which leaves 666 points ([`data/data.csv`](data/data.csv)).
The GP takes Fn, S/L, L/∇^(1/3) and B/T and predicts the residuary coefficient C_R = C_T − C_F, so
model data can be reused for a boat of another length. It is a scikit-learn Matérn 5/2 GP with a
separate length scale per input and a noise term.

## Validation

Neighbouring points on a resistance curve are almost the same, so a random split would leak. I hide
a whole hull, refit without it, and predict it ([`src/validate_gp.py`](src/validate_gp.py)). That gives
R² = 0.905 and about 6.0% mean error (86% of points inside ±2σ). Worst case is hull 3b at around 16%.
Matérn 5/2 with a length scale per input worked best; a single shared length scale fails (R² 0.30).

<p align="center"><img src="docs/figures/parity_loco.png" width="600"></p>

## Delft 372 test

I tried the GP on Delft 372 (Broglia et al. 2014), read off a plot, with inputs inside the training range
([`src/external_delft372.py`](src/external_delft372.py)). The trends are right, but the drag is about +50% at
low speed and under 10% at high speed.

<p align="center"><img src="docs/figures/delft372_vs_gp.png" width="950"></p>

## Form-factor study

The baseline GP learns C_R = C_T - C_F, so the viscous excess k C_F sits inside C_R and is carried over to
any other hull. As a test I retrained it on the wave part C_W = C_T - (1 + beta k) C_F, using Molland's own
form factors (Table III, [`data/raw/molland1994_tableIII_form_factors.csv`](data/raw/molland1994_tableIII_form_factors.csv)),
and predicted Delft 372 as C_W + (1 + k) C_F with different choices of k
([`src/form_factor_study.py`](src/form_factor_study.py)). Mean C_T error, S/L 0.2 to 0.3, Fr 0.2 and up:

| Variant | 1 + k used for Delft | Fr 0.20 to 0.35 | Fr 0.40 to 0.60 | Fr 0.65 to 0.80 | All |
|---|---|---|---|---|---|
| A: baseline (GP on C_R) | - | +51% | +18% | +10% | +26% |
| B1: Molland k (fit of Table III) | 1.45 | +45% | +14% | +6% | +21% |
| B3: CFD monohull k, beta = 1 | 1.28 | +32% | +6% | -3% | +11% |
| B2: Delft's own Fr 0.10 to 0.15 points | 0.97 | +7% | -9% | -21% | -8% |

Reynolds scaling alone (B1) moves the error very little. The error follows the form factor. Delft's own
low-speed points sit at or below the ITTC line (1 + k < 1), which is probably laminar flow at Re around 1.5e6,
so B2 over-corrects at higher speed. The true Delft form factor is probably between 1.0 and 1.28, well below
Molland's catamaran value of 1.45. The design hull's CFD shows the same low-speed signature (GP 34% above
corrected CFD at Fn 0.25). Leave-one-curve-out R² on C_W is 0.976 (0.986 on C_R), so the split costs little
in-sample.

## CFD validation (OpenFOAM)

Setup: interFoam (OpenFOAM v2112), half domain, k-omega SST, free sinkage and trim for the free runs.
Everything is in [`cfd/`](cfd), full numbers in [`cfd/RESULTS.md`](cfd/RESULTS.md).

First I rebuilt Molland's hull 5b (monohull) and compared C_T with the tank:

| Fn | Fixed attitude | Free sinkage + trim |
|---|---|---|
| 0.3 | -7.3% | not run |
| 0.4 | -22.5% | -12.4% |
| 0.5 | -26.8% | -12.8% |
| 0.8 | -21.6% | -16.4% |

A mesh study at Fn 0.3 gives U_V 3.8% against a comparison error of 7.7%, so the gap is modelling and not mesh.

Then the design hull (best_sweep) at four speeds, free sinkage + trim. The corrected column divides the CFD
by 0.86, i.e. it assumes the same 14% bias as the 5b free runs:

| U (m/s) | Fn | CFD free (N) | CFD / 0.86 (N) | GP (N) | Maxsurf (N) |
|---|---|---|---|---|---|
| 1.05 | 0.25 | 2.31 | 2.68 | 3.59 | 4.18 |
| 1.50 | 0.36 | 6.44 | 7.49 | 8.16 | 8.08 |
| 2.10 | 0.50 | 16.98 | 19.74 | 19.69 | 19.69 |
| 2.94 | 0.70 | 24.90 | 28.95 | about 27.4 | about 29.6 |

<p align="center"><img src="cfd/figures/three_way_cat.png" width="650"></p>

The GP agrees with the corrected CFD at Fn 0.5 and is within 10% at Fn 0.36 and 0.7. At Fn 0.25 it is 34% high,
the same low-speed signature as Delft 372.

I also put a multi-fidelity GP on top, C_T = rho C_T,GP + delta(Fn), fitted to the corrected CFD points
([`cfd/multi_fidelity.py`](cfd/multi_fidelity.py)). rho comes out at 0.93. Leaving one speed out in turn gives
14.1% mean error against 12.0% for the GP alone, so with only 4 points it shows no gain.

<p align="center"><img src="cfd/figures/multi_fidelity_cat.png" width="650"></p>

## Hull design

[`src/hullgen.py`](src/hullgen.py) builds a round bilge demi-hull from targets (length, B/T, C_P, C_M, LCB,
transom size, mass) and solves the draft for the given mass. [`src/sweep.py`](src/sweep.py) then stretches one
unit hull for 270 designs at 28 kg (length 1.40 to 1.80 m, B/T 1.5 to 2.5, overall beam 0.60 to 0.91 m),
scored on drag at 1.5 m/s and 2.5 m/s.

<p align="center"><img src="docs/figures/sweep_maps.png" width="950"></p>

- Longer is better: length 1.55 → 1.80 m takes drag at 2.5 m/s from 27.0 to 23.0 N.
- More beam helps, but not much after about 0.76 m. B/T hardly matters.
- Best design: L = 1.80 m, overall beam 0.91 m, B/T = 1.9, about 8.2 N at 1.5 m/s and 23 N at 2.5 m/s
  ([`hull/best_sweep/`](hull/best_sweep)). This is drag only, so it ends up at the size limits.

Maxsurf check: I rebuilt the best hull in Maxsurf ([`hull/maxsurf/`](hull/maxsurf)). Hydrostatics are within 1 to 2%,
and the slender body drag is within 6% of the GP at 1.5 to 2.5 m/s. It is not independent at low speed, since
Maxsurf uses a similar Molland form factor.

## Limitations

- Only one hull family to train on, so it can't judge hull shape changes beyond its 4 inputs.
- Calm water, bare hull, model scale. No appendages, air drag or waves.
- One external dataset so far, and the Maxsurf check shares Molland's form factor.
- The Delft values were read off a plot.
- Below Fn ≈ 0.35 the form drag is uncertain, so ±20 to 30% there.
- The CFD is checked against the tank on one hull (5b) and is 12 to 16% low there. The design hull's CFD has
  only 4 speeds and borrows that correction, so it is a rough cross-check and not a measurement.

## Next

- More CFD speeds on the design hull at Fn 0.15 to 0.3, to test the multi-fidelity correction where the GP
  and Delft disagree most.
- A low-speed CFD run of the catamaran, to get a CFD value for 1 + beta k.
- Compare with gradient boosting, a small NN and the published regression formulas, and do something
  about the overconfident uncertainty on new hulls.
- More external data, and a tow test of a real hull.

## Running it

```bash
pip install -r requirements.txt
python src/build_dataset.py
python src/train_gp.py
python src/validate_gp.py          # few minutes
python src/compare_kernels.py      # few minutes
python src/external_delft372.py
python src/sweep.py
python src/hullgen.py --name best_sweep --L 1.8 --BT 1.9 --overall-beam 0.91
python src/predict.py --length 1.8 --LB 9.26 --BT 1.9 --mass 28 --spacing 0.398 --wetted-area 0.865 --speeds 1 1.5 2 2.5
python src/compare_maxsurf.py
python src/form_factor_study.py
python cfd/three_way.py
python cfd/multi_fidelity.py
```

Generated stuff goes into `outputs/` (not tracked).

## Repo layout

```
data/       transcribed + cleaned towing tank data (data/raw has what I typed / digitised)
src/        all the scripts
hull/       the final hull (STL, offsets) and the Maxsurf files
cfd/        OpenFOAM validation: case scripts, hull geometry, results (cfd/RESULTS.md), figures
docs/       figures, result tables and longer notes (docs/details.md)
```

Code is MIT licensed. The data comes from the papers above, so cite them if you use it.
