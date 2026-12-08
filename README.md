# Catamaran resistance surrogate

I needed drag numbers for a small catamaran ASV, and running CFD every time I changed the hull
was way too slow. So I trained a Gaussian Process on old towing tank data, tried to figure out how
much I can actually trust it, and then used it to pick the main dimensions of a hull.

<p align="center"><img src="docs/figures/hull_render.png" width="700"></p>

More detail: [docs/details.md](docs/details.md)

Quick summary:

- Trained on 666 towing tank points from Molland et al. (1994). That is 10 hulls, 4 hull spacings, Fn 0.2 to 1.0.
- On a hull shape it never saw during training it gets R² = 0.905, about 6% error. On another lab's
  catamaran (Delft 372) the trends are right but the drag comes out 10 to 50% too high.
- I wrote a hull generator and swept 270 designs. Length matters most and spacing helps up to
  S/L of about 0.3. B/T hardly matters.
- Rebuilt the best hull in Maxsurf too. Hydrostatics match within 1 to 2%, and Maxsurf's drag is
  within 6% of the GP between 1.5 and 2.5 m/s. Low speed is the weak spot.
- OpenFOAM vs the tank on Molland's hull 5b: 12 to 16% low with free sinkage and trim, and it's not the mesh.
  Then I ran the design hull at seven speeds. The GP matches the corrected CFD at the hump but is 30 to 60%
  high below Fn 0.3.

The low-speed gap, here and on Delft 372, comes down to the form factor. Molland's catamarans carry
about 1.45 × C_F of viscous drag, while CFD gives the design hull about 0.96 × C_F. Swapping in a lower form
factor cuts the Delft error from +26% to +11%. A multi-fidelity GP fitted to 7 CFD points cuts the
design-hull error on held-out speeds from 30% to 6%.

## Data and model

Data is from Molland, Wellicome & Couser (1994), Ship Science Report 71, University of Southampton
([link](https://eprints.soton.ac.uk/46442/)). I typed the C_T tables in by hand from the scanned PDF
and dropped 14 copied monohull values, which leaves 666 points ([`data/data.csv`](data/data.csv)).
The GP takes Fn, S/L, L/∇^(1/3) and B/T and predicts the residuary coefficient C_R = C_T − C_F, so
model-scale data can be reused for a boat of another length. It is a scikit-learn Matérn 5/2 GP with a
separate length scale per input and a noise term.

## Validation

Neighbouring points on a resistance curve are almost the same, so a random split would leak. I hide
a whole hull, refit without it, and predict it ([`src/validate_gp.py`](src/validate_gp.py)). That gives
R² = 0.905 and about 6.0% mean error (86% of points inside ±2σ). Worst case is hull 3b at around 16%.
Matérn 5/2 with a length scale per input worked best. A single shared length scale fails (R² 0.30).

<p align="center"><img src="docs/figures/parity_loco.png" width="600"></p>

## Delft 372 test

I tried the GP on Delft 372 (Broglia et al. 2014), read off a plot, with inputs inside the training range
([`src/external_delft372.py`](src/external_delft372.py)). The trends are right, but the drag is about +50% at
low speed and under 10% at high speed.

<p align="center"><img src="docs/figures/delft372_vs_gp.png" width="950"></p>

## Form factor study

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

Reynolds scaling alone (B1) barely moves the error, it follows the form factor. Delft's own
low-speed points sit at or below the ITTC line (1 + k < 1). I first put that down to laminar flow, but fully
turbulent CFD on the design hull also gives 0.96 at Fn 0.15, so a value near 1.0 is plausible for a slender
catamaran (the ITTC-57 line already includes some form allowance). B2 is low at high speed, so the Delft form
factor is probably somewhere between 1.0 and 1.28, well below Molland's catamaran value of 1.45. The design hull's
CFD shows the same low-speed signature (see below).

Leave-one-curve-out R² on C_W is 0.976 (0.986 on C_R), so the split costs little in-sample.

## CFD validation (OpenFOAM)

Setup is interFoam (OpenFOAM v2112), half domain, k-omega SST, with free sinkage and trim for the free runs.
Everything is in [`cfd/`](cfd), full numbers in [`cfd/RESULTS.md`](cfd/RESULTS.md).

First I rebuilt Molland's hull 5b (monohull) and compared C_T with the tank. Error in C_T:

| Fn | Fixed attitude | Free sinkage + trim |
|---|---|---|
| 0.3 | -7.3% | not run |
| 0.4 | -22.5% | -12.4% |
| 0.5 | -26.8% | -12.8% |
| 0.8 | -21.6% | -16.4% |

A mesh study at Fn=0.3 gives U_V 3.8% against a comparison error of 7.7%, so the gap is modelling, not mesh.

On 5b the CFD bias grows with speed. At Fn 0.15 CFD gives 1+k = 1.28 against Molland's 1.26, so about 0%,
then 7% at Fn 0.3 and 12 to 16% from Fn 0.4 up. I correct the design hull's CFD with that bias, interpolated
in Fn (not ideal, it's a different hull).

Then the design hull (best_sweep) at seven speeds, free sinkage + trim (Fn 0.15 is fixed, motions are negligible
there):

| U (m/s) | Fn | CFD (N) | bias | CFD corrected (N) | GP (N) | Maxsurf (N) | GP error |
|---|---|---|---|---|---|---|---|
| 0.63 | 0.15 | 0.77 | 0% | 0.77 | 1.18 | 1.23 | +53% |
| 0.84 | 0.20 | 1.32 | 2% | 1.36 | 2.16 | 2.43 | +59% |
| 1.05 | 0.25 | 2.31 | 5% | 2.43 | 3.59 | 4.18 | +48% |
| 1.26 | 0.30 | 3.98 | 7% | 4.29 | 5.58 | 6.59 | +30% |
| 1.50 | 0.36 | 6.44 | 10% | 7.18 | 8.16 | 8.08 | +14% |
| 2.10 | 0.50 | 16.98 | 13% | 19.47 | 19.69 | 19.69 | +1% |
| 2.94 | 0.70 | 24.90 | 15% | 29.36 | 27.39 | 29.81 | -7% |

<p align="center"><img src="cfd/figures/three_way_cat.png" width="650"></p>

The GP is fine from the hump up and 30 to 60% high below Fn 0.3, same signature as Delft 372. You can see why
at Fn 0.15: CFD gives the design hull C_T/C_F = 0.96, a catamaran form factor of about 1.0,
against about 1.45 in Molland's data. The design hull (like Delft 372) is fine aft with little form drag. 5b
has an immersed transom at low speed, and its CFD pressure drag is 0.32 C_F against 0.08 C_F on the design hull.

On top of that I fitted a multi-fidelity GP, C_T = rho C_T,GP + delta(Fn), with delta a GP fitted to the corrected CFD points
([`cfd/multi_fidelity.py`](cfd/multi_fidelity.py)). It gives rho = 0.91. Leaving one speed out in turn, it predicts
the held-out speed with 5.8% mean error against 30.2% for the GP alone. Worst case is -14% at Fn 0.7, the end of the
range.

<p align="center"><img src="cfd/figures/multi_fidelity_cat.png" width="650"></p>

## hull design

[`src/hullgen.py`](src/hullgen.py) builds a round bilge demi-hull from targets (length, B/T, C_P, C_M, LCB,
transom size, mass) and solves the draft for the given mass. [`src/sweep.py`](src/sweep.py) then stretches one
unit hull for 270 designs at 28 kg (length 1.40 to 1.80 m, B/T 1.5 to 2.5, overall beam 0.60 to 0.91 m),
scored on drag at 1.5 m/s and 2.5 m/s.

<p align="center"><img src="docs/figures/sweep_maps.png" width="950"></p>

- Longer is better. Going from 1.55 to 1.80 m takes drag at 2.5 m/s from 27.0 to 23.0 N.
- More beam helps, but not much after about 0.76 m. B/T hardly matters.
- The best design is L = 1.80 m, overall beam 0.91 m, B/T = 1.9, about 8.2 N at 1.5 m/s and 23 N at 2.5 m/s
  ([`hull/best_sweep/`](hull/best_sweep)). Since this is drag only it ends up at the size limits.

Maxsurf check: I rebuilt the best hull in Maxsurf ([`hull/maxsurf/`](hull/maxsurf)). Hydrostatics are within 1 to 2%,
and the slender body drag is within 6% of the GP at 1.5 to 2.5 m/s. At low speed it isn't an independent check,
because Maxsurf uses a similar Molland form factor.

## Limitations

- Only one hull family to train on, so it can't judge hull shape changes beyond its 4 inputs.
- Calm water, bare hull, model scale. No appendages, air drag or waves.
- Only one external dataset so far (Delft, read off a plot), and the Maxsurf check shares Molland's form factor.
- Below Fn ≈ 0.35 the GP carries Molland's form factor. For a slender hull without an immersed transom it
  over-predicts by 30 to 60% there, and the multi-fidelity curve only fixes that for the design hull.
- The CFD is checked against the tank on one hull (5b). The design hull's CFD borrows that hull's bias,
  so treat it as a cross-check, not a measurement.

## Next

- Make the form factor an input to the surrogate (from a quick low-speed CFD run or a hull-shape
  estimate) instead of correcting afterwards, and test it on Delft 372.
- Compare with gradient boosting, a small NN and the published regression formulas. Also need to do something
  about the overconfident uncertainty on new hulls.
- More external data, and a tow test of a real hull.

## running it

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

Everything generated goes into `outputs/` (not tracked).

## Repo layout

```
data/       transcribed + cleaned towing tank data (data/raw has what I typed / digitised)
src/        all the scripts
hull/       the final hull (STL, offsets) and the Maxsurf files
cfd/        OpenFOAM validation: case scripts, hull geometry, results (cfd/RESULTS.md), figures
docs/       figures, result tables and longer notes (docs/details.md)
```

Code is MIT licensed. The data comes from the papers above, so cite them if you use it.
