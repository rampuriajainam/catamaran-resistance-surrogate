# Catamaran resistance surrogate

I needed drag numbers for a small catamaran ASV, and running CFD every time I changed the hull
was way too slow. So I trained a Gaussian Process on old towing tank data, tried to figure out how
much I can actually trust it, and then used it to pick the main dimensions of a hull.

<p align="center"><img src="docs/figures/hull_render.png" width="700"></p>

Quick summary:

- Trained on 666 towing tank points from Molland et al. (1994): 10 hulls, 4 hull spacings, Fn 0.2 to 1.0.
- On a hull shape it never saw during training it gets R² = 0.905, about 6% error.
- On another lab's catamaran (Delft 372) the trends are right but the drag comes out 10 to 50% too high.
- I wrote a hull generator and swept 270 designs. Length matters most, hull spacing helps up to
  S/L of about 0.3, B/T hardly matters.
- I rebuilt the best hull in Maxsurf. Hydrostatics match within 1 to 2%, and Maxsurf's drag is
  within 6% of the GP between 1.5 and 2.5 m/s. Low speed is the weak spot.
- I checked OpenFOAM against the tank on Molland's hull 5b (12 to 16% low with free sinkage and trim,
  mesh error ruled out), then ran the design hull at four speeds. The GP matches the corrected CFD at
  the hump and is 34% high at Fn 0.25.
- That low-speed gap, here and on Delft 372, traces back to the form factor: Molland's catamarans carry
  about 1.45 × C_F of viscous drag, and swapping in a CFD-based 1.28 cuts the Delft error from +26% to +11%.

## Repo layout

```
data/       transcribed + cleaned towing tank data (data/raw has what I typed / digitised)
src/        all the scripts
hull/       the final hull (STL, offsets) and the Maxsurf files
cfd/        OpenFOAM validation: case scripts, hull geometry, results (cfd/RESULTS.md), figures
docs/       figures and result tables used in this README
```

## Data

**Molland, Wellicome & Couser (1994)**, *Resistance experiments on a systematic series of high
speed displacement catamaran forms*, Ship Science Report 71, University of Southampton
([link](https://eprints.soton.ac.uk/46442/)).

10 round bilge hulls (1.6 m models), each tested at 4 hull spacings. All of them have the same
C_B (0.397), C_P (0.693) and LCB (-6.4%). Only L/∇^(1/3) (6.27 to 9.50) and B/T (1.5 to 2.5) change.
The report is a scanned PDF so I typed the C_T tables in by hand
([`data/raw/molland1994_ct_raw.txt`](data/raw/molland1994_ct_raw.txt)). Some catamaran values in the
report are just the monohull values copied over, so I dropped those 14 points, which leaves 666
([`data/data.csv`](data/data.csv), made by [`src/build_dataset.py`](src/build_dataset.py)).

**Delft 372**, Broglia et al. (2014), *Experimental investigation of interference effects for
high-speed catamarans*, Ocean Engineering 76 ([doi](https://doi.org/10.1016/j.oceaneng.2013.12.001)).
A 3 m model tested in Italy at 5 hull spacings. There's no table in the paper, so I read the values off
Fig. 5 ([`data/raw/delft372_broglia2014_fig5.csv`](data/raw/delft372_broglia2014_fig5.csv)). They're good
to about ±0.05×10⁻³, a bit worse at low speed where the markers overlap.

I haven't included the papers. The data files are my own transcriptions, so cite the papers if you use them.

## Model

The GP predicts residuary resistance C_R = C_T − C_F instead of total resistance, with C_F from the
ITTC-1957 line. Friction depends on the size of the boat but C_R mostly depends on hull shape and
Froude number, so this lets me use 1.6 m model data for a boat of a different length. For a new boat
I add its own C_F back on: C_T = C_R + C_F, and R = C_T · ½ρV²S.

Inputs: Fn, S/L, L/∇^(1/3), B/T. It's a scikit-learn GP with a Matérn 5/2 kernel, a separate length
scale per input and a noise term. The fitted length scales came out as Fn 0.30, L/∇^(1/3) 1.40,
S/L 2.51 and B/T 18, i.e. speed matters a lot and B/T almost not at all (Molland says the same).

## Validation

Neighbouring points on a resistance curve are almost the same, so a random split would leak and
make everything look great. I hide a whole curve or a whole hull instead, refit without it, and
predict it ([`src/validate_gp.py`](src/validate_gp.py)).

| Test | R² | Mean error | Inside ±2σ |
|---|---|---|---|
| Hide one curve (40 folds) | 0.986 | 3.8% | 93% |
| Hide one whole hull (10 folds) | 0.905 | 6.0% | 86% |

The second one is the number I'd actually quote, since a new design is a new hull. Worst case is
hull 3b at around 16%: it's the fullest hull, it's at the edge of the data and it has the sharpest hump.

<p align="center"><img src="docs/figures/curves_loco.png" width="900"><br>
<em>Each curve predicted with that curve left out. Dots are measured, lines are the GP.</em></p>

Kernel comparison, same hide-one-hull test ([`src/compare_kernels.py`](src/compare_kernels.py)):

| Kernel | R² | Mean error | NLPD (lower is better) |
|---|---|---|---|
| Matérn 5/2, length scale per input, + noise | 0.905 | 6.0% | 0.88 |
| Matérn 3/2, same | 0.902 | 6.4% | 0.96 |
| RBF, same | 0.859 | 6.3% | 1.05 |
| Matérn 5/2, no noise term | 0.834 | 7.6% | 1.12 |
| Rational quadratic | 0.464 | 12.7% | 1.84 |
| Matérn 5/2, one shared length scale | 0.297 | 21.3% | 2.07 |

The per-input length scales are what really matter here.

## Delft 372 test

Doing well on Molland's own hulls doesn't mean much for a new hull, so I tried it on Delft 372
([`src/external_delft372.py`](src/external_delft372.py)). Its inputs (L/∇^(1/3) 8.5, B/T 1.6, S/L 0.2 to 0.3)
are inside the training range, so I expected it to do fine.

<p align="center"><img src="docs/figures/delft372_vs_gp.png" width="950"></p>

The shape is right (hump at Fn 0.45 to 0.5, bigger hump for narrower spacing), but the drag is too high:

| Speed | Error in C_T |
|---|---|
| Fr 0.20 to 0.35 | about +51% |
| Fr 0.40 to 0.60 | about +18% |
| Fr 0.65 to 0.80 | about +10% |

and not one measured point falls inside the ±2σ band.

My best guesses for why:

- At low speed Delft 372's C_T is basically just the ITTC friction (about 1.05 × C_F), i.e. almost no
  form drag, while Molland's hulls are at about 1.5 × C_F. That's most of the gap.
- C_R includes the form drag k·C_F, which changes with model size (1.6 m vs 3 m). I estimated this at
  roughly 0.3×10⁻³ of the 2.2×10⁻³ gap, so it's there but small.
- The GP only sees 4 numbers. Delft 372 has a different LCB (about -3% vs -6.4%), sections and stern.
- Different tanks usually disagree by a few percent anyway.
- The GP's uncertainty only covers interpolating within one hull family, so it has no idea it's
  looking at a different hull from a different lab. Hence the overconfidence.

So I'd use it for comparing designs within one family, but I wouldn't trust absolute numbers on a
new hull to better than ±20 to 30% without a measurement.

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

## Hull generator

[`src/hullgen.py`](src/hullgen.py) builds a round bilge demi-hull from targets (length, B/T, C_P, C_M,
LCB, transom size, mass). It solves the sectional area curve so C_P and LCB come out right, makes a
watertight mesh, measures it again to check, and solves the draft for the given mass. Outputs are
STLs, an offsets table and a lines drawing.

<p align="center"><img src="docs/figures/hull_lines.png" width="900"></p>

## Design sweep

[`src/sweep.py`](src/sweep.py) builds one unit hull and stretches it for every design, so volume and
wetted area stay exact and each design takes milliseconds. At 28 kg I tried 9 lengths (1.40 to 1.80 m),
6 values of B/T (1.5 to 2.5) and 5 overall beams (0.60 to 0.91 m), 270 designs in total, scored on drag
at 1.5 m/s and 2.5 m/s.

<p align="center"><img src="docs/figures/sweep_maps.png" width="950"></p>

| Change | Drag at 1.5 m/s | Drag at 2.5 m/s |
|---|---|---|
| Length 1.55 → 1.80 m | 9.0 → 8.2 N | 27.0 → 23.0 N |
| Overall beam 0.60 → 0.91 m | 8.6 → 8.2 N | 26.0 → 23.0 N |
| B/T 1.5 → 2.5 | 8.2 to 8.3 N | 23.0 to 23.8 N |

Longer is better because at the same speed the Froude number drops and the hull gets more slender,
while the wetted area barely changes. More beam keeps the two hulls' waves apart, but it stops
helping much after about 0.76 m. B/T hardly matters for wave drag, and wetted area is lowest around
B/T = 2 anyway.

Best design: L = 1.80 m, overall beam 0.91 m, B/T = 1.9 (each hull 194 mm wide, 102 mm draft), about
8.2 N at 1.5 m/s and 23 N at 2.5 m/s. Files are in [`hull/best_sweep/`](hull/best_sweep) (metres, X forward
from the transom, Z up, waterline at z = 0.102 m).

This is drag only, so obviously the best design ends up at the size limits. Weight, turning etc.
would pull it back.

## Maxsurf check

I didn't want to rely only on my own scripts, so I rebuilt the best hull in Maxsurf. I exported
points from the generated hull, fitted NURBS surfaces to them in Maxsurf Modeler (3 mm max error)
and mirrored the outboard side to make the inboard side. Steps and files are in [`hull/maxsurf/`](hull/maxsurf).

<p align="center"><img src="docs/figures/maxsurf_hydrostatics.png" width="850"></p>

| | Maxsurf | My scripts | Difference |
|---|---|---|---|
| Displacement (fresh water) | 27.7 kg | 28.0 kg | -1.1% |
| Draft | 0.102 m | 0.102 m | 0 |
| C_P | 0.690 | 0.693 | -0.4% |
| LCB | -6.27 %L | -6.39 %L | 0.1% of L |
| Wetted area (both hulls) | 0.844 m² | 0.865 m² | -2.4% |
| Waterline length | 1.791 m | 1.800 m | -0.5% |

The small differences are because my first and last stations are a few mm inside the ends of the hull.

Then Maxsurf Resistance with the slender body method (thin ship wave theory + friction with a form
factor, using its Molland catamaran form factor, 1 + k = 1.357):

<p align="center"><img src="docs/figures/gp_vs_maxsurf.png" width="750"></p>

| Speed | GP | Maxsurf | Difference |
|---|---|---|---|
| 1.0 m/s | 3.2 N | 3.8 N | -16% |
| 1.5 m/s | 8.2 N | 8.1 N | +1% |
| 2.0 m/s | 18.7 N | 18.2 N | +3% |
| 2.5 m/s | 23.0 N | 24.5 N | -6% |

From about 1.2 m/s upwards they line up well, hump included. Below that Maxsurf is higher. It's not
a fully independent check though, since Maxsurf's form factor also comes from Molland, so it doesn't
answer the Delft question. It does show the geometry is right and the GP isn't doing anything weird.

Something that cost me some time: in Maxsurf Resistance the slender body hull group has a transverse
origin that defaults to 0. For a catamaran you have to set it to the demi-hull centreline (0.358 m here),
otherwise the drag comes out about 10 times too high.

### Low speed

Below Fn ≈ 0.35 things are shaky, and the two checks don't even agree on which way:

| Check at low Fn | GP compared to it |
|---|---|
| Delft 372 measurements (Fr 0.20 to 0.35) | about 50% too high |
| Maxsurf slender body (1.0 m/s, Fn 0.24) | about 16% too low |

There's hardly any wave drag at these speeds, so it's mostly friction plus form drag, and the form
factor is exactly what everyone disagrees on: Molland's data works out to about 1.5 × C_F, Maxsurf
uses 1.357 × C_F plus a thin ship wave estimate (which tends to come out high at low Fn), and Delft 372
measured about 1.05 × C_F. The training data also only starts at Fn 0.2, and the small Molland models
are a bit noisy at low speed.

I don't think the GP itself is wrong here, it's just following Molland's data. What's actually unknown
is how much form drag a hull like this has. For now I'd take anything below Fn ≈ 0.35 as ±20 to 30%,
and the hump and above as a lot more reliable. A low speed tow test of a real hull would settle it,
since that measures the form factor directly.

Update: the form-factor study and the CFD runs below point the same way as Delft. The GP is too high at
low speed because Molland's catamaran form factors are high. Maxsurf sits even higher there because it uses
a similar form factor plus a thin ship wave estimate, so it isn't an independent check at low speed.

## CFD validation (OpenFOAM)

Everything below is in [`cfd/`](cfd) (full numbers in [`cfd/RESULTS.md`](cfd/RESULTS.md)). Setup: interFoam
(OpenFOAM v2112) on the DTCHull tutorial recipe, half domain, 0.9M cells (5b) to 2.1M (catamaran), k-omega SST with Spalding's
wall function, water at 15 C. For the free runs the hull can sink and trim (rigid-body mesh motion, DTCHullMoving
recipe). The case scripts write into WSL run folders, so the scripts that read those need the runs; the
comparison and plotting scripts below ([`cfd/three_way.py`](cfd/three_way.py), [`cfd/multi_fidelity.py`](cfd/multi_fidelity.py))
only need the files in the repo.

First I checked the setup against the tank. I rebuilt Molland's hull 5b (monohull) from the body plan and ran
it at four speeds. C_T error against the tank:

| Fn | Fixed attitude | Free sinkage + trim |
|---|---|---|
| 0.3 | -7.3% | not run |
| 0.4 | -22.5% | -12.4% |
| 0.5 | -26.8% | -12.8% |
| 0.8 | -21.6% | -16.4% |

Freeing the hull matters from Fn 0.5 up, but the free runs still sit 12 to 16% under the tank. A mesh study at
Fn 0.3 (0.32M, 0.9M and 2.5M cells) gives a validation uncertainty U_V of 3.8% against a comparison error E of
7.7%. E is about twice U_V, so the gap is modelling (rebuilt geometry, wall treatment, turbulence stimulation on
the tank models) and not mesh.

<p align="center"><img src="cfd/figures/ct_vs_fn.png" width="650"></p>

Then the best_sweep hull (the design hull) at four speeds, free sinkage + trim. The corrected column divides the CFD
by 0.86, i.e. it assumes the same 14% bias as the 5b free runs:

| U (m/s) | Fn | CFD free (N) | CFD / 0.86 (N) | GP (N) | Maxsurf (N) |
|---|---|---|---|---|---|
| 1.05 | 0.25 | 2.31 | 2.68 | 3.59 | 4.18 |
| 1.50 | 0.36 | 6.44 | 7.49 | 8.16 | 8.08 |
| 2.10 | 0.50 | 16.98 | 19.74 | 19.69 | 19.69 |
| 2.94 | 0.70 | 24.90 | 28.95 | about 27.4 | about 29.6 |

<p align="center"><img src="cfd/figures/three_way_cat.png" width="650"></p>

The GP agrees with the corrected CFD at Fn 0.5 and is within 10% at Fn 0.36 and 0.7. At Fn 0.25 it is 34% high,
the same low-speed signature as Delft 372. Note the correction is borrowed from a different hull and speed
range (Fn 0.4 to 0.8), so the Fn 0.25 corrected value may itself be a few percent high.

I also put a multi-fidelity GP on top: C_T = rho C_T,GP + delta(Fn), with delta a GP fitted to the corrected CFD
points ([`cfd/multi_fidelity.py`](cfd/multi_fidelity.py)). rho comes out at 0.93 and the curve passes through the
CFD points.

<p align="center"><img src="cfd/figures/multi_fidelity_cat.png" width="650"></p>

But leaving one speed out in turn, the multi-fidelity curve has a mean error of 14.1% against 12.0% for the GP
alone. With only 4 CFD points, holding one out is mostly extrapolation, so this does not show any gain from the
correction. It would need more CFD speeds to be testable.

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

Code is MIT licensed. The data comes from the papers above, so cite them if you use it.
