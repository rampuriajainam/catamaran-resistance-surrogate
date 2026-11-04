# Catamaran resistance surrogate

I needed resistance numbers for a small catamaran ASV, and running CFD for every design change
was way too slow. So instead I trained a Gaussian Process on old towing-tank data, checked how
far I could actually trust it, and then used it to size a hull.

<p align="center"><img src="docs/figures/hull_render.png" width="700"></p>

Short version:

- Trained on 666 towing-tank points (10 hulls x 4 hull spacings x Fn 0.2 to 1.0) from Molland et al. (1994).
- On a hull shape it has never seen, it gets R² = 0.905 (about 6% error).
- On a completely different dataset from another lab (Delft 372) it gets the trends right but
  over-predicts drag by 10 to 50%. I go through why below.
- I wrote a parametric hull generator and swept 270 designs with it. Length matters the most,
  hull spacing helps up to S/L of about 0.3, and B/T barely matters.
- I rebuilt the best hull in Maxsurf as an independent check. The hydrostatics match within about
  1 to 2%, and Maxsurf's slender-body drag matches the GP within 6% from 1.5 to 2.5 m/s.

## Data

**Molland, Wellicome & Couser (1994)**, *Resistance experiments on a systematic series of high
speed displacement catamaran forms*, Ship Science Report 71, University of Southampton
([link](https://eprints.soton.ac.uk/46442/)).

They tested 10 round-bilge hulls (1.6 m models) at 4 hull spacings. All the hulls share the same
C_B (0.397), C_P (0.693) and LCB (-6.4%), and only L/∇^(1/3) (6.27 to 9.50) and B/T (1.5 to 2.5)
change. The report is a scanned PDF, so I typed the C_T tables in by hand
([`data/raw/molland1994_ct_raw.txt`](data/raw/molland1994_ct_raw.txt)). A few catamaran values were just copied
from the monohull column in the report, so I dropped those 14 points. That left 666 points
([`data/data.csv`](data/data.csv), built by [`build_dataset.py`](build_dataset.py)).

**Delft 372 catamaran**, Broglia et al. (2014), *Experimental investigation of interference effects
for high-speed catamarans*, Ocean Engineering 76
([doi](https://doi.org/10.1016/j.oceaneng.2013.12.001)). This is a 3 m model tested in Italy at 5 hull
spacings. There was no table, so I read the values off their Fig. 5 on a fine grid
([`data/raw/delft372_broglia2014_fig5.csv`](data/raw/delft372_broglia2014_fig5.csv)). They should be accurate to
about ±0.05×10⁻³, a bit worse where the markers overlap at low speed.

I'm not putting the papers themselves here. The data files are my transcriptions, so please cite
the original papers if you use them.

## Model

I don't predict total resistance directly. I predict residuary resistance,
C_R = C_T − C_F, where C_F comes from the ITTC-1957 friction line. Friction depends on boat size
(Reynolds number) but C_R mostly depends on hull shape and Froude number, so this way the model
can be used for a boat that isn't 1.6 m long. For a new boat I just add its own C_F back:
C_T = C_R(GP) + C_F, then R = C_T · ½ρV²S.

Inputs are Fn, S/L, L/∇^(1/3) and B/T. The model is a scikit-learn GP with a Matérn 5/2 kernel,
a separate length scale for every input, and a noise term. The learned length scales were
Fn 0.30, L/∇^(1/3) 1.40, S/L 2.51 and B/T 18. That basically says speed matters a lot and B/T
almost not at all, which is also what Molland concluded.

## How well does it work

Points on the same curve are almost identical, so a random train/test split would make the model
look better than it is. Instead I hide a whole curve, or a whole hull, refit everything without it,
and predict it ([`validate_gp.py`](validate_gp.py)).

| Test | R² | Mean error | Inside ±2σ |
|---|---|---|---|
| Hide one curve (40 folds) | 0.986 | 3.8% | 93% |
| Hide one whole hull (10 folds) | 0.905 | 6.0% | 86% |

The second row is the honest one, since a new design is a new hull. The worst hull is 3b
(about 16% error): it's the fullest one, sits right at the edge of the data and has the sharpest hump.

<p align="center"><img src="docs/figures/curves_loco.png" width="900"><br>
<em>Every curve predicted while that curve was hidden. Dots are measured, lines are the GP.</em></p>

I also tried a few kernels with the hide-one-hull test ([`compare_kernels.py`](compare_kernels.py)):

| Kernel | R² | Mean error | NLPD (lower is better) |
|---|---|---|---|
| Matérn 5/2, one length scale per input, + noise | 0.905 | 6.0% | 0.88 |
| Matérn 3/2, same | 0.902 | 6.4% | 0.96 |
| RBF, same | 0.859 | 6.3% | 1.05 |
| Matérn 5/2 without the noise term | 0.834 | 7.6% | 1.12 |
| Rational quadratic | 0.464 | 12.7% | 1.84 |
| Matérn 5/2 with a single shared length scale | 0.297 | 21.3% | 2.07 |

Giving each input its own length scale makes by far the biggest difference.

## Testing on a different lab's data (Delft 372)

Doing well on Molland's own hulls isn't the same as working on a new hull, so I tested it on
Delft 372 ([`external_delft372.py`](external_delft372.py)). Its numbers (L/∇^(1/3) 8.5, B/T 1.6,
S/L 0.2 to 0.3) are inside the training range, so in theory this should be an easy case.

<p align="center"><img src="docs/figures/delft372_vs_gp.png" width="950"></p>

It wasn't. The shape is right (the hump is at Fn 0.45 to 0.5, and narrower spacing gives a bigger
hump), but the drag comes out too high:

| Speed | Error in C_T |
|---|---|
| Fr 0.20 to 0.35 | about +51% |
| Fr 0.40 to 0.60 | about +18% |
| Fr 0.65 to 0.80 | about +10% |

The ±2σ band didn't contain a single measured point.

What I think is going on:

1. At low speed Delft 372's C_T is almost exactly the ITTC friction (about 1.05 × C_F), so it has
   almost no form drag. Molland's hulls show about 1.5 × C_F at the same speeds. That difference
   is most of the gap.
2. Part of it is scaling. C_R secretly includes the form drag k·C_F, which changes with model size
   (1.6 m vs 3 m). I estimated this at around 0.3×10⁻³ out of the roughly 2.2×10⁻³ gap, so it's real
   but small.
3. The GP can't see hull shape beyond its 4 inputs. Delft 372 has a different LCB (about -3% vs
   -6.4%) and different sections and stern.
4. Different tanks and setups usually disagree by a few percent anyway.
5. The GP's uncertainty only knows about interpolating inside one hull family. It has no idea that
   it's looking at a different hull from a different lab, which is why it's so overconfident.

So my takeaway is that within one hull family the model is fine for comparing designs, but I
wouldn't trust the absolute numbers on a new hull to better than about ±20 to 30% without a real
measurement.

## Hull generator

[`hullgen.py`](hullgen.py) makes a round-bilge demi-hull from target values (length, B/T, C_P, C_M,
LCB, transom size, mass). It solves the sectional area curve so C_P and LCB come out exactly right,
builds a watertight mesh, re-measures it to check, and finds the draft for the given mass. It exports
STLs, an offsets table and a lines drawing.

<p align="center"><img src="docs/figures/hull_lines.png" width="900"></p>

## Design sweep

[`sweep.py`](sweep.py) builds one unit hull and just stretches it for each design, so volume and
wetted area stay exact and every design takes milliseconds. At a fixed 28 kg I tried 9 lengths
(1.40 to 1.80 m), 6 values of B/T (1.5 to 2.5) and 5 overall beams (0.60 to 0.91 m), so 270 designs.
Each one was scored on drag in newtons at 1.5 m/s and 2.5 m/s.

<p align="center"><img src="docs/figures/sweep_maps.png" width="950"></p>

| Change | Drag at 1.5 m/s | Drag at 2.5 m/s |
|---|---|---|
| Length 1.55 → 1.80 m | 9.0 → 8.2 N | 27.0 → 23.0 N |
| Overall beam 0.60 → 0.91 m | 8.6 → 8.2 N | 26.0 → 23.0 N |
| B/T 1.5 → 2.5 | stays around 8.2 to 8.3 N | 23.0 to 23.8 N |

Length wins because at the same speed a longer hull has a lower Froude number and is more slender,
while its wetted area hardly changes. A wider beam keeps the two hulls' waves from interfering, but
it stops helping much past about 0.76 m. B/T barely matters because wave drag doesn't care much
about it, and wetted area is lowest around B/T = 2 anyway.

The best one was L = 1.80 m, overall beam 0.91 m and B/T = 1.9 (each hull 194 mm wide with a 102 mm
draft), with about 8.2 N at 1.5 m/s and 23 N at 2.5 m/s. The files are in [`hulls/best_sweep/`](hulls/best_sweep)
(metres, X forward from the transom, Z up, waterline at z = 0.102 m).

This only looks at calm-water drag, so of course the best design ends up at the size limits.
Structure weight, turning and so on would pull it back in.

## Checking it in Maxsurf

I didn't want to trust only my own scripts, so I rebuilt the best hull in Maxsurf. I exported
points from the generated hull, fitted NURBS surfaces to them in Maxsurf Modeler (3 mm max error),
and mirrored the outboard side to get the inboard side. Steps and files are in [`maxsurf/`](maxsurf).

<p align="center"><img src="docs/figures/maxsurf_hydrostatics.png" width="850"></p>

| | Maxsurf | My scripts | Difference |
|---|---|---|---|
| Displacement (fresh water) | 27.7 kg | 28.0 kg | -1.1% |
| Draft | 0.102 m | 0.102 m | 0 |
| Prismatic coefficient C_P | 0.690 | 0.693 | -0.4% |
| LCB | -6.27 %L | -6.39 %L | 0.1% of L |
| Wetted area (both hulls) | 0.844 m² | 0.865 m² | -2.4% |
| Waterline length | 1.791 m | 1.800 m | -0.5% |

The small shortfalls are because my first and last stations sit a few millimetres inside the ends
of the hull.

Then I ran Maxsurf Resistance with its slender-body method, which is a completely different
approach (thin-ship wave theory plus friction with a form factor; I used its Molland catamaran
form factor, 1 + k = 1.357).

<p align="center"><img src="docs/figures/gp_vs_maxsurf.png" width="750"></p>

| Speed | GP | Maxsurf | Difference |
|---|---|---|---|
| 1.0 m/s | 3.2 N | 3.8 N | -16% |
| 1.5 m/s | 8.2 N | 8.1 N | +1% |
| 2.0 m/s | 18.7 N | 18.2 N | +3% |
| 2.5 m/s | 23.0 N | 24.5 N | -6% |

The two agree surprisingly well from about 1.2 m/s up, including the jump around the hump.
At low speed Maxsurf is higher. Keep in mind this isn't a fully independent test, because the
form factor Maxsurf uses also comes from Molland's work, so it doesn't fix the Delft 372 question.
It does confirm that the hull geometry is right and that the GP isn't doing anything strange.

One thing that took me a while: in Maxsurf Resistance the slender-body hull group has a transverse
origin that defaults to 0. For a catamaran it has to be the demi-hull centreline (0.358 m here).
With the default, the drag came out roughly 10 times too high.

### Low speed is the weak spot

Low Froude numbers (below about 0.35) are where things get shaky, and the two checks don't even
agree on the direction:

| Check at low Fn | GP compared to it |
|---|---|
| Delft 372 measurements (Fr 0.20 to 0.35) | about 50% too high |
| Maxsurf slender body (1.0 m/s, Fn 0.24) | about 16% too low |

At these speeds there's hardly any wave drag, so almost all of the resistance is friction plus form
drag, and the form factor is exactly where the sources differ. Molland's tank data (which the GP
learns) works out to roughly 1.5 × C_F at low speed, Maxsurf uses 1.357 × C_F plus a thin-ship wave
estimate (thin-ship theory tends to over-predict wave drag at low Fn), and Delft 372 measured only
about 1.05 × C_F. On top of that, the training data starts at Fn 0.2, and Molland's small models have
a bit more scatter at low speed.

So I don't think the GP is doing anything wrong here, it's reproducing Molland's data. The real
unknown is how much form drag a hull like this actually has. For now I'd treat predictions below
Fn ≈ 0.35 as roughly ±20 to 30%, and from the hump upwards as much more reliable. The best fix would be
a low-speed tow test of a built hull, which measures the form factor directly.

## Limitations

- Only one hull family to train on, so the model can't judge changes in hull shape beyond its 4 inputs.
- Calm water, bare hull, model scale. No appendages, air drag or waves.
- Only one external dataset so far, and the Maxsurf check shares Molland's form factor.
- The Delft values were read off a plot.
- Below Fn ≈ 0.35 the form drag is uncertain, so predictions there are only good to about ±20 to 30%.

## Things I want to try next

- Use Molland's measured form factors to split out the viscous part (C_T = (1 + k)C_F + C_W) and see
  whether that closes the Delft gap.
- A multi-fidelity version: let the GP learn the correction on top of a cheap physics method
  (thin-ship or slender-body theory), so hull shape effects carry over better.
- Compare against gradient boosting, a small neural net and the published regression formulas, and
  fix the overconfident uncertainty on new hulls.
- More external datasets, and eventually a tow test of a real hull.

## Running it

```bash
pip install -r requirements.txt
python build_dataset.py
python train_gp.py
python validate_gp.py          # takes a few minutes
python compare_kernels.py      # takes a few minutes
python external_delft372.py
python sweep.py
python hullgen.py --name best_sweep --L 1.8 --BT 1.9 --overall-beam 0.91
python predict.py --length 1.8 --LB 9.26 --BT 1.9 --mass 28 --spacing 0.398 --wetted-area 0.865 --speeds 1 1.5 2 2.5
python compare_maxsurf.py
```

Code is under the MIT licence. The data comes from the papers above, so cite them if you use it.
