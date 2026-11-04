# Maxsurf check of the sweep-optimal hull

Files here:

- `markers_outer.txt`: points on the outboard side of one demi-hull, 21 stations x 11 points
  (deck to keel), tab separated `station  x  y  z` in metres. x is forward from the transom,
  y is from the boat centreline (demi-hull centreline at y = 0.358 m) and z is up from the keel.
- `best_sweep.msd`: the Maxsurf Modeler design I built from them.
- `maxsurf_slender_body.csv`: the Maxsurf Resistance output.

What I did in Maxsurf Modeler 2025:

1. Blank design, then File > Import > Markers > Text with `markers_outer.txt`.
2. Markers > Generate Surface (8 rows x 10 columns, max error 2 mm, no flat bottom or flat side
   constraints). The fit came out at 3 mm max and 1 mm RMS error.
3. I made the inboard side with Surfaces > Flip Surfaces about the transverse plane y = 0.35785 m
   with Duplicate ticked. Fitting the inboard points directly gave a bad surface (0.2 m error),
   but since the hull is symmetric about its own centreline the mirror is exact.
4. Data > Frame of Reference: DWL 0.1023 m, Find Base, then Set to DWL for AP and FP.
5. Data > Calculate Hydrostatics in fresh water.

In Maxsurf Resistance: slender-body method, form factor from the "Molland (catamaran)" option
(1 + k = 1.357), units in m/s and N. The important part is that in Analysis > SB Analysis geometry
the transverse origin of the hull group has to be set to the demi-hull centreline (0.358 m). With
the default of 0 the drag came out about 10 times too high.
