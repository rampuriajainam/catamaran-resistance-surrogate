"""
Digitise the Molland 5b body plan (Molland, Wellicome & Couser 1994, SSR 71, Fig. 1, p. 24).

The report only gives the body plan as a small scanned drawing (no offset table), so I trace it:
  * crop model 5b out of the 200 dpi scan
  * wipe the deck line, waterline and centreline so only the section curves are left
  * shoot rays out from a point inside the hull; each ray crosses the 5 nested curves on a side
    once, in order (inboard -> outboard), so the n-th crossing belongs to the n-th curve
  * left side = aft stations 0..4 (0 = transom), right side = stations 5 (midship) .. 9,
    stem (station 10) is the centreline
Scale: draft at midship = T, half beam at WL = B/2, from Table II (L 1.6, L/B 11, B/T 2).

Output: offsets_5b_px.csv (raw pixels) and offsets_5b.csv (metres, z up from keel).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
L, LB, BT = 1.6, 11.0, 2.0
B = L / LB
T = B / BT

# crop of model 5b in the raw scan (pixels)
X0, Y0, X1, Y1 = 700, 1250, 960, 1480
CL_X = 140.0          # centreline column in the crop
DECK_ROWS = (42, 46)
WL_ROWS = (144, 149)
CL_COLS = (138, 142)


def load():
    im = np.array(Image.open(HERE / "molland1994_fig1_p24.png").convert("L"))
    a = im[Y0:Y1, X0:X1] < 128
    clean = a.copy()
    clean[DECK_ROWS[0]:DECK_ROWS[1] + 1, :] = False
    clean[WL_ROWS[0]:WL_ROWS[1] + 1, :] = False
    clean[:, CL_COLS[0]:CL_COLS[1] + 1] = False
    return a, clean


def runs_along(mask, c, ang, rmax=200, step=0.2, want=0):
    r = np.arange(3, rmax, step)
    xs = c[0] + r * np.cos(ang)
    ys = c[1] - r * np.sin(ang)          # image y points down
    ok = (xs >= 0) & (xs < mask.shape[1] - 1) & (ys >= 0) & (ys < mask.shape[0] - 1)
    r, xs, ys = r[ok], xs[ok], ys[ok]
    v = mask[np.round(ys).astype(int), np.round(xs).astype(int)]
    idx = np.flatnonzero(v)
    if len(idx) == 0:
        return []
    groups = [list(g) for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]
    # where two curves touch they show up as one fat run: split the fattest run into its two
    # edges (a single pen line is ~1.5 px wide) until we have the expected count
    lw = int(round(1.6 / step))
    while len(groups) < want:
        k = int(np.argmax([len(g) for g in groups]))
        g = groups[k]
        if len(g) < 1.6 * lw:
            break
        groups[k:k + 1] = [g[:lw], g[-lw:]]
    return [(xs[g].mean(), ys[g].mean()) for g in groups]


def trace(clean, centre, angles, side, n=5):
    pts = {i: [] for i in range(n)}
    for ang in angles:
        hits = runs_along(clean, centre, ang)
        hits = [h for h in hits if (h[0] < CL_X - 1 if side == "aft" else h[0] > CL_X + 1)]
        if len(hits) == n:
            for i, h in enumerate(hits):
                pts[i].append(h)
    return pts


def main():
    raw, clean = load()
    keel_y = 227.0                                # deepest point (midship + forward keel)
    wl_y = np.mean(WL_ROWS)
    deck_y = np.mean(DECK_ROWS)
    sz = T / (keel_y - wl_y)

    # Several scan families, each crossing the 5 curves of a side in inboard -> outboard order:
    #   aft:  horizontal scans leftward (wall sides), vertical scans downward (bottom),
    #         rays from inside the bilge radius (bilge turn)
    #   fwd:  horizontal scans rightward from the centreline
    #   Above the waterline the forward side has SIX curves: station 10 (the FP at the WL) has no
    #   underwater width but the raked stem gives it a section above water.
    aft = {i: [] for i in range(5)}
    fwd = {i: [] for i in range(6)}

    def add(dst, side, origin, ang, n=5):
        # only look at our own side of the centreline
        m = clean.copy()
        if side == "aft":
            m[:, int(CL_X) - 1:] = False
        else:
            m[:, :int(CL_X) + 2] = False
        hits = runs_along(m, origin, ang, want=n)
        if len(hits) == n:
            off = 1 if (side == "fwd" and n == 5) else 0   # below WL: no station 10 curve
            for i, h in enumerate(hits):
                dst[i + off].append(h)

    for y in np.arange(47, 140, 0.5):
        add(aft, "aft", (CL_X - 2, y), np.pi)
    for x in np.arange(80, CL_X - 2, 0.5):
        add(aft, "aft", (x, 150.0), -np.pi / 2)
    for ox, oy in [(95, 135), (100, 130), (105, 140), (110, 145)]:
        for ang in np.radians(np.linspace(185, 265, 300)):
            add(aft, "aft", (ox, oy), ang)
    for y in np.arange(47, WL_ROWS[0], 0.25):
        add(fwd, "fwd", (CL_X + 2, y), 0.0, n=6)
    for y in np.arange(WL_ROWS[1] + 1, 206, 0.25):
        add(fwd, "fwd", (CL_X + 2, y), 0.0, n=5)

    # aft: crossing 0 is the innermost curve = transom (stn 0); fwd: crossing 0 = stn 9
    stations = {}
    for i in range(5):
        stations[i] = aft[i]
    for i in range(6):
        stations[10 - i] = fwd[i]

    p5 = np.array(sorted(stations[5], key=lambda p: p[1]))
    sy = (B / 2) / (np.interp(wl_y, p5[:, 1], p5[:, 0]) - CL_X)
    print(f"scale z {sz*1000:.3f} mm/px, scale y {sy*1000:.3f} mm/px (should be close)")

    rows = []
    for s, p in stations.items():
        p = np.array(p)
        y = np.abs(p[:, 0] - CL_X) * sy
        z = (keel_y - p[:, 1]) * sz
        for yy, zz, px, py in zip(y, z, p[:, 0], p[:, 1]):
            rows.append(dict(station=s, y=yy, z=zz, px=px, py=py))
    df = pd.DataFrame(rows).sort_values(["station", "z"])
    df.to_csv(HERE / "offsets_5b_traced.csv", index=False)
    print("deck height above keel D =", (keel_y - deck_y) * sz)

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    ax[0].imshow(raw, cmap="gray_r")
    for s in range(11):
        q = df[df.station == s]
        ax[0].plot(q.px, q.py, ".", ms=2, label=str(s))
    ax[0].legend(fontsize=7, ncol=2)
    ax[0].set_title("traced points over the scan")
    for s in range(11):
        q = df[df.station == s]
        sign = -1 if s < 5 else 1
        ax[1].plot(sign * q.y, q.z, ".", ms=2)
    ax[1].axhline(T, color="k", lw=0.5)
    ax[1].set_aspect("equal")
    ax[1].set_title("5b sections (m), aft left / fwd right")
    fig.tight_layout()
    fig.savefig(HERE / "trace_check.png", dpi=130)


if __name__ == "__main__":
    main()
