"""Calibrate the pre-2000 shape regime to the post-2000 one.

MSWEP's pre-2000 inputs are reanalysis-based, so pre-2000 storms are systematically
more concentrated than the satellite-era ones. The magnitude transform fitted on the
2026 hourly gauges cannot remove that (test: 12-16% too concentrated at equal totals).
The fix is an epoch-specific power transform that reproduces, at each magnitude bin,
the mean 1-hour share the post-2000 data take after their own transform. The shape of
every pre-2000 storm is kept; only its peak share is rescaled.
"""
import os, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
COR = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
BASE = os.path.join(ROOT, "data", "04_derived", "magnitude_transform.json")
OUT = os.path.join(ROOT, "data", "04_derived", "epoch_transform.json")
FCOLS = [f"f{h:02d}" for h in range(24)]
BINS = [(0.5, 10), (10, 25), (25, 50), (50, 100), (100, 1e9)]
CUT = 2000

def season_of(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

raw = pd.read_parquet(RAW)
cor = pd.read_parquet(COR)
dates = pd.to_datetime(raw.date)
year = dates.dt.year.to_numpy()
seas = dates.dt.month.map(season_of).to_numpy()
fb = raw.fallback.to_numpy()

tmp = cor.copy(); tmp["season"] = seas
med = tmp[~fb].groupby(["station_id", "season"])[FCOLS].mean().reset_index()
glob = tmp[~fb].groupby("season")[FCOLS].mean().reset_index()
mm = tmp[["station_id", "season"]].merge(med, on=["station_id", "season"], how="left")
mm = mm.merge(glob, on="season", how="left", suffixes=("", "_g"))
for c in FCOLS:
    mm[c] = mm[c].fillna(mm[c + "_g"])
med_np = mm[FCOLS].to_numpy("float32")
Fc = cor[FCOLS].to_numpy("float32").copy()
Fc[fb] = med_np[fb]
total = raw.gauge_mm.to_numpy("float32")

base = json.load(open(BASE))
edges = np.array([b["lo"] for b in base] + [base[-1]["hi"]], float)
bgam = np.array([b["gamma"] for b in base], float)
bi = np.clip(np.searchsorted(edges, total, side="right") - 1, 0, len(bgam) - 1)

post = year >= CUT
pre = ~post
post_idx = np.where(post)[0]
pre_idx = np.where(pre)[0]

def power_max1(F, g):
    G = F ** g
    s = G.sum(axis=1, keepdims=True)
    return (G / np.maximum(s, 1e-12)).max(axis=1)

rows = []
for b, (lo, hi) in enumerate(BINS):
    q = post_idx[bi[post_idx] == b]
    if len(q) < 200:
        rows.append(dict(lo=lo, hi=min(hi, 1e6), gamma=float(bgam[b]), target=None, n=0))
        continue
    # the target is the modern, fully transformed 1-hour share in this bin
    target = float(power_max1(Fc[q], float(bgam[b])).mean())
    p = pre_idx[bi[pre_idx] == b]
    if len(p) > 60000:
        p = np.random.default_rng(0).choice(p, 60000, replace=False)
    sub = Fc[p]
    best = None
    for g in np.arange(0.20, 3.01, 0.02):
        d = abs(float(power_max1(sub, g).mean()) - target)
        if best is None or d < best[0]:
            best = (d, float(g))
    cur = float(power_max1(sub, float(bgam[b])).mean())
    rows.append(dict(lo=lo, hi=min(hi, 1e6), gamma=best[1], target=target, current=cur, n=int(len(p))))
    print(f"  {lo:>5.0f}-{hi if hi < 1e9 else 'inf':>5} mm: modern share {target:.3f} | "
          f"pre-2000 at base gamma {cur:.3f} -> gamma {best[1]:.2f} ({len(p)} days)")

json.dump(rows, open(OUT, "w"), indent=2)
print(f"\nwritten: {OUT}")
