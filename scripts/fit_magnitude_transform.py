"""Fit a per-magnitude power transform so shape concentration follows the observed total-dependence."""
import os, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
OBS = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "magnitude_transform.json")

FCOLS = [f"f{h:02d}" for h in range(24)]
BINS = [(0.5, 10), (10, 25), (25, 50), (50, 100), (100, 1e9)]

def max1(F):
    return F.max(axis=1)

def power(F, gamma):
    G = F ** gamma
    s = G.sum(axis=1, keepdims=True)
    return np.divide(G, s, out=np.zeros_like(G), where=s > 0)

obs = pd.read_parquet(OBS)
obsF = obs[FCOLS].to_numpy("float32")
obsT = obs.total_mm.to_numpy(float)

lib = pd.read_parquet(LIB)
libF = lib[FCOLS].to_numpy("float32")
libT = lib.gauge_mm.to_numpy(float)

rng = np.random.default_rng(0)
out = []
for lo, hi in BINS:
    om = (obsT > lo) & (obsT <= hi)
    lm = (libT > lo) & (libT <= hi)
    if om.sum() < 20 or lm.sum() < 100:
        out.append(dict(lo=lo, hi=min(hi, 1e6), gamma=1.0, target=None, current=None, n=0))
        continue
    target = float(max1(obsF[om]).mean())
    idx = np.where(lm)[0]
    if len(idx) > 30000:
        idx = rng.choice(idx, 30000, replace=False)
    sub = libF[idx]
    best = None
    for g in np.arange(0.3, 3.01, 0.05):
        d = abs(float(max1(power(sub, g)).mean()) - target)
        if best is None or d < best[0]:
            best = (d, float(g))
    cur = float(max1(sub).mean())
    out.append(dict(lo=lo, hi=min(hi, 1e6), gamma=best[1], target=target, current=cur, n=int(om.sum())))
    print(f"  {lo:>5.0f}-{hi if hi<1e9 else 'inf':>5} mm: target max1 {target:.3f} | library {cur:.3f} -> gamma {best[1]:.2f}")

json.dump(out, open(OUT, "w"), indent=2)
print(f"\nwritten: {OUT}")
