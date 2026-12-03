"""Bootstrap the sampling error of L-CV and L-skew at every station and duration."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "lmoment_errors.parquet")
B = 400
RNG = np.random.default_rng(42)

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

am = pd.read_parquet(AM); am = am[am.valid]
rows = []
for (sid, dur), g in am.groupby(["station_id", "duration_h"]):
    x = g.max_mm.to_numpy(float)
    n = len(x)
    if n < 15:
        continue
    l1, l2, t3 = lmoments(x)
    if not np.isfinite(t3):
        continue
    idx = RNG.integers(0, n, size=(B, n))
    bs = np.array([lmoments(x[i]) for i in idx])
    lcv_b = bs[:, 1] / bs[:, 0]
    lsk_b = bs[:, 2]
    rows.append(dict(station_id=sid, duration_h=dur, n=n,
                     lcv=float(l2 / l1), lskew=float(t3),
                     se_lcv=float(np.nanstd(lcv_b, ddof=1)),
                     se_lskew=float(np.nanstd(lsk_b, ddof=1))))

out = pd.DataFrame(rows)
out.to_parquet(OUT, index=False)
print(f"fits: {len(out)} -> {OUT}")
print(out[["se_lcv", "se_lskew"]].describe().loc[["mean", "50%", "max"]].round(3).to_string())
print("\nlargest L-skew errors:")
print(out.nlargest(6, "se_lskew")[["station_id", "duration_h", "n", "lskew", "se_lskew"]].round(3).to_string(index=False))
