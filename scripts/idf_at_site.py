"""At-site IDF from annual maxima using L-moments and a GEV fit (HIRDS-style)."""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "idf_at_site.parquet")
MIN_YEARS = 15
RETURNS = [2, 5, 10, 20, 25, 50, 100]

def lmoments(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    l1 = x.mean()
    i = np.arange(1, n + 1)
    b0 = l1
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    t3 = l3 / l2 if l2 > 0 else np.nan
    return l1, l2, t3

def gev_from_lmom(l1, l2, t3):
    t3 = float(np.clip(t3, -0.9, 0.9))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = 7.8590 * c + 2.9554 * c * c
    k = float(np.clip(k, -0.5, 0.5))
    if abs(k) < 1e-6:
        alpha = l2 / math.log(2)
        xi = l1 - 0.5772156649 * alpha
        return xi, alpha, 0.0
    g = math.gamma(1 + k)
    alpha = l2 * k / (g * (1 - 2 ** (-k)))
    xi = l1 - alpha * (1 - g) / k
    return xi, alpha, k

def gev_q(p, xi, alpha, k):
    # Hosking GEV: x(p) = xi + alpha/k * (1 - (-ln p)^k), p = non-exceedance
    y = -math.log(p)
    if abs(k) < 1e-6:
        return xi - alpha * math.log(y)
    return xi + alpha / k * (1 - y ** k)

a = pd.read_parquet(SRC)
a = a[a.valid]
print(f"valid annual maxima rows: {len(a)}")

rows = []
for (sid, dur), g in a.groupby(["station_id", "duration_h"]):
    x = g.max_mm.to_numpy()
    if len(x) < MIN_YEARS:
        continue
    l1, l2, t3 = lmoments(x)
    if not np.isfinite(t3):
        continue
    xi, alpha, k = gev_from_lmom(l1, l2, t3)
    rmed = float(np.median(x))
    for T in RETURNS:
        rows.append(dict(station_id=sid, duration_h=dur, return_period=T,
                         depth_mm=float(gev_q(1 - 1 / T, xi, alpha, k)),
                         n_years=len(x), rmed_mm=rmed, l_cv=l2 / l1, l_skew=t3,
                         gev_k=k))

out = pd.DataFrame(rows)
out.to_parquet(OUT, index=False)
print(f"stations fitted: {out.station_id.nunique()} | rows: {len(out)} -> {OUT}")

piv = out[out.return_period == 100].pivot_table(index="station_id", columns="duration_h", values="depth_mm")
print("\n100-year depth (mm) across stations:")
print(piv.describe().loc[["mean", "50%", "min", "max"]].round(1).to_string())
print("\nGEV shape param (mean by duration):")
print(out.groupby("duration_h").gev_k.mean().round(3).to_string())
