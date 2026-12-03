"""How much does each station's largest annual maximum drive its 100-year estimate?"""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "top_value_influence.csv")

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_from_lmom(l1, l2, t3):
    t3 = float(np.clip(t3, -0.9, 0.9))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        alpha = l2 / math.log(2); return l1 - 0.5772156649 * alpha, alpha, 0.0
    g = math.gamma(1 + k)
    alpha = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - alpha * (1 - g) / k, alpha, k

def q100(v):
    l1, l2, t3 = lmoments(v)
    if not np.isfinite(t3) or l2 <= 0:
        return np.nan
    xi, al, k = gev_from_lmom(l1, l2, t3)
    y = -math.log(0.99)
    return xi - al * math.log(y) if abs(k) < 1e-6 else xi + al / k * (1 - y ** k)

a = pd.read_parquet(SRC)
a = a[a.valid]
rows = []
for (sid, dur), g in a.groupby(["station_id", "duration_h"]):
    x = g.max_mm.to_numpy()
    if len(x) < 15:
        continue
    full = q100(x)
    wo = q100(np.delete(x, np.argmax(x)))
    if not np.isfinite(full) or full <= 0:
        continue
    rows.append(dict(station_id=sid, duration_h=dur, n=len(x), full_100yr=full,
                     without_top_100yr=wo, change_pct=(wo - full) / full * 100,
                     top_mm=float(x.max()), second_mm=float(np.sort(x)[-2]),
                     top_ratio=float(x.max() / np.median(x))))

r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(f"fits: {len(r)}")
print(f"median change dropping the top value: {r.change_pct.median():.1f}%")
print(f"|change| > 25%: {int((r.change_pct.abs() > 25).sum())} | > 50%: {int((r.change_pct.abs() > 50).sum())}")
print(f"stations with any fit changing >50%: {r[r.change_pct.abs() > 50].station_id.nunique()}")
print("\nJaffna (SL-0129):")
print(r[r.station_id == "SL-0129"].round(1).to_string(index=False))
