"""Uncertainty bands for the station DDF estimates, from the bootstrapped L-skew error."""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ERR = os.path.join(ROOT, "data", "04_derived", "lmoment_errors.parquet")
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
FIN = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "idf_uncertainty.csv")

RET = [2, 5, 10, 20, 25, 50, 100, 250]
Z = 1.96

def gp(l1, l2, t3):
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        a = l2 / math.log(2); return l1 - 0.5772156649 * a, a, 0.0
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - a * (1 - g) / k, a, k

def q(T, xi, a, k):
    y = -math.log(1 - 1 / T)
    return xi - a * math.log(y) if abs(k) < 1e-6 else xi + a / k * (1 - y ** k)

def depth(rmed, lcv, t3, T):
    xi, a, k = gp(1, lcv, t3)
    return rmed * q(T, xi, a, k) / q(2, xi, a, k)

err = pd.read_parquet(ERR).set_index(["station_id", "duration_h"])
am = pd.read_parquet(AM); am = am[am.valid]
rmed = am.groupby(["station_id", "duration_h"]).max_mm.median()
fin = pd.read_parquet(FIN).set_index(["station_id", "duration_h", "return_period"]).depth_mm

rows = []
for (sid, dur), e in err.iterrows():
    r = rmed.get((sid, dur))
    if not np.isfinite(r):
        continue
    for T in RET:
        c = depth(r, e.lcv, e.lskew, T)
        lo = depth(r, e.lcv, max(e.lskew - Z * e.se_lskew, -0.5), T)
        hi = depth(r, e.lcv, min(e.lskew + Z * e.se_lskew, 0.6), T)
        rows.append(dict(station_id=sid, duration_h=dur, return_period=T,
                         at_site_mm=c, lower_mm=min(lo, hi), upper_mm=max(lo, hi),
                         regional_mm=fin.get((sid, dur, T), np.nan),
                         lskew=e.lskew, se_lskew=e.se_lskew, n=int(e.n)))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"rows: {len(out)} -> {OUT}")
t = out[out.return_period == 100]
t = t.assign(band=(t.upper_mm - t.lower_mm) / t.at_site_mm * 100)
print("\n100-year band width (% of central), by duration:")
print(t.groupby("duration_h").band.median().round(0).to_string())
print("\nstations with the widest bands:")
print(t.nlargest(5, "band")[["station_id", "duration_h", "lskew", "se_lskew",
                             "lower_mm", "at_site_mm", "upper_mm"]].round(2).to_string(index=False))
