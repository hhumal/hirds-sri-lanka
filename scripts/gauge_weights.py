"""Score every gauge on record length, completeness and spatial consistency.

Used only if the agency will not state instrument type and resolution: the three
terms are measurable from data already held, and the product is a defensible
stand-in for metadata quality. It is a down-weighting, not a rejection - a gauge
that disagrees with its neighbours may simply sit in a real rainfall gradient.
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
RADIUS_KM = 100.0

st = pd.read_csv(ST)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs.date)
by_date = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first")

pts = st.dropna(subset=["longitude", "latitude"])
xy_m = np.column_stack([pts.longitude.to_numpy() * 111.32 * np.cos(np.radians(pts.latitude.to_numpy())),
                        pts.latitude.to_numpy() * 110.57])
tree = cKDTree(xy_m)
ids = pts.station_id.to_numpy()

rows = []
for i, sid in enumerate(ids):
    o = obs[obs.station_id == sid]
    years = o.groupby(o.date.dt.year).size()
    n_years = int((years >= 330).sum())
    span_years = max((o.date.max() - o.date.min()).days / 365.25, 1.0)
    complete = min(1.0, float(o.shape[0]) / (365.25 * span_years))
    nb = [ids[j] for j in tree.query_ball_point(xy_m[i], RADIUS_KM) if ids[j] != sid]
    rate = np.nan
    if nb:
        h = o[o.rainfall_mm >= 50]
        mat = by_date.reindex(index=h.date.to_numpy(), columns=nb).to_numpy(float)
        cnt = np.sum(np.isfinite(mat), axis=1)
        med = np.nanmedian(mat, axis=1)
        ok = (cnt >= 3) & np.isfinite(med) & (med > 0)
        if ok.sum() >= 5:
            ratio = h.rainfall_mm.to_numpy(float)[ok] / med[ok]
            typ = np.median(ratio)
            rate = float(np.mean(ratio > 3 * typ))
    rows.append(dict(station_id=sid, usable_years=n_years, completeness=round(complete, 3),
                     inconsistency=round(rate, 3) if np.isfinite(rate) else np.nan,
                     n_neighbours=len(nb)))

w = pd.DataFrame(rows)
w["length_term"] = np.clip(w.usable_years / 30.0, 0.2, 1.0)
w["consistency_term"] = np.where(w.inconsistency.notna(), 1.0 - w.inconsistency, 0.85)
w["weight_raw"] = w.length_term * w.completeness * w.consistency_term
w["weight"] = (w.weight_raw / w.weight_raw.mean()).round(3)
w = w.sort_values("weight")
w.to_csv(OUT, index=False)
print(f"written: {OUT} ({len(w)} gauges)")
print(w.weight.describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_string())
print("\nlowest-weighted gauges:")
print(w.head(12).to_string(index=False))
print("\nfour northern targets:")
print(w[w.station_id.isin(["SL-0129", "SL-0189", "SL-0294", "SL-0128"])].to_string(index=False))
