"""Leave-one-gauge-out validation of the station DDF surface.

For each gauge, every other gauge is used to interpolate its design depths, and the
prediction is compared with the gauge's own value. This is the map's predictive
skill: how well a location is estimated from its neighbours.

The interpolation is refitted per held-out gauge with the same thin-plate spline the
national map uses. Donor sets inside the regional analysis are not reshuffled, which
makes the result very slightly optimistic; the effect is second order because a
single gauge enters only a few regions.
"""
import os, math
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "loo_map_validation.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

ddf = pd.read_parquet(DDF)
st = pd.read_csv(ST)[["station_id", "longitude", "latitude", "elevation_dem_m"]].dropna()
tr = Transformer.from_crs(4326, 5235, always_xy=True)
st["x"], st["y"] = tr.transform(st.longitude.to_numpy(), st.latitude.to_numpy())
st = st.set_index("station_id")
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()

piv = ddf.pivot_table(index="station_id", columns=["duration_h", "return_period"], values="depth_mm")
piv = piv.dropna(how="all")
ids = [s for s in piv.index if s in st.index]
X = np.column_stack([st.loc[ids, "x"] / 1000.0, st.loc[ids, "y"] / 1000.0,
                     st.loc[ids, "elevation_dem_m"] / 100.0])
V = piv.loc[ids].to_numpy(float)
print(f"stations {len(ids)} | depth columns {V.shape[1]}")

tree = cKDTree(X[:, :2])
pred = np.full_like(V, np.nan)
idx = np.arange(len(ids))
for k in range(len(ids)):
    keep = idx != k
    for j in range(V.shape[1]):
        if not np.isfinite(V[k, j]):
            continue
        m = keep & np.isfinite(V[:, j])
        if m.sum() < 30:
            continue
        f = RBFInterpolator(X[m], V[m, j], kernel="thin_plate_spline", smoothing=1e-2)
        pred[k, j] = float(f(X[k:k + 1])[0])
    if (k + 1) % 40 == 0:
        print(f"  {k + 1}/{len(ids)}", flush=True)

cols = list(piv.columns)
rows = []
for k, sid in enumerate(ids):
    for j, (dur, T) in enumerate(cols):
        obs, pr = V[k, j], pred[k, j]
        if not (np.isfinite(obs) and np.isfinite(pr)) or obs <= 0:
            continue
        rows.append(dict(station_id=sid, duration_h=int(dur), return_period=int(T),
                         observed_mm=obs, predicted_mm=pr,
                         rel_err_pct=(pr - obs) / obs * 100, gauge_weight=gw.get(sid, 1.0)))
o = pd.DataFrame(rows)
o.to_csv(OUT, index=False)
print(f"written: {OUT} ({len(o)} rows)")

print("\npredictive error by duration (all return periods):")
print(o.groupby("duration_h").rel_err_pct.agg(
    bias_median="median", abs_median=lambda x: x.abs().median(),
    abs_p90=lambda x: x.abs().quantile(.9), n="size").round(1).to_string())

print("\nat the 100-year return period:")
q = o[o.return_period == 100]
print(q.groupby("duration_h").rel_err_pct.agg(
    bias_median="median", abs_median=lambda x: x.abs().median(),
    abs_p90=lambda x: x.abs().quantile(.9)).round(1).to_string())

t = o.groupby("station_id").apply(
    lambda g: pd.Series({"bias": g.rel_err_pct.median(),
                         "abs_med": g.rel_err_pct.abs().median(),
                         "weight": g.gauge_weight.iloc[0]}), include_groups=False)
print("\nworst-predicted gauges (median absolute error):")
print(t.sort_values("abs_med", ascending=False).head(10).round(1).to_string())
print("\ncorrelation between predictive error and gauge weight: %.2f"
      % t.abs_med.corr(t.weight))
