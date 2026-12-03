"""Spatial outlier screen: flag gauge-days far above their neighbours."""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "spatial_outliers.csv")

RADIUS_KM = 100.0
MIN_NEIGHBOURS = 3
ABS_MM = 150.0
RATIO = 3.0

st = pd.read_csv(ST)[["station_id", "station_name", "longitude", "latitude"]]
st = st.dropna(subset=["longitude", "latitude"]).reset_index(drop=True)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary]
obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
wide = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first")
print(f"grid: {wide.shape[0]} days x {wide.shape[1]} stations")

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    x = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(x))

ids = wide.columns.tolist()
coord = st.set_index("station_id")[["longitude", "latitude"]]

rows = []
for sid in ids:
    if sid not in coord.index:
        continue
    lon0, lat0 = coord.loc[sid]
    near = [s for s in ids if s != sid
            and hav(lon0, lat0, coord.loc[s, "longitude"], coord.loc[s, "latitude"]) <= RADIUS_KM]
    if len(near) < MIN_NEIGHBOURS:
        continue
    nmed = wide[near].median(axis=1, skipna=True)
    cnt = wide[near].notna().sum(axis=1)
    val = wide[sid]
    ratio = val / nmed.where(nmed > 1.0)
    flag = (val >= ABS_MM) & (cnt >= MIN_NEIGHBOURS) & (ratio >= RATIO)
    for d in wide.index[flag.fillna(False).to_numpy()]:
        rows.append(dict(station_id=sid, date=d, value_mm=float(val.loc[d]),
                         neighbour_median=float(nmed.loc[d]), ratio=float(ratio.loc[d]),
                         n_neighbours=int(cnt.loc[d])))

out = pd.DataFrame(rows).sort_values("ratio", ascending=False)
out.to_csv(OUT, index=False)
print(f"flagged station-days: {len(out)} -> {OUT}")
if len(out):
    print(f"stations affected: {out.station_id.nunique()}")
    print(out.head(12).to_string(index=False, float_format=lambda v: f"{v:.1f}"))
