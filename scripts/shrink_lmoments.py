"""Hierarchical shrinkage of L-moments toward the climatic-zone mean, weighted by sampling error."""
import os
import numpy as np
import pandas as pd
import geopandas as gpd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "lmoment_errors.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
ZONES = os.path.join(ROOT, "Map_Data", "climate_zones.shp")
OUT = os.path.join(ROOT, "data", "04_derived", "lmoments_shrunk.parquet")

z = gpd.read_file(ZONES)[["name", "geometry"]]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna()
g = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.longitude, st.latitude), crs=4326)
j = gpd.sjoin(g, z, how="left", predicate="within")[["station_id", "name"]]
j["group"] = j["name"].fillna("Intermediate zone").replace(
    {"Arid zone": "Dry zone", "Dry zone": "Dry zone"})
zone_of = dict(zip(j.station_id, j.group))

e = pd.read_parquet(SRC)
e["group"] = e.station_id.map(zone_of).fillna("Intermediate zone")

rows = []
for (grp, dur), g_ in e.groupby(["group", "duration_h"]):
    g_ = g_.copy()
    for col, secol in (("lskew", "se_lskew"), ("lcv", "se_lcv")):
        v = g_[col].to_numpy(float); se = g_[secol].to_numpy(float)
        w = 1.0 / np.maximum(se, 1e-4) ** 2
        mu = float((v * w).sum() / w.sum())
        tau2 = max(0.0, float(v.var(ddof=1) - np.mean(se ** 2)))
        post = (tau2 * v + se ** 2 * mu) / (tau2 + se ** 2) if tau2 > 0 else np.full_like(v, mu)
        g_[col + "_shrunk"] = post
        g_[col + "_mu"] = mu
        g_[col + "_tau2"] = tau2
        g_[col + "_weight"] = (tau2 / (tau2 + se ** 2)) if tau2 > 0 else 0.0
    rows.append(g_)

out = pd.concat(rows, ignore_index=True)
out.to_parquet(OUT, index=False)

print("zone means (24h):")
s = out[(out.duration_h == 24)].groupby("group").agg(
    n=("station_id", "size"),
    lskew_mu=("lskew_mu", "first"), lcv_mu=("lcv_mu", "first"),
    weight=("lskew_weight", "first"))
print(s.round(3).to_string())
print(f"\nwritten: {OUT}")
d = (out.lskew_shrunk - out.lskew).abs()
print(f"L-skew change: median {d.median():.3f}, max {d.max():.3f}")
