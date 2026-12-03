"""Indicative design depths for Kilinochchi district.

Kilinochchi has one gauge (Irranamadu, eight years), so no local frequency analysis
is possible. The district is served by the interpolated 1 km surface, summarised here
with the band and with the gauges that actually drive it, so the assumption is visible.
"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
DIST = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "07_products", "kilinochchi_indicative.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
RES = 1000.0

g = pd.read_parquet(GRID)
poly = gpd.read_file(DIST)
poly = poly[poly.adm2_pcode == "LK45"].to_crs(4326)
pts = gpd.GeoDataFrame(g[["x", "y", "lon", "lat"]], geometry=gpd.points_from_xy(g.lon, g.lat), crs=4326)
inside = gpd.sjoin(pts, poly[["geometry"]], how="inner", predicate="within")
cells = g[g.index.isin(inside.index)]
print(f"Kilinochchi cells: {len(cells)}")

u = xr.open_dataset(UNC)
xmin, ymax = g.x.min() - RES / 2, g.y.max() + RES / 2
col = ((cells.x.to_numpy() - xmin) / RES).astype(int)
row = ((ymax - cells.y.to_numpy()) / RES).astype(int)

rows = []
for d in DUR:
    for T in RET:
        v = cells[f"d{d}h_T{T}"].to_numpy(float)
        lo = u.lower_ratio.sel(duration_h=d, return_period=T).values[row, col]
        up = u.upper_ratio.sel(duration_h=d, return_period=T).values[row, col]
        rows.append(dict(duration_h=d, return_period=T,
                         depth_mm=float(np.median(v)),
                         p10_mm=float(np.percentile(v, 10)),
                         p90_mm=float(np.percentile(v, 90)),
                         lower_mm=float(np.median(v * lo)),
                         upper_mm=float(np.median(v * up)),
                         n_cells=len(v)))
out = pd.DataFrame(rows)
out["status"] = "indicative_no_local_gauge"
out.to_csv(OUT, index=False)
print(f"written: {OUT}")
print(out[out.return_period == 100][["duration_h", "depth_mm", "lower_mm", "upper_mm"]].round(0).to_string(index=False))

st = pd.read_csv(ST)[["station_id", "station_name", "longitude", "latitude", "complete_years", "suitability"]]
clon, clat = 80.40, 9.38
st["dist_km"] = np.hypot((st.longitude - clon) * 111.32 * np.cos(np.radians(clat)),
                         (st.latitude - clat) * 110.57)
near = st[st.dist_km < 60].sort_values("dist_km")
print("\nGauges within 60 km of Kilinochchi town (these drive the interpolation):")
print(near[["station_id", "station_name", "dist_km", "complete_years", "suitability"]].round(1).to_string(index=False))
