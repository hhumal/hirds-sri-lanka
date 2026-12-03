"""Publish the lower uncertainty band for the Northern Province until it is verified.

Jaffna, Mannar, Vavuniya, Mullaitivu and Kilinochchi carry the least independent
observations in the network (Kilinochchi has one 8-year gauge). Until their records
are checked against charts, the published value for those districts is the lower
bound of the 90% band rather than the central estimate.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
DIST = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
OUT = os.path.join(ROOT, "data", "04_derived", "northern_provisional.parquet")
SUM = os.path.join(ROOT, "data", "04_derived", "northern_provisional_summary.csv")
FIG = os.path.join(ROOT, "data", "04_derived", "map_layers", "northern_lower_band_100yr_24h.png")
RES = 1000.0

NORTH = {"LK41": "Jaffna", "LK42": "Mannar", "LK43": "Vavuniya",
         "LK44": "Mullaitivu", "LK45": "Kilinochchi"}
DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

g = pd.read_parquet(GRID)
cells = gpd.GeoDataFrame(g[["x", "y", "lon", "lat"]],
                         geometry=gpd.points_from_xy(g.lon, g.lat), crs="EPSG:4326")
dist = gpd.read_file(DIST)[["adm2_pcode", "geometry"]]
dist = dist[dist.adm2_pcode.isin(NORTH)]
j = gpd.sjoin(cells, dist, how="inner", predicate="within")
keep = j[~j.index.duplicated()]
cell_idx = keep.index.to_numpy()
print(f"northern cells: {len(cell_idx)} of {len(g)} | "
      + ", ".join(f"{NORTH[p]} {int((keep.adm2_pcode == p).sum())}" for p in NORTH))

u = xr.open_dataset(UNC)
xmin, xmax = g.x.min() - RES / 2, g.x.max() + RES / 2
ymax = g.y.max() + RES / 2
col = ((g.x.to_numpy() - xmin) / RES).astype(int).clip(0, u.sizes["x"] - 1)
row = ((ymax - g.y.to_numpy()) / RES).astype(int).clip(0, u.sizes["y"] - 1)

sub = g.loc[cell_idx]
frames = []
for d in DUR:
    for T in RET:
        cc = f"d{d}h_T{T}"
        if cc not in g.columns:
            continue
        lo = u.lower_ratio.sel(duration_h=d, return_period=T).to_numpy()[row[cell_idx], col[cell_idx]]
        up = u.upper_ratio.sel(duration_h=d, return_period=T).to_numpy()[row[cell_idx], col[cell_idx]]
        central = sub[cc].to_numpy(float)
        frames.append(pd.DataFrame(dict(
            x=sub.x.to_numpy(), y=sub.y.to_numpy(), lon=sub.lon.to_numpy(), lat=sub.lat.to_numpy(),
            district=keep.adm2_pcode.map(NORTH).to_numpy(),
            duration_h=d, return_period=T,
            central_mm=central,
            lower_ratio=lo, lower_mm=central * lo,
            upper_mm=central * up,
        )))
out = pd.concat(frames, ignore_index=True)
out["published"] = "provisional_lower_band"
# The ratio is interpolated per duration and return period, so the product can invert the
# central curve in either direction. A published design depth must not fall with duration
# or with return period; fit the table to be non-decreasing on both axes.
def pava(y):
    v, w = [], []
    for yi in np.asarray(y, float):
        v.append(yi); w.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            v2, w2 = v.pop(), w.pop()
            v1, w1 = v.pop(), w.pop()
            v.append((v1 * w1 + v2 * w2) / (w1 + w2)); w.append(w1 + w2)
    return np.repeat(v, w)[:len(y)]

out = out.sort_values(["x", "y", "duration_h", "return_period"]).reset_index(drop=True)
nc = len(out) // (len(DUR) * len(RET))
L = out.lower_mm.to_numpy(float).reshape(nc, len(DUR), len(RET))
for _ in range(25):
    bad_d = bad_t = 0
    for c in range(nc):
        for j in range(len(RET)):
            col = L[c, :, j]
            if np.any(np.diff(col) < -1e-9):
                L[c, :, j] = pava(col); bad_d += 1
        for d in range(len(DUR)):
            row = L[c, d, :]
            if np.any(np.diff(row) < -1e-9):
                L[c, d, :] = pava(row); bad_t += 1
    if bad_d == 0 and bad_t == 0:
        break
out["lower_mm"] = L.reshape(-1)
bad_d = int((out.lower_mm < out.groupby(["x", "y", "return_period"]).lower_mm.shift() - 1e-6).sum())
bad_t = int((out.lower_mm < out.groupby(["x", "y", "duration_h"]).lower_mm.shift() - 1e-6).sum())
print(f"monotonicity: duration violations {bad_d}, return-period violations {bad_t}")
out.to_parquet(OUT, index=False)
print(f"written: {OUT} ({len(out)} rows)")

s = (out[out.return_period == 100]
     .groupby(["district", "duration_h"])
     .agg(cells=("central_mm", "size"), central=("central_mm", "median"),
          published_lower=("lower_mm", "median"), ratio=("lower_ratio", "median"))
     .round(1).reset_index())
s.to_csv(SUM, index=False)
print(f"written: {SUM}")
print("\n100-year medians by district (mm), published value = lower band:")
print(s[s.duration_h.isin([1, 6, 24, 120])].to_string(index=False))

i, T = 24, 100
v = out[(out.duration_h == i) & (out.return_period == T)]
fig, ax = plt.subplots(figsize=(8, 9), dpi=140)
sc = ax.scatter(v.lon, v.lat, c=v.lower_mm, s=4, cmap="YlOrRd", vmin=np.percentile(v.lower_mm, 5),
                vmax=np.percentile(v.lower_mm, 95))
ax.set_title(f"Northern Province — 100-yr, 24-h\npublished depth (lower uncertainty band)")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_aspect("equal")
fig.colorbar(sc, ax=ax, shrink=0.6, label="mm")
for p, nm in NORTH.items():
    pts = v[v.district == nm]
    if len(pts):
        ax.annotate(nm, (pts.lon.mean(), pts.lat.mean()), fontsize=9, ha="center",
                    color="black", weight="bold")
fig.tight_layout()
fig.savefig(FIG)
print(f"figure: {FIG}")
