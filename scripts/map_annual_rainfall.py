"""Map mean annual rainfall for Sri Lanka on the 1 km grid."""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from pyproj import Transformer
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import rasterio
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GRID = os.path.join(ROOT, "data", "05_reference", "grid_1km.parquet")
BND = os.path.join(ROOT, "data", "05_reference", "boundaries", "lka_admin0.geojson")
PNG = os.path.join(ROOT, "data", "04_derived", "map_annual_rainfall.png")
TIF = os.path.join(ROOT, "data", "04_derived", "map_annual_rainfall.tif")

st = pd.read_csv(ST)
st = st.dropna(subset=["longitude", "latitude", "mean_annual_mm"]).reset_index(drop=True)
print(f"stations with mean annual rainfall: {len(st)}")

grid = pd.read_parquet(GRID)
miss = ~np.isfinite(grid.elev.to_numpy())
if miss.any():
    v = ~miss
    nn = cKDTree(grid.loc[v, ["x", "y"]].to_numpy()).query(grid.loc[miss, ["x", "y"]].to_numpy())[1]
    grid.loc[miss, "elev"] = grid.loc[v, "elev"].to_numpy()[nn]

tr = Transformer.from_crs(4326, 5235, always_xy=True)
st["x"], st["y"] = tr.transform(st.longitude.to_numpy(), st.latitude.to_numpy())
_, idx = cKDTree(grid[["x", "y"]].to_numpy()).query(st[["x", "y"]].to_numpy())
st["elev"] = grid.elev.to_numpy()[idx]
st["elev"] = st.elev.fillna(st.elevation_dem_m).fillna(st.elev.median())

X = np.column_stack([st.x / 1000.0, st.y / 1000.0, st.elev / 100.0])
X = X + np.random.default_rng(0).normal(0, 1e-4, X.shape)
GX = np.column_stack([grid.x / 1000.0, grid.y / 1000.0, grid.elev / 100.0])
rbf = RBFInterpolator(X, st.mean_annual_mm.to_numpy(float),
                      kernel="thin_plate_spline", smoothing=1e-2)
at_grid, at_site = rbf(GX), rbf(X)
o = np.argsort(at_site)
ann = np.interp(at_grid, at_site[o], st.mean_annual_mm.to_numpy(float)[o])
print(f"mapped range: {ann.min():.0f}-{ann.max():.0f} mm | mean {ann.mean():.0f}")

xmin, xmax = grid.x.min(), grid.x.max()
ymin, ymax = grid.y.min(), grid.y.max()
res = 1000.0
nx = int(round((xmax - xmin) / res)) + 1
ny = int(round((ymax - ymin) / res)) + 1
col = np.round((grid.x - xmin) / res).astype(int)
row = np.round((ymax - grid.y) / res).astype(int)
arr = np.full((ny, nx), np.nan)
arr[row, col] = ann
from scipy.ndimage import distance_transform_edt
from rasterio.features import rasterize
grid_t = from_origin(xmin - res / 2, ymax + res / 2, res, res)
land = rasterize([(g, 1) for g in gpd.read_file(BND).to_crs(5235).geometry], out_shape=(ny, nx), transform=grid_t,
                 fill=0, dtype="uint8").astype(bool)
if not np.isfinite(arr[land]).all():    # fill inland holes only; sea stays empty
    ii = distance_transform_edt(~np.isfinite(arr), return_distances=False, return_indices=True)
    arr = np.where(land, arr[tuple(ii)], np.nan)

with rasterio.open(TIF, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="float32",
                   crs="EPSG:5235", transform=from_origin(xmin - res / 2, ymax + res / 2, res, res),
                   nodata=np.nan, compress="deflate") as d:
    d.write(arr.astype("float32"), 1)

bnd = gpd.read_file(BND).to_crs(5235)
fig, ax = plt.subplots(figsize=(7.2, 9.2), dpi=200)
levels = [750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000, 4500, 5000, 5500]
cmap = plt.get_cmap("YlGnBu", len(levels) - 1)
norm = BoundaryNorm(levels, cmap.N)
im = ax.imshow(arr, extent=[xmin - res / 2, xmax + res / 2, ymin - res / 2, ymax + res / 2],
               origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
bnd.boundary.plot(ax=ax, color="0.25", linewidth=0.8)
cs = ax.contour(np.linspace(xmin, xmax, nx), np.linspace(ymax, ymin, ny), arr,
                levels=[1000, 1500, 2000, 2500, 3000, 4000], colors="0.35",
                linewidths=0.45, alpha=0.8)
ax.clabel(cs, fmt="%d", fontsize=5, inline=True)
ax.scatter(st.x, st.y, s=3, c="k", alpha=0.55, linewidths=0)
ax.set_xlim(xmin - 2000, xmax + 2000); ax.set_ylim(ymin - 2000, ymax + 2000)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.035, pad=0.02, ticks=levels)
cb.set_label("Mean annual rainfall (mm)", fontsize=9)
cb.ax.tick_params(labelsize=7)
ax.set_title("Sri Lanka — mean annual rainfall", fontsize=13, pad=10)
fig.text(0.5, 0.055, f"{len(st)} gauges · thin-plate spline in easting, northing and elevation · 1 km grid",
         ha="center", fontsize=7.5, color="0.35")
fig.savefig(PNG, bbox_inches="tight", facecolor="white")
print(f"written {PNG}\nwritten {TIF}")

wet = (arr > 2500)
print(f"area above 2500 mm (wet zone): {100*np.nansum(wet)/np.isfinite(arr).sum():.1f}% of land")
print("station range: %.0f-%.0f mm" % (st.mean_annual_mm.min(), st.mean_annual_mm.max()))
