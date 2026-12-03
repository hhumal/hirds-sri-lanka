"""Mosaic the ALOS DEM onto a 1 km SLD99 grid with mean elevation and sub-grid relief."""
import os, glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.features import rasterize
import geopandas as gpd
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEM = os.path.join(ROOT, "DEM")
BND = os.path.join(ROOT, "data", "05_reference", "boundaries", "lka_admin0.geojson")
OUT_TIF = os.path.join(ROOT, "data", "05_reference", "grid_1km_elev.tif")
OUT = os.path.join(ROOT, "data", "05_reference", "grid_1km.parquet")
RES = 1000.0

files = sorted(glob.glob(os.path.join(DEM, "ALOS_DEM_T*.tif")))
print(f"tiles: {len(files)}")

b = gpd.read_file(BND).to_crs(5235)
minx, miny, maxx, maxy = b.total_bounds
minx = np.floor(minx / RES) * RES; miny = np.floor(miny / RES) * RES
maxx = np.ceil(maxx / RES) * RES; maxy = np.ceil(maxy / RES) * RES
width = int((maxx - minx) / RES); height = int((maxy - miny) / RES)
transform = from_origin(minx, maxy, RES, RES)
print(f"target grid: {width} x {height} = {width*height} cells at {RES:.0f} m")

sum_z = np.zeros((height, width), dtype="float64")
sum_z2 = np.zeros_like(sum_z)
count = np.zeros_like(sum_z)
dst = np.full((height, width), np.nan, dtype="float32")

for f in files:
    with rasterio.open(f) as s:
        z = s.read(1).astype("float32")
        z[z == s.nodata] = np.nan
        src_t, src_c, src_n = s.transform, s.crs, s.nodata
    for arr, acc in ((z, sum_z), (z * z, sum_z2)):
        dst[:] = np.nan
        reproject(arr, dst, src_transform=src_t, src_crs=src_c,
                  dst_transform=transform, dst_crs="EPSG:5235",
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        ok = np.isfinite(dst)
        acc[ok] += dst[ok]
        if acc is sum_z:
            count[ok] += 1

mean = np.where(count > 0, sum_z / np.maximum(count, 1), np.nan)
mean2 = np.where(count > 0, sum_z2 / np.maximum(count, 1), np.nan)
sd = np.sqrt(np.maximum(mean2 - mean ** 2, 0))

# mask to land
inside = rasterize([(geom, 1) for geom in b.geometry], out_shape=(height, width),
                   transform=transform, fill=0, dtype="uint8").astype(bool)
elev = np.where(inside, mean, np.nan).astype("float32")
elev_sd = np.where(inside, sd, np.nan).astype("float32")
print(f"land cells: {int(inside.sum())} | elevation {np.nanmin(elev):.0f}-{np.nanmax(elev):.0f} m")

with rasterio.open(OUT_TIF, "w", driver="GTiff", height=height, width=width, count=1,
                   dtype="float32", crs="EPSG:5235", transform=transform,
                   nodata=np.nan, compress="deflate") as d:
    d.write(elev, 1)

rows, cols = np.where(inside)
x = minx + (cols + 0.5) * RES
y = maxy - (rows + 0.5) * RES
tr = Transformer.from_crs(5235, 4326, always_xy=True)
lon, lat = tr.transform(x, y)
grid = pd.DataFrame(dict(x=x, y=y, lon=lon, lat=lat,
                         elev=elev[rows, cols], elev_sd=elev_sd[rows, cols]))
grid.to_parquet(OUT, index=False)
print(f"written: {OUT} ({len(grid)} cells)")
print(grid[["elev", "elev_sd"]].describe().loc[["mean", "50%", "min", "max"]].round(0).to_string())
