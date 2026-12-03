"""Export the national DDF surface as NetCDF and quicklook maps."""
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
OUT_NC = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km.nc")
FIGDIR = os.path.join(ROOT, "data", "04_derived", "map_layers")
os.makedirs(FIGDIR, exist_ok=True)

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
RES = 1000.0

g = pd.read_parquet(SRC)
xmin, xmax = g.x.min() - RES / 2, g.x.max() + RES / 2
ymin, ymax = g.y.min() - RES / 2, g.y.max() + RES / 2
nx = int(round((xmax - xmin) / RES)); ny = int(round((ymax - ymin) / RES))
xs = xmin + (np.arange(nx) + 0.5) * RES
ys = ymax - (np.arange(ny) + 0.5) * RES
col = ((g.x.to_numpy() - xmin) / RES).astype(int).clip(0, nx - 1)
row = ((ymax - g.y.to_numpy()) / RES).astype(int).clip(0, ny - 1)

def to_grid(v):
    a = np.full((ny, nx), np.nan, dtype="float32")
    a[row, col] = v
    return a

elev = to_grid(g.elev.to_numpy())
cube = np.empty((len(DUR), len(RET), ny, nx), dtype="float32")
for i, d in enumerate(DUR):
    for j, T in enumerate(RET):
        cube[i, j] = to_grid(g[f"d{d}h_T{T}"].to_numpy())

ds = xr.Dataset(
    {"depth_mm": (("duration_h", "return_period", "y", "x"), cube),
     "elevation_m": (("y", "x"), elev)},
    coords={"duration_h": DUR, "return_period": RET, "y": ys, "x": xs},
    attrs={"title": "Sri Lanka design rainfall depth (mm), 1 km SLD99 grid",
           "source": "gauge record 2000-2024 with MSWEP-derived sub-daily shapes",
           "crs": "EPSG:5235"})
ds.to_netcdf(OUT_NC, encoding={"depth_mm": {"zlib": True, "complevel": 2}})
print(f"written: {OUT_NC} ({os.path.getsize(OUT_NC)/1e6:.1f} MB)")

for d in (1, 24):
    i = DUR.index(d)
    a = cube[i, RET.index(100)]
    fig, ax = plt.subplots(figsize=(6, 9), dpi=400)
    im = ax.imshow(a, extent=[xmin / 1000, xmax / 1000, ymin / 1000, ymax / 1000],
                   origin="upper", cmap="YlGnBu", vmin=np.nanpercentile(a, 2),
                   vmax=np.nanpercentile(a, 98))
    ax.set_title(f"100-year, {d}-hour rainfall depth (mm)")
    ax.set_xlabel("SLD99 easting (km)"); ax.set_ylabel("northing (km)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="mm")
    fig.tight_layout()
    p = os.path.join(FIGDIR, f"depth_100yr_{d}h.png")
    fig.savefig(p); plt.close(fig)
    print(f"figure: {p}")
