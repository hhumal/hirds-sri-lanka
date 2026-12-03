"""Export lower/upper uncertainty ratios on the 1 km grid and plot the 100-year band."""
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNC = os.path.join(ROOT, "data", "04_derived", "idf_uncertainty.csv")
GRID = os.path.join(ROOT, "data", "05_reference", "grid_1km.parquet")
IDFG = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "national_ddf_1km_uncertainty.nc")
FIGDIR = os.path.join(ROOT, "data", "04_derived", "map_layers")
RES = 1000.0

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

g = pd.read_parquet(GRID)
miss = ~np.isfinite(g.elev.to_numpy())
if miss.any():
    v = ~miss
    nn = cKDTree(g.loc[v, ["x", "y"]].to_numpy()).query(g.loc[miss, ["x", "y"]].to_numpy())[1]
    g.loc[miss, "elev"] = g.loc[v, "elev"].to_numpy()[nn]
    g.loc[miss, "elev_sd"] = 0.0
    print(f"filled {int(miss.sum())} missing elevations")
u = pd.read_csv(UNC)
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna()
tr = Transformer.from_crs(4326, 5235, always_xy=True)
st["x"], st["y"] = tr.transform(st.longitude.to_numpy(), st.latitude.to_numpy())
tree = cKDTree(g[["x", "y"]].to_numpy())
_, idx = tree.query(st[["x", "y"]].to_numpy())
st["elev"] = g.elev.to_numpy()[idx]
u = u.merge(st[["station_id", "x", "y", "elev"]], on="station_id", how="inner")
u["r_low"] = u.r_lower
u["r_up"] = u.r_upper

GX = np.column_stack([g.x.to_numpy() / 1000.0, g.y.to_numpy() / 1000.0, g.elev.to_numpy() / 100.0])

def field(df, col):
    v = df[col].to_numpy(float)
    x = df.x.to_numpy(float); y = df.y.to_numpy(float); e = df.elev.to_numpy(float)
    ok = np.isfinite(v) & np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    X = np.column_stack([x[ok] / 1000.0, y[ok] / 1000.0, e[ok] / 100.0])
    if len(X) < 20:
        return np.full(len(GX), np.nanmedian(v[ok]) if ok.any() else 1.0)
    X = X + np.random.default_rng(0).normal(0, 1e-4, X.shape)
    rbf = RBFInterpolator(X, v[ok], kernel="thin_plate_spline", smoothing=1e-2)
    return rbf(GX)

lo = np.empty((len(DUR), len(RET), len(g)), dtype="float32")
up = np.empty_like(lo)
for i, d in enumerate(DUR):
    for j, T in enumerate(RET):
        sub = u[(u.duration_h == d) & (u.return_period == T)]
        if len(sub) < 20:
            lo[i, j], up[i, j] = 0.75, 1.35
            continue
        lo[i, j] = np.clip(field(sub, "r_low"), 0.35, 1.0)
        up[i, j] = np.clip(field(sub, "r_up"), 1.0, 2.5)
    print(f"  {d}h: lower {lo[i].mean():.2f} | upper {up[i].mean():.2f}")

# a published depth must not fall as duration or return period rises; enforce that on the
# applied product (central x ratio) and store back the effective ratios
gg = pd.read_parquet(IDFG)
if not (len(gg) == len(g) and np.allclose(gg.x.to_numpy(), g.x.to_numpy())
        and np.allclose(gg.y.to_numpy(), g.y.to_numpy())):
    gg = g[["x", "y"]].merge(gg, on=["x", "y"], how="left")
C = np.stack([[gg[f"d{d}h_T{T}"].to_numpy("float32") for T in RET] for d in DUR])
lo_d, up_d = C * lo, C * up
for _ in range(4):
    lo_d = np.maximum.accumulate(np.maximum.accumulate(lo_d, axis=0), axis=1)
    up_d = np.maximum.accumulate(np.maximum.accumulate(up_d, axis=0), axis=1)
with np.errstate(divide="ignore", invalid="ignore"):
    lo = np.where(C > 0, lo_d / C, 1.0).astype("float32")
    up = np.where(C > 0, up_d / C, 1.0).astype("float32")
print(f"  bounds raised to keep depth monotone: lower max {np.nanmax(lo):.2f}, upper max {np.nanmax(up):.2f}")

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

cube_lo = np.stack([[to_grid(lo[i, j]) for j in range(len(RET))] for i in range(len(DUR))])
cube_up = np.stack([[to_grid(up[i, j]) for j in range(len(RET))] for i in range(len(DUR))])

land = np.zeros((ny, nx), dtype=bool)
land[row, col] = True
cube_lo[:, :, ~land] = np.nan
cube_up[:, :, ~land] = np.nan

ds = xr.Dataset(
    {"lower_ratio": (("duration_h", "return_period", "y", "x"), cube_lo),
     "upper_ratio": (("duration_h", "return_period", "y", "x"), cube_up)},
    coords={"duration_h": DUR, "return_period": RET, "y": ys, "x": xs},
    attrs={"title": "Multiplicative uncertainty band on the 1 km DDF surface",
           "note": "lower/upper = depth x ratio; derived from bootstrapped L-skew error",
           "crs": "EPSG:5235"})
ds.to_netcdf(OUT, encoding={k: {"zlib": True, "complevel": 2} for k in ("lower_ratio", "upper_ratio")})
print(f"written: {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)")

# plot 100-year, 24-hour band
i, j = DUR.index(24), RET.index(100)
a_lo, a_up = cube_lo[i, j], cube_up[i, j]
fig, axes = plt.subplots(1, 2, figsize=(11, 8), dpi=300)
for ax, arr, t in ((axes[0], a_lo, "lower bound (ratio)"), (axes[1], a_up, "upper bound (ratio)")):
    im = ax.imshow(arr, extent=[xmin / 1000, xmax / 1000, ymin / 1000, ymax / 1000],
                   origin="upper", cmap="RdYlBu_r" if "upper" in t else "RdYlBu",
                   vmin=np.nanpercentile(arr, 2), vmax=np.nanpercentile(arr, 98))
    ax.set_title(f"100-yr, 24-h {t}")
    fig.colorbar(im, ax=ax, shrink=0.6)
fig.tight_layout()
p = os.path.join(FIGDIR, "uncertainty_100yr_24h.png")
fig.savefig(p); plt.close(fig)
print(f"figure: {p}")
