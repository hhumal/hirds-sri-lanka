"""Interpolate RMED and regional L-moments onto the 1 km grid and compute national DDF."""
import os, math
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
REG = os.path.join(ROOT, "data", "04_derived", "regions.csv")
GRID = os.path.join(ROOT, "data", "05_reference", "grid_1km.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "grid_1km_idf.parquet")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

grid = pd.read_parquet(GRID)
miss = ~np.isfinite(grid.elev.to_numpy())
if miss.any():
    v = ~miss
    nn = cKDTree(grid.loc[v, ["x", "y"]].to_numpy()).query(grid.loc[miss, ["x", "y"]].to_numpy())[1]
    grid.loc[miss, "elev"] = grid.loc[v, "elev"].to_numpy()[nn]
    grid.loc[miss, "elev_sd"] = 0.0
print(f"grid cells: {len(grid)} | filled {int(miss.sum())} missing elevations")

am = pd.read_parquet(AM); am = am[am.valid]
rmed = am.groupby(["station_id", "duration_h"]).max_mm.median().unstack()
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna()
tr = Transformer.from_crs(4326, 5235, always_xy=True)
st["x"], st["y"] = tr.transform(st.longitude.to_numpy(), st.latitude.to_numpy())

reg = pd.read_csv(REG).merge(st[["station_id", "x", "y"]], on="station_id", how="inner")
tree = cKDTree(grid[["x", "y"]].to_numpy())
_, idx = tree.query(reg[["x", "y"]].to_numpy())
reg["elev"] = grid.elev.to_numpy()[idx]
sr = pd.read_csv(ST)[["station_id", "elevation_dem_m"]]
reg = reg.merge(sr, on="station_id", how="left")
reg["elev"] = reg["elev"].fillna(reg["elevation_dem_m"])

GX = np.column_stack([grid.x.to_numpy() / 1000.0, grid.y.to_numpy() / 1000.0,
                      grid.elev.to_numpy() / 100.0])

def spline(values, x, y, elev, smoothing=1e-3):
    ok = np.isfinite(values) & np.isfinite(elev)
    X = np.column_stack([x[ok] / 1000.0, y[ok] / 1000.0, elev[ok] / 100.0])
    X = X + np.random.default_rng(0).normal(0, 1e-4, X.shape)   # break exact duplicates
    rbf = RBFInterpolator(X, values[ok], kernel="thin_plate_spline", smoothing=smoothing)
    return rbf(GX)

def spline_qq(values, x, y, elev, smoothing=1e-2):
    """Spline plus quantile matching so the wettest stations are not smoothed away."""
    ok = np.isfinite(values) & np.isfinite(elev)
    X = np.column_stack([x[ok] / 1000.0, y[ok] / 1000.0, elev[ok] / 100.0])
    X = X + np.random.default_rng(0).normal(0, 1e-4, X.shape)
    rbf = RBFInterpolator(X, values[ok], kernel="thin_plate_spline", smoothing=smoothing)
    at_grid, at_site, v = rbf(GX), rbf(X), values[ok]
    o = np.argsort(at_site)
    return np.interp(at_grid, at_site[o], v[o])

maps = {}
for dur in DUR:
    g = reg[reg.duration_h == dur].merge(
        rmed[[dur]].rename(columns={dur: "rmed"}), left_on="station_id",
        right_index=True, how="left")
    x, y, e = g.x.to_numpy(), g.y.to_numpy(), g.elev.to_numpy()
    maps[("rmed", dur)] = spline_qq(g.rmed.to_numpy(float), x, y, e)
    maps[("lcv", dur)] = np.clip(spline(g.reg_lcv.to_numpy(float), x, y, e), 0.02, 0.6)
    maps[("lskew", dur)] = spline(g.reg_lskew.to_numpy(float), x, y, e)
    r = maps[("rmed", dur)]
    print(f"  {dur}h: rmed {np.nanmin(r):.0f}-{np.nanmax(r):.0f} mm | "
          f"lcv {maps[('lcv', dur)].mean():.3f} | lskew {maps[('lskew', dur)].mean():.3f}")

depths = {}
for dur in DUR:
    lcv, lsk = maps[("lcv", dur)], maps[("lskew", dur)]
    t3 = np.clip(lsk, -0.6, 0.6)
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5)
    small = np.abs(k) < 1e-6
    kk = np.where(small, 1e-6, k)
    g1 = np.array([math.gamma(1 + v) for v in np.clip(kk, -0.5, 0.5)])
    a_ = np.where(small, lcv / math.log(2), lcv * kk / (g1 * (1 - 2 ** (-kk))))
    xi = np.where(small, 1.0 - 0.5772156649 * a_, 1.0 - a_ * (1 - g1) / kk)
    def q_of(T):
        y = -math.log(1 - 1 / T)
        return np.where(small, xi - a_ * math.log(y), xi + a_ / kk * (1 - y ** kk))
    q2 = q_of(2)
    for T in RET:
        depths[(dur, T)] = maps[("rmed", dur)] * (q_of(T) / q2)

# blend gauge-derived estimates into cells within 2 km of a gauge (HIRDS 3.3)
rd = pd.read_parquet(os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet"))
stall = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().reset_index(drop=True)
stall["x"], stall["y"] = tr.transform(stall.longitude.to_numpy(), stall.latitude.to_numpy())
tree2 = cKDTree(stall[["x", "y"]].to_numpy())
d4, i4 = tree2.query(np.column_stack([grid.x, grid.y]), k=4, distance_upper_bound=2000.0)
valid = np.isfinite(d4)
w = np.where(valid, 1.0 - d4 / 2000.0, 0.0)
i4c = np.where(valid, i4, 0)
Wsum = w.sum(axis=1); Wmax = w.max(axis=1)
nblend = 0
for key in depths:
    dur, T = key
    sv = rd[(rd.duration_h == dur) & (rd.return_period == T)].set_index("station_id").depth_mm
    sarr = stall.station_id.map(sv).to_numpy(float)
    sarr = np.where(np.isfinite(sarr), sarr, np.nanmean(sarr))
    num = (w * sarr[i4c]).sum(axis=1)
    sw = np.where(Wsum > 0, num / np.maximum(Wsum, 1e-9), depths[key])
    depths[key] = np.where(Wmax > 0, Wmax * sw + (1 - Wmax) * depths[key], depths[key])
    nblend = int((Wmax > 0).sum())
print(f"cells blended with gauge estimates: {nblend}")

# The spline interpolates each duration independently and can overshoot, so a cell's
# 24 h depth may exceed its 48 h depth. Pool each decreasing run across duration until
# the profile is non-decreasing; this is isotonic regression along the duration axis.
C = np.stack([np.stack([depths[(d, T)] for T in RET], axis=0) for d in DUR], axis=0)
print(f"duration inversions before pooling: {int((np.diff(C, axis=0) < -1e-6).sum())}")

def pool_monotone(Y, iters=40, tol=1e-9):
    A = np.moveaxis(Y, 0, -1)
    sh = A.shape
    M = A.reshape(-1, sh[-1]).astype("float64")
    for _ in range(iters):
        mask = M[:, :-1] > M[:, 1:] + tol
        if not mask.any():
            break
        gid = np.concatenate([np.zeros((M.shape[0], 1), int), np.cumsum(~mask, axis=1)], axis=1)
        k = M.shape[1]
        key = (np.arange(M.shape[0])[:, None] * k + gid).ravel()
        sums = np.bincount(key, weights=M.ravel(), minlength=M.shape[0] * k)
        cnts = np.bincount(key, minlength=M.shape[0] * k)
        M = (sums / np.maximum(cnts, 1))[key].reshape(M.shape)
    return np.moveaxis(M.reshape(sh), -1, 0)

C = pool_monotone(C).astype("float32")
# float32 rounding can leave sub-0.01 mm inversions; remove them exactly
C = np.maximum.accumulate(C, axis=0)
print(f"duration inversions after pooling: {int((np.diff(C, axis=0) < 0).sum())}")
depths = {(d, T): C[i, j] for i, d in enumerate(DUR) for j, T in enumerate(RET)}

out = grid[["x", "y", "lon", "lat", "elev", "elev_sd"]].copy()
for dur in DUR:
    for T in RET:
        out[f"d{dur}h_T{T}"] = depths[(dur, T)]
out.to_parquet(OUT, index=False)
print(f"\nwritten {OUT} | cells {len(out)} | columns {len(out.columns)}")
for dur in [1, 24]:
    v = out[f"d{dur}h_T100"]
    print(f"100-yr {dur}h: median {v.median():.0f} mm | p95 {v.quantile(0.95):.0f} | max {v.max():.0f}")
