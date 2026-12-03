"""Sub-daily areal reduction factors from the MSWEP hourly grid.

Same definition as the gauge version: Q_area / Q_point, where the areal mean over a
circular set of 0.1-degree cells and the point value at the centre cell are each
fitted from their own annual maxima.

MSWEP is smoothed relative to reality at 0.1 degrees, so these ARFs are biased high
(towards 1). The 24 h row is included so the bias can be measured against the
gauge-derived value rather than assumed.
"""
import os, math, glob
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from scipy.sparse import csr_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "mswep", "hourly")
BOUND = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin0.shp")
OUT = os.path.join(ROOT, "data", "04_derived", "arf_mswep.csv")
FIG = os.path.join(ROOT, "data", "04_derived", "map_layers", "arf_mswep.png")

DUR_H = [1, 3, 6, 12, 24]
RADII_CELLS = [1.0, 1.5, 2.0, 3.0]
RET = [25, 100]
START, END = 1979, 2024

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_q(l1, l2, t3, T):
    if not np.isfinite(t3) or l2 <= 0:
        return np.nan
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    y = -math.log(1 - 1 / T)
    if abs(k) < 1e-6:
        a = l2 / math.log(2); xi = l1 - 0.5772156649 * a
        return xi - a * math.log(y)
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    xi = l1 - a * (1 - g) / k
    return xi + a / k * (1 - y ** k)

files = sorted(glob.glob(os.path.join(SRC, "srilanka_hourly_*.nc")))
files = [f for f in files if START <= int(f[-7:-3]) <= END]
ds0 = xr.open_dataset(files[0])
lat, lon = ds0.lat.values, ds0.lon.values
ny, nx = len(lat), len(lon)
cells = ny * nx
LA, LO = np.meshgrid(lat, lon, indexing="ij")
LA, LO = LA.ravel(), LO.ravel()
bound = gpd.read_file(BOUND).union_all()
land = gpd.points_from_xy(LO, LA)
mask_land = np.array([bound.contains(p) for p in land])
print(f"grid {ny}x{nx} = {cells} cells | land centres {int(mask_land.sum())}")

dy = 111.32 * 0.1
dx = (111.32 * 0.1) * np.cos(np.radians(7.9))
Y, X = np.meshgrid(np.arange(ny) * dy, np.arange(nx) * dx, indexing="ij")
Yc, Xc = Y.ravel(), X.ravel()

W = {}
for r in RADII_CELLS:
    rows, cols, vals = [], [], []
    for i in range(cells):
        d = np.hypot(Yc - Yc[i], Xc - Xc[i])
        sel = np.where(d <= r * 11.1)[0]
        w = 1.0 / len(sel)
        rows.extend([i] * len(sel)); cols.extend(sel.tolist()); vals.extend([w] * len(sel))
    W[r] = csr_matrix((vals, (rows, cols)), shape=(cells, cells))
area = {r: math.pi * (r * 11.1) ** 2 for r in RADII_CELLS}
print("areas km2:", {r: round(area[r]) for r in RADII_CELLS})

years = [int(f[-7:-3]) for f in files]
acc = {(d, r): np.full((len(years), cells), np.nan, dtype="float32") for d in DUR_H for r in RADII_CELLS}
point = {d: np.full((len(years), cells), np.nan, dtype="float32") for d in DUR_H}

for k, f in enumerate(files):
    d = xr.open_dataset(f)
    arr = d["precipitation"].values.astype("float32")          # (time, lat, lon)
    if arr.shape[0] < 8000:
        arr = np.vstack([arr, np.zeros((8760 - arr.shape[0], ny, nx), "float32")])
    S = np.moveaxis(arr, 0, 2).reshape(cells, -1)              # (cells, time); 0->2 gives lat, lon, time
    for dur in DUR_H:
        c = np.cumsum(S, axis=1)
        c = np.concatenate([np.zeros((cells, dur), "float32"), c], axis=1)
        roll = c[:, dur:] - c[:, :-dur]                         # rolling sums, no wrap
        point[dur][k] = roll.max(axis=1)
        for r in RADII_CELLS:
            M = W[r] @ roll
            acc[(dur, r)][k] = M.max(axis=1)
    print(f"  {years[k]}: {S.shape[1]} hours")
    d.close()

for dur in DUR_H:
    print(f"point[{dur}] finite share {np.isfinite(point[dur]).mean():.2f} "
          f"| acc finite {np.isfinite(acc[(dur, RADII_CELLS[0])]).mean():.2f}")
    print("  sample annual maxima:", np.round(point[dur][:5, 0], 1))

rows = []
for dur in DUR_H:
    xp = point[dur][:, mask_land]

    def qfit(col, T):
        y = col[np.isfinite(col)]
        return gev_q(*lmoments(y), T) if len(y) >= 15 else np.nan
    for r in RADII_CELLS:
        xa = acc[(dur, r)][:, mask_land]
        for T in RET:
            qa = np.array([qfit(xa[:, j], T) for j in range(xa.shape[1])])
            ref = np.array([qfit(xp[:, j], T) for j in range(xp.shape[1])])
            good = np.isfinite(qa) & np.isfinite(ref) & (ref > 0)
            ratio = qa[good] / ref[good]
            ratio = ratio[np.isfinite(ratio)]
            if len(ratio) < 20:
                print(f"    {dur}h r{r} T{T}: only {len(ratio)} usable cells")
                continue
            print(f"    {dur}h r{r} T{T}: n={len(ratio)} median={np.median(ratio):.3f} "
                  f"p10={np.percentile(ratio,10):.3f} p90={np.percentile(ratio,90):.3f} "
                  f"share>1.3={np.mean(ratio>1.3):.2f}")
            rows.append(dict(duration_h=dur, return_period=T, area_km2=round(area[r]),
                             radius_km=round(r * 11.1, 1), arf=float(np.median(ratio)),
                             arf_p25=float(np.percentile(ratio, 25)),
                             arf_p75=float(np.percentile(ratio, 75)), n_cells=len(ratio)))
    print(f"  {dur:>2} h done")

out = pd.DataFrame(rows)
out.to_parquet(OUT, index=False)
print(f"written: {OUT} ({len(out)} rows)")
print((out.pivot_table(index="area_km2", columns=["return_period", "duration_h"], values="arf").round(3).to_string() if len(out) else "no rows"))

fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
for dur in DUR_H:
    s = out[(out.duration_h == dur) & (out.return_period == 100)].sort_values("area_km2")
    if len(s):
        ax.plot(s.area_km2, s.arf, "o-", label=f"{dur} h")
ax.set_xscale("log"); ax.set_xlabel("area (km2)"); ax.set_ylabel("ARF")
ax.set_title("ARF from MSWEP, 100-year"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG)
print(f"figure: {FIG}")
