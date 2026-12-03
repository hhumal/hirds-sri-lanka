"""Scan daily-window offsets to locate the true alignment between MSWEP days and gauge dates."""
import os
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
CELLS = os.path.join(ROOT, "data", "04_derived", "gauge_cells.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")

cells = pd.read_parquet(CELLS).reset_index(drop=True)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()

counts = obs.groupby("station_id").size().sort_values(ascending=False)
pick = counts[counts >= 3650].index[:40]
keep = cells[cells.station_id.isin(pick)].reset_index(drop=True)
print(f"stations in scan: {len(keep)}")

by_station = {}
for sid in keep.station_id:
    g = obs[obs.station_id == sid]
    by_station[sid] = (g["date"].values.astype("datetime64[D]").astype(int),
                       g["rainfall_mm"].to_numpy("float64"))

ds = xr.open_dataset(NC, engine="netcdf4")
times = pd.to_datetime(ds.time.values)
nt, ns = len(times), len(keep)
mat = np.empty((nt, ns), dtype="float32")
i_idx, j_idx = keep.i.to_numpy(), keep.j.to_numpy()
for a in range(0, nt, 2000):
    b = min(a + 2000, nt)
    mat[a:b, :] = ds.precipitation.values[a:b, :, :][:, i_idx, j_idx]
ds.close()

results = []
for off in range(-30, 31, 1):
    labels = (times + pd.Timedelta(hours=off)).values.astype("datetime64[D]").astype(int)
    base = labels.min()
    idx = labels - base
    nd = int(idx.max()) + 1
    days = base + np.arange(nd)
    pos = {d: k for k, d in enumerate(days)}
    rs = []
    for s in range(ns):
        sums = np.bincount(idx, weights=mat[:, s].astype("float64"), minlength=nd)
        gd, gv = by_station[keep.station_id[s]]
        sel = [(pos[d], v) for d, v in zip(gd, gv) if d in pos]
        if len(sel) < 300:
            continue
        ii = np.array([p for p, _ in sel])
        y = np.array([v for _, v in sel])
        x = sums[ii]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 300 and x[ok].std() > 0:
            rs.append(np.corrcoef(x[ok], y[ok])[0, 1])
    results.append((off, len(rs), float(np.mean(rs))))
    print(f"offset {off:+3d} h -> mean r {np.mean(rs):.4f} (n={len(rs)})", flush=True)

res = pd.DataFrame(results, columns=["offset_hours", "n_stations", "mean_r"])
res.to_csv(os.path.join(ROOT, "data", "04_derived", "offset_scan.csv"), index=False)
best = res.loc[res.mean_r.idxmax()]
print(f"\nBEST offset: {int(best.offset_hours):+d} h, mean r = {best.mean_r:.4f}")
