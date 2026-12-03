"""Phase 1.4: decide whether gauge date D means 03:00 D-1 -> 03:00 D (end) or D -> D+1 (start).

Streams the consolidated file once into a (time, station) matrix, so compressed reads are sequential.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
CELLS = os.path.join(ROOT, "data", "04_derived", "gauge_cells.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "day_window_test.csv")

cells = pd.read_parquet(CELLS).reset_index(drop=True)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()

by_station = {}
for sid, g in obs.groupby("station_id"):
    if len(g) >= 365:
        by_station[sid] = (g["date"].values.astype("datetime64[D]").astype(int),
                           g["rainfall_mm"].to_numpy("float64"))

keep = cells[cells.station_id.isin(by_station)].reset_index(drop=True)
print(f"stations tested: {len(keep)}")

ds = xr.open_dataset(NC, engine="netcdf4")
times = pd.to_datetime(ds.time.values)
nt, ns = len(times), len(keep)
mat = np.empty((nt, ns), dtype="float32")
i_idx = keep.i.to_numpy()
j_idx = keep.j.to_numpy()

block = 2000
for a in range(0, nt, block):
    b = min(a + block, nt)
    arr = ds.precipitation.values[a:b, :, :]
    mat[a:b, :] = arr[:, i_idx, j_idx]
    if a % 50000 == 0:
        print(f"  read {a}/{nt}", flush=True)
ds.close()

def daily_sums(offset_hours):
    labels = (times + pd.Timedelta(hours=offset_hours)).values.astype("datetime64[D]").astype(int)
    base = labels.min()
    idx = labels - base
    nd = int(idx.max()) + 1
    out = np.empty((nd, ns), dtype="float64")
    for s in range(ns):
        out[:, s] = np.bincount(idx, weights=mat[:, s].astype("float64"), minlength=nd)
    days = base + np.arange(nd)
    return days.astype("datetime64[D]").astype(int), out

rows = []
for name, off in (("end", 21), ("start", -3)):
    days, sums = daily_sums(off)
    pos = {d: k for k, d in enumerate(days)}
    for s in range(ns):
        sid = keep.station_id[s]
        gd, gv = by_station[sid]
        idxs = np.array([pos[d] for d in gd if d in pos])
        if len(idxs) < 300:
            rows.append(dict(station_id=sid, convention=name, n=len(idxs), r=np.nan, mae=np.nan))
            continue
        gsel = np.array([v for d, v in zip(gd, gv) if d in pos])
        x = sums[idxs, s]
        ok = np.isfinite(x) & np.isfinite(gsel)
        x, y = x[ok], gsel[ok]
        r_ = float(np.corrcoef(x, y)[0, 1]) if len(x) > 10 else np.nan
        rows.append(dict(station_id=sid, convention=name, n=len(x), r=r_,
                         mae=float(np.mean(np.abs(x - y)))))
    print(f"{name}: done", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
piv = res.pivot_table(index="station_id", columns="convention", values="r")
print(f"\nmean correlation  end={piv['end'].mean():.4f}  start={piv['start'].mean():.4f}")
print(f"median            end={piv['end'].median():.4f}  start={piv['start'].median():.4f}")
print(f"end wins: {(piv['end'] > piv['start']).sum()}   start wins: {(piv['start'] > piv['end']).sum()}")
print(f"rows -> {OUT}")
