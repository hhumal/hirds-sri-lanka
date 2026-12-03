"""Phase 4: compare observed hourly-gauge shapes (2026) with the MSWEP 2016-2024 climatology."""
import os
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
OBS = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "shape_validation.csv")

FCOLS = [f"f{h:02d}" for h in range(24)]

def season(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def metrics(F):
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
    return dict(max1=F.max(axis=1),
                max3=(c[:, 3:] - c[:, :-3]).max(axis=1),
                max6=(c[:, 6:] - c[:, :-6]).max(axis=1),
                wet=(F > 0.01).sum(axis=1))

obs = pd.read_parquet(OBS)
obs["month"] = pd.to_datetime(obs.date).dt.month
obs["season"] = obs.month.map(season)

# one cell per station
stations = obs.groupby("station")[["lon", "lat"]].first()

ds = xr.open_dataset(NC, engine="netcdf4")
lat, lon = ds.lat.values, ds.lon.values
times = pd.to_datetime(ds.time.values)
sel = np.where((times >= "2016-01-01") & (times < "2025-01-01"))[0]
a, b = int(sel[0]), int(sel[-1]) + 1
sl_times = times[a:b]
sl_labels = (sl_times - pd.Timedelta(hours=3)).values.astype("datetime64[D]").astype(int)

# complete 24-hour blocks within 2016-2024
uniq, first = np.unique(sl_labels, return_index=True)
ends = np.append(first[1:], len(sl_labels))
blocks = [(int(u), int(s), int(e)) for u, s, e in zip(uniq, first, ends) if e - s == 24]
print(f"MSWEP 2016-2024 complete days: {len(blocks)}")

# cell indices
ci, cj = [], []
for lo, la in stations[["lon", "lat"]].to_numpy():
    d2 = (lat[:, None] - la) ** 2 + (lon[None, :] - lo) ** 2
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    ci.append(i); cj.append(j)
cells = pd.DataFrame(dict(station=stations.index, i=ci, j=cj))
print(f"stations: {len(cells)} | distinct cells: {len(cells[['i','j']].drop_duplicates())}")

mat = np.empty((b - a, len(cells)), dtype="float32")
for s in range(a, b, 2000):
    e = min(s + 2000, b)
    mat[s - a:e - a, :] = ds.precipitation.values[s:e, :, :][:, cells.i.to_numpy(), cells.j.to_numpy()]
ds.close()

# MSWEP daily fractions per cell
ncell = len(cells)
msum = np.zeros((len(blocks), ncell), dtype="float64")
mfrac = np.zeros((len(blocks), ncell, 24), dtype="float32")
mdates = []
for n, (u, s, e) in enumerate(blocks):
    blk = mat[s:e, :]
    tot = blk.sum(axis=0)
    msum[n, :] = tot
    with np.errstate(invalid="ignore", divide="ignore"):
        f = blk.T / tot[:, None]
    f[~np.isfinite(f)] = 0.0
    mfrac[n] = f
    mdates.append(u)
mdates = pd.to_datetime(mdates, unit="D")
mseason = pd.Series(mdates.month).map(season).to_numpy()

rows = []
for k, st in enumerate(cells.station):
    o = obs[obs.station == st]
    for sea in ["FIM", "SWM", "SIM", "NEM"]:
        og = o[(o.season == sea) & (o.total_mm > 0.5)]
        keep = (mseason == sea) & (msum[:, k] > 0.5)
        if len(og) < 20 or keep.sum() < 20:
            continue
        Fobs = og[FCOLS].to_numpy("float32")
        Fmod = mfrac[keep, k, :]
        so, sm = metrics(Fobs), metrics(Fmod)
        rows.append(dict(station=st, season=sea, n_obs=len(og), n_mswep=int(keep.sum()),
                         prof_diff=float(np.abs(Fobs.mean(axis=0) - Fmod.mean(axis=0)).max()),
                         max1_obs=float(so["max1"].mean()), max1_mswep=float(sm["max1"].mean()),
                         max6_obs=float(so["max6"].mean()), max6_mswep=float(sm["max6"].mean()),
                         wet_obs=float(so["wet"].mean()), wet_mswep=float(sm["wet"].mean())))

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
if len(res):
    res["d_max1"] = res.max1_obs - res.max1_mswep
    res["d_max6"] = res.max6_obs - res.max6_mswep
    print("\n=== per season summary (mean across stations) ===")
    print(res.groupby("season")[["prof_diff", "d_max1", "d_max6", "wet_obs", "wet_mswep"]].mean().round(3).to_string())
    print(f"\nrows: {len(res)} -> {OUT}")
