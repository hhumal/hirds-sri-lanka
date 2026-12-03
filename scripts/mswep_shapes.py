"""Phase 2: hourly shape fractions for every wet gauge-day.

Gauge day D spans 03:00 UTC on D to 03:00 UTC on D+1 (empirically confirmed: start-dated).
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
CELLS = os.path.join(ROOT, "data", "04_derived", "gauge_cells.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "mswep_shapes.parquet")
OFFSET_H = 3

cells = pd.read_parquet(CELLS).reset_index(drop=True)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary & (obs.rainfall_mm > 0)].copy()
obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
obs["d"] = obs["date"].values.astype("datetime64[D]").astype(int)

ds = xr.open_dataset(NC, engine="netcdf4")
times = pd.to_datetime(ds.time.values)
nt = len(times)

labels = (times - pd.Timedelta(hours=OFFSET_H)).values.astype("datetime64[D]").astype(int)
uniq, first = np.unique(labels, return_index=True)
ends = np.append(first[1:], nt)
block = {int(u): (int(s), int(e)) for u, s, e in zip(uniq, first, ends) if e - s == 24}
print(f"complete 24-hour blocks: {len(block)}")

i_idx, j_idx = cells.i.to_numpy(), cells.j.to_numpy()
pos = {sid: k for k, sid in enumerate(cells.station_id)}

obs = obs[obs.d.isin(block.keys())]
print(f"wet gauge-days with a complete block: {len(obs)}")

ns = len(cells)
mat = np.empty((nt, ns), dtype="float32")
for a in range(0, nt, 2000):
    b = min(a + 2000, nt)
    mat[a:b, :] = ds.precipitation.values[a:b, :, :][:, i_idx, j_idx]
    if a % 100000 == 0:
        print(f"  read {a}/{nt}", flush=True)
ds.close()

COLS = ["station_id", "date", "gauge_mm", "mswep_mm"] + [f"f{h:02d}" for h in range(24)] + ["fallback"]
writer = None
total = 0
for sid, g in obs.groupby("station_id", sort=False):
    k = pos.get(sid)
    if k is None:
        continue
    days = g.d.to_numpy()
    starts = np.fromiter((block[d][0] for d in days), dtype=np.int64, count=len(days))
    vals = np.empty((len(days), 24), dtype="float32")
    for n, s in enumerate(starts):
        vals[n] = mat[s:s + 24, k]
    bad = ~np.isfinite(vals).all(axis=1)
    tot = np.where(bad, 0.0, vals.sum(axis=1)).astype("float32")
    frac = np.divide(vals, tot[:, None], out=np.zeros_like(vals), where=tot[:, None] > 0)
    frac[bad] = 0.0
    df = pd.DataFrame(frac, columns=[f"f{h:02d}" for h in range(24)])
    df.insert(0, "station_id", sid)
    df.insert(1, "date", pd.to_datetime(g.date.values))
    df.insert(2, "gauge_mm", g.rainfall_mm.to_numpy(dtype="float32"))
    df.insert(3, "mswep_mm", tot)
    df["fallback"] = (tot <= 0.01)
    table = pa.Table.from_pandas(df[COLS], preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(OUT, table.schema, compression="snappy")
    writer.write_table(table)
    total += len(df)
    print(f"  {sid}: {len(days)} days", flush=True)

if writer:
    writer.close()
print(f"\nrows: {total} -> {OUT}")
