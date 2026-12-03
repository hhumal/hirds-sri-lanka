"""Ingest the 2026 hourly gauge CSVs: local time -> UTC, QC, hourly bins, daily shapes."""
import os, glob
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "sub_daily")
OUT = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
QC = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_qc.csv")

MAX_MM_H = 300.0          # anything above this is corrupt, not rainfall
LOCAL_OFFSET = pd.Timedelta(hours=5, minutes=30)
DAY_START_UTC = pd.Timedelta(hours=3)   # gauge day D = D 03:00 UTC -> D+1 03:00 UTC

qc_rows, parts = [], []
for p in sorted(glob.glob(os.path.join(SRC, "*.csv"))):
    d = pd.read_csv(p, usecols=["gauge", "rain_fall", "CreationDate", "longitude", "latitude"])
    name = str(d.gauge.iloc[0]).strip()
    lon, lat = float(d.longitude.iloc[0]), float(d.latitude.iloc[0])
    t = pd.to_datetime(d.CreationDate, errors="coerce")
    v = pd.to_numeric(d.rain_fall, errors="coerce")
    n_raw = len(d)
    n_null = int(v.isna().sum())
    absurd = int((v > MAX_MM_H).sum())
    v = v.where(v <= MAX_MM_H)
    ok = t.notna() & v.notna()
    t, v = t[ok] - LOCAL_OFFSET, v[ok]
    hour = t.dt.floor("h")
    s = pd.Series(v.to_numpy(), index=hour).groupby(level=0).sum()
    s = s.sort_index()

    # gauge-day label (start-dated)
    lab = (s.index - DAY_START_UTC).date
    g = pd.DataFrame({"lab": lab, "mm": s.values}).groupby("lab").agg(
        total=("mm", "sum"), hours=("mm", "size"), wet=("mm", lambda x: int((x > 0).sum())))
    g = g[g.hours >= 22]
    qc_rows.append(dict(station=name, lon=lon, lat=lat, raw=n_raw, null=n_null,
                        absurd=absurd, hourly=int(len(s)), days=int(len(g)),
                        wet_hours=int((s > 0).sum()), max_mm_h=float(s.max()) if len(s) else np.nan,
                        start=str(s.index.min()), end=str(s.index.max()),
                        usable=bool(len(g) >= 30 and (s > 0).sum() >= 50)))
    if len(g) < 30:
        continue
    # fractions per complete day
    piv = pd.DataFrame({"lab": lab, "h": (s.index - DAY_START_UTC).hour, "mm": s.values})
    piv = piv.merge(g.reset_index()[["lab"]], on="lab")
    wide = piv.pivot_table(index="lab", columns="h", values="mm", aggfunc="sum").reindex(columns=range(24))
    wide = wide.fillna(0.0)
    frac = wide.div(wide.sum(axis=1), axis=0)
    part = frac.reset_index().rename(columns={"lab": "date"})
    part.insert(0, "station", name)
    part["lon"], part["lat"] = lon, lat
    part["total_mm"] = wide.sum(axis=1).values
    parts.append(part)

qc = pd.DataFrame(qc_rows).sort_values("days", ascending=False)
qc.to_csv(QC, index=False)
print(qc.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
print(f"\nstations: {len(qc)} | usable: {int(qc.usable.sum())}")

if parts:
    out = pd.concat(parts, ignore_index=True)
    out.columns = ["station", "date"] + [f"f{h:02d}" for h in range(24)] + ["lon", "lat", "total_mm"]
    out.to_parquet(OUT, index=False)
    print(f"shape rows: {len(out)} -> {OUT}")
