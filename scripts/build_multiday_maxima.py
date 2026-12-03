"""Add 2-5 day duration maxima from the daily gauge record and extend the annual maxima table."""
import os, shutil
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
BACKUP = os.path.join(ROOT, "data", "04_derived", "annual_maxima_hourly.parquet")

obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
wide = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first")
wide = wide.sort_index()
print(f"daily grid: {wide.shape[0]} days x {wide.shape[1]} stations")

# coverage per station-year (full daily record)
year = wide.index.year
days_year = wide.notna().groupby(year).sum()

rows = []
for n in (1, 2, 3, 4, 5):
    s = wide.rolling(n, min_periods=n).sum()
    c = wide.rolling(n, min_periods=n).count()
    s = s.where(c == n)                      # window must have every day observed
    annual = s.groupby(s.index.year).max()   # rows = year, columns = station
    long = annual.stack().rename("max_mm").reset_index()
    long.columns = ["year", "station_id", "max_mm"]
    long["duration_h"] = n * 24
    long = long.dropna(subset=["max_mm"])
    rows.append(long)
    print(f"  {n}-day: {len(long)} station-years")

multi = pd.concat(rows, ignore_index=True)
multi["days_year"] = [int(days_year.loc[y, s]) if (y in days_year.index and s in days_year.columns) else 0
                      for s, y in zip(multi.station_id, multi.year)]
multi["valid"] = multi.days_year >= 330

am = pd.read_parquet(AM)
if not os.path.exists(BACKUP):
    shutil.copy2(AM, BACKUP)
    print(f"backed up hourly maxima -> {BACKUP}")

am = am[am.duration_h < 24]   # 24 h recomputed from the full daily record
out = pd.concat([am[["station_id", "year", "duration_h", "max_mm", "days_year", "valid"]],
                 multi[["station_id", "year", "duration_h", "max_mm", "days_year", "valid"]]],
                ignore_index=True).sort_values(["station_id", "duration_h", "year"])
out.to_parquet(AM, index=False)
print(f"\nannual maxima: {len(out)} rows, durations {sorted(out.duration_h.unique())}")
print(f"valid: {int(out.valid.sum())}")
print("\nmean annual maximum by duration (valid):")
print(out[out.valid].groupby("duration_h").max_mm.mean().round(1).to_string())
