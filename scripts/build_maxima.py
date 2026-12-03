"""Build monthly and annual maxima per duration, with coverage flags."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "04_derived", "subdaily_maxima.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
OUT_M = os.path.join(ROOT, "data", "04_derived", "monthly_maxima.parquet")
OUT_A = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")

d = pd.read_parquet(SRC)
d["date"] = pd.to_datetime(d["date"])
d["year"] = d.date.dt.year
d["month"] = d.date.dt.month
print(f"input rows: {len(d)}")

# coverage from the daily record
obs = pd.read_parquet(OBS, columns=["station_id", "date", "is_primary"])
obs = obs[obs.is_primary]
obs["date"] = pd.to_datetime(obs["date"])
obs["year"] = obs.date.dt.year
obs["month"] = obs.date.dt.month
ydays = obs.groupby(["station_id", "year"]).size().rename("days_year")
mdays = obs.groupby(["station_id", "year", "month"]).size().rename("days_month")

# monthly maxima
m = (d.groupby(["station_id", "year", "month", "duration_h"])["max_mm"]
       .max().reset_index())
m = m.merge(mdays, on=["station_id", "year", "month"], how="left")
m["days_month"] = m.days_month.fillna(0).astype(int)
m["valid"] = m.days_month >= 25
m.to_parquet(OUT_M, index=False)
print(f"monthly rows: {len(m)} | valid months: {int(m.valid.sum())}")

# annual maxima
a = (d.groupby(["station_id", "year", "duration_h"])["max_mm"]
       .max().reset_index())
a = a.merge(ydays, on=["station_id", "year"], how="left")
a["days_year"] = a.days_year.fillna(0).astype(int)
a["valid"] = a.days_year >= 330
a.to_parquet(OUT_A, index=False)
print(f"annual rows: {len(a)} | valid years: {int(a.valid.sum())}")

print("\nannual maxima per duration (valid only):")
print(a[a.valid].groupby("duration_h").agg(
    stations=("station_id", "nunique"), years=("year", "nunique"),
    mean=("max_mm", "mean"), p95=("max_mm", lambda x: x.quantile(0.95))).round(1).to_string())

per = a[a.valid].groupby("station_id").size() / a.duration_h.nunique()
print(f"\nstations with valid annual maxima: {len(per)}")
print(f"median years per station: {per.median():.0f} | "
      f">=18 years: {int((per >= 18).sum())} | >=10: {int((per >= 10).sum())}")
