"""Register the 2026 hourly telemetry sites, separating registry gauges from
telemetry-only sites that have no daily history.

The telemetry-only sites cannot enter the IDF network (one season of hourly data,
no daily record to give a frequency), but their coordinates, basin and coverage are
worth keeping: they are the only sub-daily evidence in those catchments and the
likely source of future records.
"""
import os, glob
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "sub_daily")
LINK = os.path.join(ROOT, "data", "04_derived", "hourly_station_link.csv")
OUT = os.path.join(ROOT, "data", "03_processed", "reference_stations.csv")

link = pd.read_csv(LINK).set_index("hourly_name")
rows = []
for f in sorted(glob.glob(os.path.join(SRC, "*"))):
    try:
        d = pd.read_csv(f, usecols=["basin", "gauge", "rain_fall", "CreationDate",
                                    "longitude", "latitude"])
    except Exception:
        continue
    if d.empty:
        continue
    d["CreationDate"] = pd.to_datetime(d.CreationDate, errors="coerce")
    name = str(d.gauge.dropna().iloc[0]).strip() if d.gauge.notna().any() else os.path.basename(f)
    lon = d.longitude.dropna().median() if d.longitude.notna().any() else None
    lat = d.latitude.dropna().median() if d.latitude.notna().any() else None
    rain = pd.to_numeric(d.rain_fall, errors="coerce")
    rows.append(dict(
        hourly_name=name,
        basin=str(d.basin.dropna().iloc[0]) if d.basin.notna().any() else None,
        longitude=round(float(lon), 5) if lon is not None else None,
        latitude=round(float(lat), 5) if lat is not None else None,
        first=d.CreationDate.min(), last=d.CreationDate.max(),
        hourly_records=len(d),
        hours_with_rain=int((rain > 0).sum()),
        total_rain_mm=round(float(rain.sum()), 1),
    ))

r = pd.DataFrame(rows).drop_duplicates("hourly_name")
r["station_id"] = r.hourly_name.map(link.station_id)
r["match"] = r.hourly_name.map(link.match)
r["role"] = r.station_id.notna().map({True: "registry_gauge", False: "reference_only"})
r = r.sort_values(["role", "hourly_name"])
r.to_csv(OUT, index=False)
print(f"written: {OUT} | {len(r)} sites")
print(r.role.value_counts().to_string())
print("\nreference-only sites:")
print(r[r.role == "reference_only"][["hourly_name", "basin", "longitude", "latitude",
                                     "hourly_records", "hours_with_rain"]].to_string(index=False))
