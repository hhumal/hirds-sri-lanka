"""Phase 1: verify the MSWEP year files, consolidate them, and map gauges to grid cells."""
import os, glob
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "mswep", "hourly")
OUT_NC = os.path.join(ROOT, "data", "06_external", "mswep", "srilanka_hourly_all.nc")
MANIFEST = os.path.join(ROOT, "data", "06_external", "mswep", "manifest.csv")
CELLS = os.path.join(ROOT, "data", "04_derived", "gauge_cells.parquet")

files = sorted(glob.glob(os.path.join(SRC, "srilanka_hourly_*.nc")))
print(f"year files: {len(files)}")


def expected_hours(y):
    leap = (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    return (366 if leap else 365) * 24


# ---- first pass: verify and collect shapes
rows, lat, lon, total = [], None, None, 0
for p in files:
    y = int(os.path.basename(p)[16:20])
    with xr.open_dataset(p, engine="netcdf4") as ds:
        v = ds["precipitation"]
        n = v.sizes["time"]
        allnull = int(v.isnull().all(dim=("lat", "lon")).sum())
        rows.append(dict(year=y, file=os.path.basename(p), hours=n,
                         expected=expected_hours(y),
                         all_null_hours=allnull,
                         units=v.attrs.get("units", ""),
                         max_mmh=float(v.max()),
                         mean_mmh=round(float(v.mean()), 4),
                         start=str(ds.time.values[0])[:13],
                         end=str(ds.time.values[-1])[:13]))
        if lat is None:
            lat = ds.lat.values
            lon = ds.lon.values
    total += n
    print(f"  {y}: {n} h, {allnull} null, max {rows[-1]['max_mmh']:.1f}")

man = pd.DataFrame(rows)
man.to_csv(MANIFEST, index=False)
problems = man[(man.hours != man.expected) | (man.all_null_hours > 0) | (man.units != "mm/h")]
print(f"\nmanifest rows: {len(man)} | problems: {len(problems)}")
if len(problems):
    print(problems.to_string(index=False))

# ---- consolidate
print(f"\nwriting {OUT_NC} ({total} hours)")
nc = netCDF4.Dataset(OUT_NC, "w", format="NETCDF4")
nc.createDimension("time", None)
nc.createDimension("lat", len(lat))
nc.createDimension("lon", len(lon))
tv = nc.createVariable("time", "f8", ("time",))
tv.units = "hours since 1970-01-01 00:00:00"
tv.calendar = "standard"
nc.createVariable("lat", "f4", ("lat",))[:] = lat
nc.createVariable("lon", "f4", ("lon",))[:] = lon
pv = nc.createVariable("precipitation", "f4", ("time", "lat", "lon"),
                       zlib=True, complevel=2, chunksizes=(240, len(lat), len(lon)))
pv.units = "mm/h"

pos = 0
for p in files:
    with xr.open_dataset(p, engine="netcdf4") as ds:
        arr = ds["precipitation"].values
        t = ds.time.values.astype("datetime64[s]").astype("int64") / 3600.0
        n = arr.shape[0]
        pv[pos:pos + n, :, :] = arr
        tv[pos:pos + n] = t
        pos += n
nc.close()
print("consolidated done")

# ---- gauge to cell
st = pd.read_csv(os.path.join(ROOT, "data", "03_processed", "stations.csv"))
LAT, LON = np.meshgrid(lat, lon, indexing="ij")
out = []
for r in st.itertuples():
    if pd.isna(r.longitude) or pd.isna(r.latitude):
        continue
    d2 = (LAT - r.latitude) ** 2 + (LON - r.longitude) ** 2
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    out.append(dict(station_id=r.station_id, station_name=r.station_name,
                    lon=r.longitude, lat=r.latitude,
                    cell_lat=float(lat[i]), cell_lon=float(lon[j]),
                    i=i, j=j,
                    dist_km=float(np.sqrt(d2[i, j]) * 111.0)))
cells = pd.DataFrame(out)
cells.to_parquet(CELLS, index=False)
print(f"gauges mapped: {len(cells)} | median distance to cell centre: {cells.dist_km.median():.1f} km")
print(cells.nlargest(5, "dist_km")[["station_name", "dist_km"]].to_string(index=False))
