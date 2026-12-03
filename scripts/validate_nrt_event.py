"""Same-day validation: MSWEP-NRT shapes against the 2026 hourly gauges."""
import os, glob, json
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NRT = os.path.join(ROOT, "data", "06_external", "mswep_nrt")
OBS = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
PARAMS = os.path.join(ROOT, "data", "04_derived", "shape_correction.json")
OUT = os.path.join(ROOT, "data", "04_derived", "nrt_event_validation.csv")
FCOLS = [f"f{h:02d}" for h in range(24)]

def season(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def transform(F, tau, gamma):
    G = np.maximum(F - tau, 0.0) ** gamma
    s = G.sum(axis=1, keepdims=True)
    return np.divide(G, s, out=np.zeros_like(G), where=s > 0)

def metrics(F):
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0)), constant_values=0), axis=1)
    return np.array([F.max(axis=1).mean(),
                     (c[:, 3:] - c[:, :-3]).max(axis=1).mean(),
                     (c[:, 6:] - c[:, :-6]).max(axis=1).mean(),
                     (F > 0.01).sum(axis=1).mean()])

obs = pd.read_parquet(OBS)
obs["month"] = pd.to_datetime(obs.date).dt.month
obs["season"] = obs.month.map(season)
params = json.load(open(PARAMS))

files = sorted(glob.glob(os.path.join(NRT, "*.nc")))
ds = xr.concat([xr.open_dataset(p, engine="netcdf4") for p in files], dim="time")
ds = ds.sortby("time")
times = pd.to_datetime(ds.time.values)
lat, lon = ds.lat.values, ds.lon.values
tindex = {t: k for k, t in enumerate(times)}

stations = obs.groupby("station")[["lon", "lat"]].first()
cell = {}
for st, r in stations.iterrows():
    d2 = (lat[:, None] - r.lat) ** 2 + (lon[None, :] - r.lon) ** 2
    cell[st] = np.unravel_index(np.argmin(d2), d2.shape)

rows = []
for st, g in obs.groupby("station"):
    i, j = cell[st]
    ser = ds.precipitation.isel(lat=i, lon=j).values.astype("float64")
    OBSARR = g[FCOLS].to_numpy("float64")
    for n, r in enumerate(g.itertuples()):
        t0 = pd.Timestamp(r.date) + pd.Timedelta(hours=3)
        ks = [tindex.get(t0 + pd.Timedelta(hours=h)) for h in range(24)]
        if any(k is None for k in ks):
            continue
        v = ser[[k for k in ks]]
        tot = v.sum()
        if not np.isfinite(v).all() or tot <= 0.5:
            continue
        ov = OBSARR[n]
        F = (v / tot)[None, :]
        p = params[r.season]
        Fc = transform(F, p["tau"], p["gamma"])
        mo, mc, mr = metrics(F), metrics(Fc), metrics(ov[None, :])
        rows.append(dict(station=st, date=r.date, season=r.season,
                         max1_obs=float(mr[0]), max1_raw=float(mo[0]), max1_corr=float(mc[0]),
                         max3_obs=float(mr[1]), max3_raw=float(mo[1]), max3_corr=float(mc[1]),
                         max6_obs=float(mr[2]), max6_raw=float(mo[2]), max6_corr=float(mc[2]),
                         wet_obs=float(mr[3]), wet_raw=float(mo[3]), wet_corr=float(mc[3]),
                         corr=np.corrcoef(F[0], ov)[0, 1]))

res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
print(f"matched gauge-days: {len(res)}")
if len(res):
    s = res.groupby("season").agg(
        n=("date", "size"),
        max1_obs=("max1_obs", "mean"),
        max1_raw=("max1_raw", "mean"), max1_corr=("max1_corr", "mean"),
        max3_obs=("max3_obs", "mean"),
        max3_raw=("max3_raw", "mean"), max3_corr=("max3_corr", "mean"),
        max6_obs=("max6_obs", "mean"),
        max6_raw=("max6_raw", "mean"), max6_corr=("max6_corr", "mean"),
        wet_obs=("wet_obs", "mean"),
        wet_raw=("wet_raw", "mean"), wet_corr=("wet_corr", "mean"),
    )
    print(s.round(3).to_string())
    print(f"\nmean day-level correlation raw vs obs: {res['corr'].mean():.3f}")
    print(f"written: {OUT}")
