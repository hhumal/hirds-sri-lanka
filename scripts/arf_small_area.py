"""Small-area ARF from the 2026 hourly gauges, below the satellite's resolution.

Two gauges a few kilometres apart sample the same storm. Averaging the ratio of
concurrent totals over many storms gives a distance-decay rho(d), and the areal
reduction over a circle of radius R is the area-weighted integral of rho:

    ARF(A) = (2/R^2) * integral_0^R rho(r) r dr,   R = sqrt(A/pi)

The same estimator is applied to the daily gauges at 24 h, where the quantile-based
ARF is already known; the ratio between the two calibrates the event-based bias, and
that calibration is then applied to the hourly durations.
"""
import os, glob, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "06_external", "sub_daily")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GT = os.path.join(ROOT, "data", "04_derived", "arf_table.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "arf_small_area.csv")

DURS_H = [1, 3, 6, 12]
MAX_KM = 50.0
BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 50)]
TOP_N = 20
MIN_MM = 5.0
AREAS = [50, 100, 200, 400, 700]
LOCAL_OFFSET = pd.Timedelta(hours=5, minutes=30)
MAX_MM_H = 300.0

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    s = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(s))

def rho_profile(series, lon, lat, top_n=TOP_N, min_mm=MIN_MM):
    """Median min/max ratio of concurrent totals, grouped by gauge separation."""
    ids = list(series.columns)
    P = np.column_stack([lon, lat])
    D = hav(P[:, None, 0], P[:, None, 1], P[None, :, 0], P[None, :, 1])
    per_bin = {b: [] for b in BINS}
    for i, sid in enumerate(ids):
        x = series[sid].dropna()
        if len(x) < 30:
            continue
        ev = x[x >= min_mm].nlargest(top_n)
        for t in ev.index:
            for j, o in enumerate(ids):
                if j == i or D[i, j] > MAX_KM:
                    continue
                vj = series[o].get(t, np.nan)
                if not np.isfinite(vj) or vj <= 0 or ev[t] <= 0:
                    continue
                r = min(ev[t], vj) / max(ev[t], vj)
                for lo, hi in BINS:
                    if lo <= D[i, j] < hi:
                        per_bin[(lo, hi)].append(r)
                        break
    rows = []
    for b in BINS:
        v = np.array(per_bin[b])
        if len(v) >= 30:
            rows.append(dict(d_lo=b[0], d_hi=b[1], d_mid=(b[0] + b[1]) / 2,
                             rho=float(np.median(v)), n=len(v)))
    return pd.DataFrame(rows)

def arf_from_rho(rp):
    """Area-weighted integral of the distance decay, for a few areas."""
    d = np.r_[0.0, rp.d_mid.to_numpy(), MAX_KM * 1.5]
    r = np.r_[1.0, rp.rho.to_numpy(), 0.0]
    grid = np.linspace(0, MAX_KM, 500)
    rho = np.interp(grid, d, r)
    out = []
    for A in AREAS:
        R = math.sqrt(A / math.pi)
        if R > MAX_KM:
            continue
        m = grid <= R
        zz = rho[m] * grid[m]
        out.append(dict(area_km2=A, arf=float((2 / R ** 2) * np.sum((zz[1:] + zz[:-1]) / 2 * np.diff(grid[m])))))
    return pd.DataFrame(out)

# ---- hourly gauges -------------------------------------------------------
frames, coords = {}, {}
for p in sorted(glob.glob(os.path.join(SRC, "*.csv"))):
    d = pd.read_csv(p, usecols=["gauge", "rain_fall", "CreationDate", "longitude", "latitude"])
    if d.empty:
        continue
    name = str(d.gauge.iloc[0]).strip()
    lon, lat = float(d.longitude.iloc[0]), float(d.latitude.iloc[0])
    t = pd.to_datetime(d.CreationDate, errors="coerce")
    v = pd.to_numeric(d.rain_fall, errors="coerce").where(lambda s: s <= MAX_MM_H)
    ok = t.notna() & v.notna()
    h = (t[ok] - LOCAL_OFFSET).dt.floor("h")
    s = pd.Series(v[ok].to_numpy(), index=h).groupby(level=0).sum().sort_index()
    frames[name] = s
    coords[name] = (lon, lat)
wide = pd.DataFrame(frames).sort_index()
print(f"hourly matrix {wide.shape} | stations {wide.shape[1]}")
lon = np.array([coords[c][0] for c in wide.columns])
lat = np.array([coords[c][1] for c in wide.columns])
rows = []
for dur in DURS_H:
    S = wide.rolling(dur).sum()
    S = S.where(wide.rolling(dur).count() == dur)
    rp = rho_profile(S, lon, lat)
    print(f"\n{dur} h distance decay:"); print(rp.round(3).to_string(index=False))
    a = arf_from_rho(rp)
    a["duration_h"] = dur
    rows.append(a)
hourly = pd.concat(rows, ignore_index=True)
print("\nraw event-based hourly ARF:"); print(hourly.pivot(index="area_km2", columns="duration_h", values="arf").round(3).to_string())

# ---- daily control at 24 h ----------------------------------------------
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs.date)
obs = obs[obs.date.dt.year >= 1979]
W = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first").sort_index()
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
ids = [c for c in W.columns if c in st.index]
sub = W[ids][::7]                              # weekly thinning keeps the pair loop cheap
rp24 = rho_profile(sub, st.loc[ids, "longitude"].to_numpy(), st.loc[ids, "latitude"].to_numpy())
print("\n24 h daily control distance decay:"); print(rp24.round(3).to_string(index=False))
a24 = arf_from_rho(rp24)
print("\nevent-based daily ARF at 24 h:"); print(a24.round(3).to_string(index=False))

gt = pd.read_csv(GT)
gt = gt[(gt.duration_h == 24) & (gt.return_period == 100)].set_index("area_km2").arf
k = []
for _, r in a24.iterrows():
    ref = np.interp(r.area_km2, gt.index.to_numpy(float), gt.to_numpy(float))
    k.append(ref / r.arf)
k = np.array(k)
print("\ncalibration factor (quantile ARF / event ARF) by area:")
print(pd.DataFrame({"area_km2": a24.area_km2, "factor": k.round(2)}).to_string(index=False))

hourly["cal_factor"] = np.interp(hourly.area_km2, a24.area_km2.to_numpy(float), k)
hourly["arf_calibrated"] = (hourly.arf * hourly.cal_factor).clip(upper=1.0)
hourly.to_csv(OUT, index=False)
print(f"\nwritten: {OUT}")
print("\ncalibrated small-area ARF:")
print(hourly.pivot(index="area_km2", columns="duration_h", values="arf_calibrated").round(3).to_string())
