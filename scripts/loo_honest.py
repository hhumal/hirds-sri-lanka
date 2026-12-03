"""Honest leave-one-gauge-out validation.

Each gauge is predicted entirely from the others: its region is reselected without
it, its index (RMED) is interpolated from neighbouring gauges, and the growth curve
comes from the neighbours' L-moments. The station's own data enters only as the
value being predicted, so nothing leaks.

This is stricter than loo_map_validation.py, which held the gauge out of the
interpolation but left it inside the regional donor sets.
"""
import os, math
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "loo_honest.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
MAX_SITES, TARGET_SY, POOL = 20, 600, 60

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_params(l1, l2, t3):
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        a = l2 / math.log(2); return l1 - 0.5772156649 * a, a, 0.0
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - a * (1 - g) / k, a, k

def gev_q(T, xi, a, k):
    y = -math.log(1 - 1 / T)
    return xi - a * math.log(y) if abs(k) < 1e-6 else xi + a / k * (1 - y ** k)

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    s = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(s))

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude", "elevation_dem_m"]].dropna()
tr = Transformer.from_crs(4326, 5235, always_xy=True)
st["x"], st["y"] = tr.transform(st.longitude.to_numpy(), st.latitude.to_numpy())
st = st.set_index("station_id")
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()

rows = []
for dur in DUR:
    site = {}
    for sid, g in am[am.duration_h == dur].groupby("station_id"):
        if len(g) < 15 or sid not in st.index:
            continue
        x = g.max_mm.to_numpy(float)
        l1, l2, t3 = lmoments(x)
        if not np.isfinite(t3) or l2 <= 0:
            continue
        site[sid] = dict(n=len(x), rmed=float(np.median(x)), lcv=float(l2 / l1), lskew=float(t3))
    ids = list(site)
    if len(ids) < 20:
        continue
    A = np.array([[site[s]["lcv"], site[s]["lskew"]] for s in ids])
    for k, sid in enumerate(ids):
        others = [s for s in ids if s != sid]
        Ao = np.array([[site[s]["lcv"], site[s]["lskew"]] for s in others])
        inv = np.linalg.inv(np.cov(Ao.T))
        lon0, lat0 = st.loc[sid, "longitude"], st.loc[sid, "latitude"]
        geo = sorted(((hav(lon0, lat0, st.loc[o, "longitude"], st.loc[o, "latitude"]), o) for o in others))[:POOL]
        v = A[k]
        md = sorted(((((np.array([site[o]["lcv"], site[o]["lskew"]]) - v) @ inv
                       @ (np.array([site[o]["lcv"], site[o]["lskew"]]) - v)), o) for _, o in geo))
        chosen, sy = [], 0
        for _, o in md:
            if sy >= TARGET_SY or len(chosen) >= MAX_SITES:
                break
            chosen.append(o); sy += site[o]["n"]
        if len(chosen) < 8:
            continue
        w = np.array([site[o]["n"] * gw.get(o, 1.0) for o in chosen], float)
        rt2 = np.average([site[o]["lcv"] for o in chosen], weights=w)
        rt3 = np.average([site[o]["lskew"] for o in chosen], weights=w)
        xi, a, kk = gev_params(1.0, rt2, rt3)
        g2 = gev_q(2, xi, a, kk)

        # index interpolated from the neighbours only
        P = np.column_stack([st.loc[others, "x"] / 1000.0, st.loc[others, "y"] / 1000.0,
                             st.loc[others, "elevation_dem_m"] / 100.0])
        y = np.array([site[o]["rmed"] for o in others], float)
        f = RBFInterpolator(P, y, kernel="thin_plate_spline", smoothing=1e-2)
        rmed_hat = float(f(np.array([[st.loc[sid, "x"] / 1000.0, st.loc[sid, "y"] / 1000.0,
                                      st.loc[sid, "elevation_dem_m"] / 100.0]]))[0])

        xi_s, a_s, k_s = gev_params(1.0, site[sid]["lcv"], site[sid]["lskew"])
        g2_s = gev_q(2, xi_s, a_s, k_s)
        for T in RET:
            pred = rmed_hat * gev_q(T, xi, a, kk) / g2
            obs = site[sid]["rmed"] * gev_q(T, xi_s, a_s, k_s) / g2_s
            rows.append(dict(station_id=sid, duration_h=dur, return_period=T,
                             observed_mm=obs, predicted_mm=pred,
                             rel_err_pct=(pred - obs) / obs * 100, n_sites=len(chosen)))
    print(f"  {dur:>3} h done ({len(ids)} stations)", flush=True)

o = pd.DataFrame(rows)
o.to_csv(OUT, index=False)
print(f"\nwritten: {OUT} ({len(o)} rows)")
print("\nrelative error by duration (all return periods):")
print(o.groupby("duration_h").rel_err_pct.agg(
    bias="median", abs_median=lambda x: x.abs().median(),
    abs_p90=lambda x: x.abs().quantile(.9)).round(1).to_string())
print("\nat the 100-year return period:")
q = o[o.return_period == 100]
print(q.groupby("duration_h").rel_err_pct.agg(
    bias="median", abs_median=lambda x: x.abs().median(),
    abs_p90=lambda x: x.abs().quantile(.9)).round(1).to_string())
