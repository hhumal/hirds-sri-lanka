"""Regional frequency analysis with similarity-ranked regions, at-site blending and a floor."""
import os, math
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
OUT_POINT = os.path.join(ROOT, "data", "04_derived", "idf_regional.parquet")
OUT_DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
MAX_SITES = 20
TARGET_SY = 600
POOL = 60          # geographic candidates considered before similarity ranking
BLEND_K = 20       # at-site weight = n / (n + BLEND_K)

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
    x = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(x))

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()

site = {}
for (sid, dur), g in am.groupby(["station_id", "duration_h"]):
    if dur not in DUR or len(g) < 15 or sid not in st.index:
        continue
    x = g.max_mm.to_numpy()
    l1, l2, t3 = lmoments(x)
    if not np.isfinite(t3) or l2 <= 0:
        continue
    site[(sid, dur)] = dict(n=len(x), rmed=float(np.median(x)), lcv=float(l2 / l1),
                            lskew=float(t3), maxobs=float(x.max()))

rows, reg_rows = [], []
for dur in DUR:
    ids = [s for (s, d) in site if d == dur]
    A = np.array([[site[(s, dur)]["lcv"], site[(s, dur)]["lskew"]] for s in ids])
    inv = np.linalg.inv(np.cov(A.T))
    pos = {s: k for k, s in enumerate(ids)}
    for sid in ids:
        lon0, lat0 = st.loc[sid, "longitude"], st.loc[sid, "latitude"]
        geo = sorted(((hav(lon0, lat0, st.loc[o, "longitude"], st.loc[o, "latitude"]), o)
                      for o in ids if o != sid))
        pool = [o for _, o in geo[:POOL]]
        v = A[pos[sid]]
        md = sorted((((np.array([site[(o, dur)]["lcv"], site[(o, dur)]["lskew"]]) - v)
                      @ inv @ (np.array([site[(o, dur)]["lcv"], site[(o, dur)]["lskew"]]) - v)), o)
                    for o in pool)
        chosen, sy = [], site[(sid, dur)]["n"]
        for _, o in md:
            if sy >= TARGET_SY or len(chosen) >= MAX_SITES:
                break
            chosen.append(o); sy += site[(o, dur)]["n"]
        if not chosen:
            continue
        # donors contribute in proportion to record length and quality (gauge_weights.csv)
        w = np.array([site[(o, dur)]["n"] * gw.get(o, 1.0) for o in chosen], float)
        rt2 = np.average([site[(o, dur)]["lcv"] for o in chosen], weights=w)
        rt3 = np.average([site[(o, dur)]["lskew"] for o in chosen], weights=w)

        xi_r, a_r, k_r = gev_params(1.0, rt2, rt3)
        q2_r = gev_q(2, xi_r, a_r, k_r)
        xi_s, a_s, k_s = gev_params(1.0, site[(sid, dur)]["lcv"], site[(sid, dur)]["lskew"])
        q2_s = gev_q(2, xi_s, a_s, k_s)

        n = site[(sid, dur)]["n"]
        # a poorly rated gauge leans further on its region than its record length alone implies
        wsite = float(np.clip(gw.get(sid, 1.0) * n / (n + BLEND_K), 0.0, 1.0))
        rmed = site[(sid, dur)]["rmed"]
        for T in RET:
            g_reg = gev_q(T, xi_r, a_r, k_r) / q2_r
            g_site = gev_q(T, xi_s, a_s, k_s) / q2_s
            val = rmed * (wsite * g_site + (1 - wsite) * g_reg)
            rows.append(dict(station_id=sid, duration_h=dur, return_period=T, depth_mm=float(val)))
        reg_rows.append(dict(station_id=sid, duration_h=dur, n_sites=len(chosen),
                             station_years=sy, gauge_weight=gw.get(sid, 1.0),
                             reg_lcv=rt2, reg_lskew=rt3,
                             site_lcv=site[(sid, dur)]["lcv"], site_lskew=site[(sid, dur)]["lskew"],
                             at_site_weight=wsite))

reg = pd.DataFrame(rows)
reg.to_parquet(OUT_POINT, index=False)
pd.DataFrame(reg_rows).to_csv(os.path.join(ROOT, "data", "04_derived", "regions.csv"), index=False)
print(f"regional point estimates: {len(reg)} | stations: {reg.station_id.nunique()}")

def feats(u, t):
    return np.column_stack([np.ones_like(u), u, u**2, u**3, t, t**2, t**3])

def u_of(T):
    p = 1 - 1 / np.asarray(T, float)
    return -np.log(-np.log(p))

out = []
for sid, g in reg.groupby("station_id"):
    have = set(g.duration_h.unique())
    if len(have) < 8 or 1 not in have:
        continue
    y = np.log(g.depth_mm.to_numpy(float))
    A = feats(u_of(g.return_period.to_numpy(float)), np.log(g.duration_h.to_numpy(float)))
    lb = np.full(7, -np.inf); ub = np.full(7, np.inf); lb[6], ub[6] = -0.0065, 0.0
    b = lsq_linear(A, y, bounds=(lb, ub)).x
    ut = np.repeat(RET, len(DUR)); tt = np.tile(DUR, len(RET))
    dep = np.exp(feats(u_of(ut), np.log(tt)).dot(b))
    for T, D, v in zip(ut, tt, dep):
        out.append(dict(station_id=sid, duration_h=D, return_period=T, depth_mm=float(v)))

ddf = pd.DataFrame(out)

def pava(y):
    vals, wts, ids = [], [], []
    for i, yi in enumerate(y):
        vals.append(yi); wts.append(1.0); ids.append([i])
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, i2 = vals.pop(), wts.pop(), ids.pop()
            v1, w1, i1 = vals.pop(), wts.pop(), ids.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); ids.append(i1 + i2)
    r = np.zeros(len(y))
    for v, ii in zip(vals, ids):
        for i in ii:
            r[i] = v
    return r

for (sid, T), g in ddf.groupby(["station_id", "return_period"]):
    g = g.sort_values("duration_h")
    ddf.loc[g.index, "depth_mm"] = np.exp(pava(np.log(g.depth_mm.to_numpy(float))))

# record the largest observed event alongside the estimate (no hard floor)
mx = pd.DataFrame([dict(station_id=s, duration_h=d, max_observed_mm=v["maxobs"], n_years=v["n"])
                   for (s, d), v in site.items()])
ddf = ddf.merge(mx, on=["station_id", "duration_h"], how="left")

ddf.to_parquet(OUT_DDF, index=False)
print(f"regional DDF rows: {len(ddf)} -> {OUT_DDF}")
piv = ddf.pivot_table(index=["station_id", "return_period"], columns="duration_h", values="depth_mm")
print("duration violations:", int((piv.diff(axis=1).iloc[:, 1:] < -1e-6).sum().sum()))
print("\n100-year regional depths (mm):")
print(ddf[ddf.return_period == 100].groupby("duration_h").depth_mm.describe()[["mean", "50%", "max"]].round(1).to_string())
