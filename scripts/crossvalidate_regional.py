"""Leave-one-out cross-validation: predict each gauge from its neighbours and compare."""
import os, math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "crossvalidation_regional.csv")

DUR = [1, 6, 24, 120]
T = 100

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gp(l1, l2, t3):
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        a = l2 / math.log(2); return l1 - 0.5772156649 * a, a, 0.0
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - a * (1 - g) / k, a, k

def q(T, xi, a, k):
    y = -math.log(1 - 1 / T)
    return xi - a * math.log(y) if abs(k) < 1e-6 else xi + a / k * (1 - y ** k)

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
tr = Transformer.from_crs(4326, 5235, always_xy=True)
xy = {s: tr.transform(st.loc[s, "longitude"], st.loc[s, "latitude"]) for s in st.index}

rows = []
for dur in DUR:
    S = {}
    for sid, g in am[am.duration_h == dur].groupby("station_id"):
        if len(g) < 15 or sid not in xy:
            continue
        l1, l2, t3 = lmoments(g.max_mm.to_numpy())
        if np.isfinite(t3) and l2 > 0:
            S[sid] = dict(n=len(g), rmed=float(np.median(g.max_mm)), lcv=l2 / l1, lskew=t3)
    ids = list(S)
    P = np.array([xy[s] for s in ids])
    A = np.array([[S[s]["lcv"], S[s]["lskew"]] for s in ids])
    inv = np.linalg.inv(np.cov(A.T))
    tree = cKDTree(P)
    for k, sid in enumerate(ids):
        d, i = tree.query(P[k], k=min(41, len(ids)))
        pool = [ids[j] for j in np.atleast_1d(i)[1:]]
        v = A[k]
        md = sorted((((np.array([S[o]["lcv"], S[o]["lskew"]]) - v) @ inv
                      @ (np.array([S[o]["lcv"], S[o]["lskew"]]) - v)), o) for o in pool)
        chosen, sy = [], 0
        for _, o in md:
            if sy >= 600 or len(chosen) >= 20:
                break
            chosen.append(o); sy += S[o]["n"]
        if len(chosen) < 8:
            continue
        w = np.array([S[o]["n"] for o in chosen], float)
        t2r = np.average([S[o]["lcv"] for o in chosen], weights=w)
        t3r = np.average([S[o]["lskew"] for o in chosen], weights=w)
        xi, a, kk = gp(1.0, t2r, t3r)
        pred = S[sid]["rmed"] * q(T, xi, a, kk) / q(2, xi, a, kk)
        xi, a, kk = gp(1.0, S[sid]["lcv"], S[sid]["lskew"])
        at = S[sid]["rmed"] * q(T, xi, a, kk) / q(2, xi, a, kk)
        rows.append(dict(station_id=sid, duration_h=dur, n=S[sid]["n"],
                         at_site_mm=at, loo_regional_mm=pred,
                         rel_err_pct=(pred - at) / at * 100))
    print(f"{dur}h done ({sum(1 for r in rows if r['duration_h']==dur)} stations)")

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"\nwritten: {OUT}")
print("\nleave-one-out error vs at-site estimate, T=100:")
g = out.groupby("duration_h").rel_err_pct
print(pd.DataFrame({"median_bias": g.median(), "median_abs": g.apply(lambda x: x.abs().median()),
                    "p90_abs": g.apply(lambda x: x.abs().quantile(0.9))}).round(1).to_string())
