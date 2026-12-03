"""Screen the network for discordant gauges and heterogeneous neighbourhoods.

Discordancy D (Hosking & Wallis) measures how far a site's L-moment ratios sit from
its neighbourhood. The heterogeneity ratio compares the observed spread of L-CV
across a neighbourhood with the spread expected from sampling error alone, using
the bootstrap standard errors already computed per gauge; ~1 means the region is
as coherent as its record lengths allow.
"""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ERR = os.path.join(ROOT, "data", "04_derived", "lmoment_errors.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "homogeneity.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
POOL = 60
N_SIM = 2000
D_CRIT = None   # calibrated per duration by simulation below

def lmoments4(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b0 = l1
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    b3 = np.sum((i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3)) * x) / n if n > 3 else np.nan
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    if l2 <= 0:
        return np.nan, np.nan, np.nan
    return l2 / l1, l3 / l2, l4 / l2

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    s = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(s))

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
err = pd.read_parquet(ERR).set_index(["station_id", "duration_h"])
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()

u = {}
for (sid, dur), g in am.groupby(["station_id", "duration_h"]):
    if dur not in DUR or len(g) < 15 or sid not in st.index:
        continue
    t2, t3, t4 = lmoments4(g.max_mm.to_numpy())
    if not np.all(np.isfinite([t2, t3, t4])):
        continue
    u[(sid, dur)] = (t2, t3, t4, len(g))

def gev_from_lmom(l1, l2, t3):
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        a = l2 / math.log(2); return l1 - 0.5772156649 * a, a, 0.0
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - a * (1 - g) / k, a, k

def null_critical(t2, t3, n, N=POOL, reps=N_SIM, seed=0):
    """95th percentile of the discordancy statistic for homogeneous regions of
    N sites with n years each, drawn from a GEV matching the pooled L-moments."""
    xi, a, k = gev_from_lmom(1.0, t2, t3)
    rng = np.random.default_rng(seed)
    i = np.arange(1, n + 1)
    c1 = (i - 1) / (n - 1); c2 = (i - 1) * (i - 2) / ((n - 1) * (n - 2))
    c3 = (i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3))
    out = []
    for _ in range(reps):
        y = -np.log(rng.random((N, n)))
        x = xi - a * np.log(y) if abs(k) < 1e-6 else xi + a / k * (1 - y ** k)
        X = np.sort(x, axis=1)
        b0 = X.mean(1)
        b1 = (X * c1).sum(1) / n
        b2 = (X * c2).sum(1) / n
        b3 = (X * c3).sum(1) / n
        l2 = 2 * b1 - b0
        l3 = 6 * b2 - 6 * b1 + b0
        l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
        U = np.column_stack([l2 / b0, l3 / l2, l4 / l2])
        m = U.mean(0); S = np.cov(U.T)
        ev, evec = np.linalg.eigh(S)
        keep = ev > max(ev.max() * 1e-6, 1e-12)
        Si = (evec[:, keep] / ev[keep]) @ evec[:, keep].T
        d = np.einsum("ij,jk,ik->i", U - m, Si, U - m)
        out.append(np.quantile(d, 0.95))
    return float(np.median(out))

rows = []
CRIT = {}
for dur in DUR:
    vals = [u[(s, dur)] for (s, d) in u if d == dur]
    if len(vals) < 10:
        continue
    t2m = float(np.median([v[0] for v in vals]))
    t3m = float(np.median([v[1] for v in vals]))
    nm = int(np.median([v[3] for v in vals]))
    CRIT[dur] = null_critical(t2m, t3m, nm)
    print(f"  {dur:>3} h: null critical D95 {CRIT[dur]:.2f} (t2 {t2m:.3f}, t3 {t3m:.3f}, n {nm})")

for dur in DUR:
    ids = [s for (s, d) in u if d == dur]
    if len(ids) < 10:
        continue
    P = np.array([[st.loc[s, "longitude"], st.loc[s, "latitude"]] for s in ids])
    for k, sid in enumerate(ids):
        lon0, lat0 = P[k]
        dist = np.array([hav(lon0, lat0, q[0], q[1]) for q in P])
        near = np.argsort(dist)[:POOL]
        pool = [ids[j] for j in near]
        U = np.array([u[(o, dur)][:3] for o in pool])
        N = len(pool)
        mean = U.mean(axis=0)
        S = np.cov(U.T)
        ev, evec = np.linalg.eigh(S)
        keep = ev > max(ev.max() * 1e-6, 1e-12)
        Sinv = (evec[:, keep] / ev[keep]) @ evec[:, keep].T
        v = u[(sid, dur)][:3]
        d = float((v - mean) @ Sinv @ (v - mean))
        t2 = U[:, 0]
        n = np.array([u[(o, dur)][3] for o in pool], float)
        wg = np.array([gw.get(o, 1.0) for o in pool])
        w = n * wg
        t2r = np.average(t2, weights=w)
        v_obs = np.average((t2 - t2r) ** 2, weights=w)
        se = np.array([err.se_lcv.get((o, dur), np.nan) for o in pool])
        ok = np.isfinite(se)
        v_exp = np.average(se[ok] ** 2, weights=w[ok]) if ok.any() else np.nan
        rows.append(dict(station_id=sid, duration_h=dur, n_years=u[(sid, dur)][3],
                         gauge_weight=gw.get(sid, 1.0), discordancy=d,
                         discordant=bool(d > CRIT.get(dur, np.inf)),
                         het_ratio=(v_obs / v_exp if v_exp and v_exp > 0 else np.nan)))

h = pd.DataFrame(rows)
h.to_csv(OUT, index=False)
print(f"written: {OUT} | fits {len(h)} | stations {h.station_id.nunique()}")
print(f"\ndiscordant fits (D>{D_CRIT}): {int(h.discordant.sum())} "
      f"({100*h.discordant.mean():.1f}%) affecting {h[h.discordant].station_id.nunique()} stations")
print("\nby duration:")
print(h.groupby("duration_h").agg(fits=("discordancy", "size"), discordant=("discordant", "sum"),
                                  D_median=("discordancy", "median"),
                                  D_p95=("discordancy", lambda x: x.quantile(.95)),
                                  het_median=("het_ratio", "median"),
                                  het_p90=("het_ratio", lambda x: x.quantile(.90))).round(2).to_string())
print("\nmost discordant gauges (mean D across durations):")
t = h.groupby("station_id").agg(D=("discordancy", "mean"), flagged=("discordant", "sum"),
                                het=("het_ratio", "median"), years=("n_years", "max"),
                                weight=("gauge_weight", "first"))
print(t.sort_values("D", ascending=False).head(12).round(2).to_string())
