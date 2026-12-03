"""Uncertainty bands from bootstrapping the whole estimation chain.

The at-site-only band rescaled L-skew by its bootstrap error and left everything else
fixed. This resamples years at every site, recomputes the index (RMED), both sets of
L-moments, the regional average and the at-site/regional blend, and takes the 2.5th
and 97.5th percentiles. Region membership is held at its full-sample value, so the
band covers parameter and index error but not the choice of region.
"""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
FIN = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "idf_uncertainty.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]
MAX_SITES, TARGET_SY, POOL, BLEND_K = 20, 600, 60, 20
B = 400
LN2, LN3 = math.log(2.0), math.log(3.0)

def lmom3(X):
    """L-CV and L-skew for each row of X (already sorted)."""
    Bn, n = X.shape
    i = np.arange(1, n + 1)
    b0 = X.mean(1)
    b1 = (X * ((i - 1) / (n - 1))).sum(1) / n
    b2 = (X * ((i - 1) * (i - 2) / ((n - 1) * (n - 2)))).sum(1) / n
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    with np.errstate(divide="ignore", invalid="ignore"):
        t2 = np.where(l2 > 0, l2 / b0, np.nan)
        t3 = np.where(l2 > 0, l3 / np.where(l2 > 0, l2, 1.0), np.nan)
    return t2, t3

def gev_vec(t2, t3):
    """Precision and shape from unit-mean L-moments (l1=1, l2=t2)."""
    t3c = np.clip(t3, -0.6, 0.6)
    c = 2 / (3 + t3c) - LN2 / LN3
    k = np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5)
    small = np.abs(k) < 1e-6
    kk = np.where(small, 1e-6, k)
    g = np.exp(np.vectorize(math.lgamma)(1 + kk))
    a = np.where(small, t2 / LN2, t2 * kk / (g * (1 - 2 ** (-kk))))
    xi = np.where(small, 1.0 - 0.5772156649 * a, 1.0 - a * (1 - g) / kk)
    return xi, a, k

def q_growth(T, xi, a, k):
    y = -math.log(1 - 1 / T)
    with np.errstate(divide="ignore", invalid="ignore"):
        big = xi + a / np.where(np.abs(k) < 1e-6, 1e-6, k) * (1 - y ** k)
    sm = xi - a * math.log(y)
    return np.where(np.abs(k) < 1e-6, sm, big)

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    s = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(s))

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()
fin = pd.read_parquet(FIN).set_index(["station_id", "duration_h", "return_period"]).depth_mm
rng = np.random.default_rng(7)

out = []
for dur in DUR:
    data = {}
    for sid, g in am[am.duration_h == dur].groupby("station_id"):
        if len(g) >= 15 and sid in st.index:
            data[sid] = g.max_mm.to_numpy(float)
    ids = list(data)
    if len(ids) < 10:
        continue
    x_all = [data[s] for s in ids]
    t2_pt = np.array([lmom3(np.sort(x)[None, :])[0][0] for x in x_all])
    t3_pt = np.array([lmom3(np.sort(x)[None, :])[1][0] for x in x_all])
    A = np.column_stack([t2_pt, t3_pt])
    inv = np.linalg.inv(np.cov(A.T))

    # donor sets, held fixed across replicates
    donors = {}
    for k, sid in enumerate(ids):
        lon0, lat0 = st.loc[sid, "longitude"], st.loc[sid, "latitude"]
        geo = sorted(((hav(lon0, lat0, st.loc[o, "longitude"], st.loc[o, "latitude"]), j)
                      for j, o in enumerate(ids) if o != sid))[:POOL]
        v = A[k]
        md = sorted(((((A[j] - v) @ inv @ (A[j] - v)), j) for _, j in geo))
        chosen, sy = [], len(data[sid])
        for _, j in md:
            if sy >= TARGET_SY or len(chosen) >= MAX_SITES:
                break
            chosen.append(j); sy += len(data[ids[j]])
        donors[k] = np.array(chosen, int)

    # resample years at every site
    t2b = np.empty((B, len(ids))); t3b = np.empty((B, len(ids))); rmedb = np.empty((B, len(ids)))
    for j, x in enumerate(x_all):
        n = len(x)
        X = np.sort(x[rng.integers(0, n, size=(B, n))], axis=1)
        t2b[:, j], t3b[:, j] = lmom3(X)
        rmedb[:, j] = np.median(X, axis=1)
    t2b = np.where(np.isfinite(t2b), t2b, t2_pt[None, :])
    t3b = np.where(np.isfinite(t3b), t3b, t3_pt[None, :])

    for k, sid in enumerate(ids):
        d = donors[k]
        if len(d) == 0:
            continue
        w = np.array([len(data[ids[j]]) * gw.get(ids[j], 1.0) for j in d], float)
        rt2 = (t2b[:, d] * w).sum(1) / w.sum()
        rt3 = (t3b[:, d] * w).sum(1) / w.sum()
        xi_r, a_r, k_r = gev_vec(rt2, rt3)
        q2_r = q_growth(2, xi_r, a_r, k_r)
        xi_s, a_s, k_s = gev_vec(t2b[:, k], t3b[:, k])
        q2_s = q_growth(2, xi_s, a_s, k_s)
        n = len(data[sid])
        ws = float(np.clip(gw.get(sid, 1.0) * n / (n + BLEND_K), 0.0, 1.0))
        for T in RET:
            sim = rmedb[:, k] * (ws * q_growth(T, xi_s, a_s, k_s) / q2_s
                                 + (1 - ws) * q_growth(T, xi_r, a_r, k_r) / q2_r)
            sim = sim[np.isfinite(sim)]
            if len(sim) < 50:
                continue
            point = fin.get((sid, dur, T), np.nan)
            lo, hi = np.percentile(sim, [2.5, 97.5])
            out.append(dict(station_id=sid, duration_h=dur, return_period=T,
                            central_mm=float(point), bootstrap_median_mm=float(np.median(sim)),
                            lower_mm=float(lo), upper_mm=float(hi),
                            n_years=n, n_boot=len(sim)))
    print(f"  {dur:>3} h done ({len(ids)} stations)")

u = pd.DataFrame(out)
print(f"rows: {len(u)}")
# a published depth must not fall as the return period or the duration rises; the raw
# percentiles can, so raise each bound to its running maximum along both axes
for _ in range(4):
    u = u.sort_values(["station_id", "duration_h", "return_period"])
    u["lower_mm"] = u.groupby(["station_id", "duration_h"]).lower_mm.cummax()
    u["upper_mm"] = u.groupby(["station_id", "duration_h"]).upper_mm.cummax()
    u = u.sort_values(["station_id", "return_period", "duration_h"])
    u["lower_mm"] = u.groupby(["station_id", "return_period"]).lower_mm.cummax()
    u["upper_mm"] = u.groupby(["station_id", "return_period"]).upper_mm.cummax()

# ratios are taken against the bootstrap median: the published central value is DDF-smoothed
# across durations, so it is not the centre of the raw bootstrap distribution
u["r_lower"] = u.lower_mm / u.bootstrap_median_mm
u["r_upper"] = u.upper_mm / u.bootstrap_median_mm
u["r_lo"] = u.r_lower
u["r_up"] = u.r_upper
u.to_csv(OUT, index=False)
bad_t = int((u.sort_values(["station_id", "duration_h", "return_period"])
             .groupby(["station_id", "duration_h"]).lower_mm.diff() < -1e-6).sum())
bad_d = int((u.sort_values(["station_id", "return_period", "duration_h"])
             .groupby(["station_id", "return_period"]).lower_mm.diff() < -1e-6).sum())
print(f"monotonicity: return-period {bad_t}, duration {bad_d}")
print(f"written: {OUT} ({len(u)} rows)")
print("\nband ratio by duration (all return periods):")
print(u.groupby("duration_h").agg(lower=("r_lo", "median"), upper=("r_up", "median")).round(3).to_string())
print("\nat the 100-year return period:")
t = u[u.return_period == 100].groupby("duration_h")[["r_lo", "r_up"]].median()
t["width_pct"] = ((t.r_up - t.r_lo) / 1.0 * 100).round(0)
print(t.round(3).to_string())
