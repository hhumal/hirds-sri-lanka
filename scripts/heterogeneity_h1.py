"""Hosking-Wallis H1 heterogeneity measure for each station's region.

H1 compares the observed spread of L-CV across a region with the spread expected
when every site is drawn from one common distribution:

    V1 = sum n_i (t2_i - t2_R)^2 / sum n_i
    H1 = (V1 - mu_V1) / sigma_V1

mu and sigma come from simulating homogeneous regions with the observed sizes and
record lengths, sampled from a GEV matched to the regional L-moments. H1 < 1 is
acceptably homogeneous, 1-2 possibly heterogeneous, > 2 definitely heterogeneous.

Simulation is shared across regions with the same site count, so mu and sigma are
evaluated at N and the median record length rather than per region.
"""
import os, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
GW = os.path.join(ROOT, "data", "04_derived", "gauge_weights.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "heterogeneity_h1.csv")

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
MAX_SITES, TARGET_SY, POOL = 20, 600, 60
NEIGHBOURS = 20
REPS = 500
LN2, LN3 = math.log(2.0), math.log(3.0)

def lcv_sorted(X):
    B, n = X.shape
    i = np.arange(1, n + 1)
    b0 = X.mean(1)
    b1 = (X * ((i - 1) / (n - 1))).sum(1) / n
    l2 = 2 * b1 - b0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(l2 > 0, l2 / b0, np.nan)

def lmom34(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - b0; l3 = 6 * b2 - 6 * b1 + b0
    return (l2 / b0 if l2 > 0 else np.nan), (l3 / l2 if l2 > 0 else np.nan)

def gev_from_lmom(l1, l2, t3):
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - LN2 / LN3
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    if abs(k) < 1e-6:
        a = l2 / LN2; return l1 - 0.5772156649 * a, a, 0.0
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    return l1 - a * (1 - g) / k, a, k

def simulate_v1(N, n, t2, t3, weights, reps=REPS, seed=0):
    xi, a, k = gev_from_lmom(1.0, t2, t3)
    rng = np.random.default_rng(seed)
    y = -np.log(rng.random((reps, N, n)))
    x = xi - a * np.log(y) if abs(k) < 1e-6 else xi + a / k * (1 - y ** k)
    X = np.sort(x.reshape(reps * N, n), axis=1)
    t2s = lcv_sorted(X).reshape(reps, N)
    w = weights / weights.sum()
    t2r = (t2s * w).sum(1, keepdims=True)
    v1 = ((t2s - t2r) ** 2 * w).sum(1)
    return float(np.mean(v1)), float(np.std(v1, ddof=1))

def hav(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    s = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(s))

am = pd.read_parquet(AM); am = am[am.valid]
st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
gw = pd.read_csv(GW).set_index("station_id").weight.to_dict()

rows = []
for dur in DUR:
    data = {}
    for sid, g in am[am.duration_h == dur].groupby("station_id"):
        if len(g) >= 15 and sid in st.index:
            data[sid] = g.max_mm.to_numpy(float)
    ids = list(data)
    if len(ids) < 10:
        continue
    t2 = np.array([lmom34(x)[0] for x in data.values()])
    t3 = np.array([lmom34(x)[1] for x in data.values()])
    good = np.isfinite(t2) & np.isfinite(t3)
    A = np.column_stack([t2, t3])
    inv = np.linalg.inv(np.cov(A[good].T))
    n_med = int(np.median([len(x) for x in data.values()]))

    # H1 must be applied to a region defined without reference to the L-moments.
    # The pooling regions are chosen *because* their L-moments are similar, so testing
    # them would be circular and always returns H1 < 0. Use the k nearest gauges instead.
    regions = {}
    for k, sid in enumerate(ids):
        lon0, lat0 = st.loc[sid, "longitude"], st.loc[sid, "latitude"]
        geo = sorted(((hav(lon0, lat0, st.loc[o, "longitude"], st.loc[o, "latitude"]), j)
                      for j, o in enumerate(ids) if o != sid))[:NEIGHBOURS - 1]
        regions[sid] = [k] + [j for _, j in geo]

    # shared null distribution per region size
    cache = {}
    for members in regions.values():
        N = len(members)
        if N not in cache:
            cache[N] = simulate_v1(N, n_med, float(np.nanmedian(t2)), float(np.nanmedian(t3)),
                                   np.ones(N), seed=N)

    for sid, members in regions.items():
        w = np.array([len(data[ids[j]]) * gw.get(ids[j], 1.0) for j in members], float)
        tv = t2[members]
        ok = np.isfinite(tv)
        if ok.sum() < 5:
            continue
        wn = w[ok] / w[ok].sum()
        t2r = (tv[ok] * wn).sum()
        v1 = ((tv[ok] - t2r) ** 2 * wn).sum()
        mu, sd = cache[len(members)]
        h1 = (v1 - mu) / sd if sd > 0 else np.nan
        rows.append(dict(station_id=sid, duration_h=dur, n_sites=len(members),
                         n_years=len(data[sid]), V1=v1, mu_V1=mu, sigma_V1=sd, H1=h1,
                         verdict=("homogeneous" if h1 < 1 else
                                  "possibly heterogeneous" if h1 < 2 else "heterogeneous")))
    print(f"  {dur:>3} h: {len(regions)} regions, median H1 {np.median([r['H1'] for r in rows if r['duration_h'] == dur]):.2f}")

h = pd.DataFrame(rows)
h.to_csv(OUT, index=False)
print(f"\nwritten: {OUT} ({len(h)} regions)")
print("\nverdict share:")
print(h.verdict.value_counts(normalize=True).mul(100).round(1).to_string())
print("\nby duration (median H1, share heterogeneous):")
print(h.groupby("duration_h").agg(H1_median=("H1", "median"),
                                  H1_p90=("H1", lambda x: x.quantile(.9)),
                                  het_share=("verdict", lambda s: (s == "heterogeneous").mean() * 100)).round(2).to_string())
print("\nmost heterogeneous stations (median H1):")
t = h.groupby("station_id").H1.median().sort_values(ascending=False).head(10)
print(t.round(2).to_string())
