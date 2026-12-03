"""Areal reduction factors as a ratio of design quantiles.

ARF(A, T, D) = Q_area(A, T, D) / Q_point(T, D)

For each gauge and each circular area, the areal-mean series is formed from all
gauges inside the circle, its annual maxima are fitted, and the T-year quantile is
divided by the same gauge's point quantile. This is the standard design definition:
it compares like with like, whereas averaging event-by-event ratios is dominated by
single-gauge extremes and returns roughly half the published values.

Network density sets the limit: with one gauge per ~200 km2, areas below ~200 km2
are supported only where gauges cluster.
"""
import os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "arf_gauge.csv")
TABLE = os.path.join(ROOT, "data", "04_derived", "arf_table.csv")
FIG = os.path.join(ROOT, "data", "04_derived", "map_layers", "arf_by_area.png")

DUR_D = [1, 2, 3, 5]
RADII = [5.0, 10.0, 15.0, 25.0, 40.0]
RET = [25, 100]
START = 1979
MIN_DAYS = 330

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_q(l1, l2, t3, T):
    if not np.isfinite(t3) or l2 <= 0:
        return np.nan
    t3 = float(np.clip(t3, -0.6, 0.6))
    c = 2 / (3 + t3) - math.log(2) / math.log(3)
    k = float(np.clip(7.8590 * c + 2.9554 * c * c, -0.5, 0.5))
    y = -math.log(1 - 1 / T)
    if abs(k) < 1e-6:
        a = l2 / math.log(2); xi = l1 - 0.5772156649 * a
        return xi - a * math.log(y)
    g = math.gamma(1 + k)
    a = l2 * k / (g * (1 - 2 ** (-k)))
    xi = l1 - a * (1 - g) / k
    return xi + a / k * (1 - y ** k)

obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs.date)
obs = obs[obs.date.dt.year >= START]
wide = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first").sort_index()

st = pd.read_csv(ST)[["station_id", "longitude", "latitude"]].dropna().set_index("station_id")
ids = [c for c in wide.columns if c in st.index]
pos = np.column_stack([
    st.loc[ids, "longitude"].to_numpy() * 111.32 * np.cos(np.radians(st.loc[ids, "latitude"].to_numpy())),
    st.loc[ids, "latitude"].to_numpy() * 110.57,
])
DM = np.hypot(pos[:, None, 0] - pos[None, :, 0], pos[:, None, 1] - pos[None, :, 1])
days = wide.index
year = days.year.to_numpy()

rows = []
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300, sharey=True)
for T, ax in zip(RET, axes):
    for D in DUR_D:
        S = wide[ids].rolling(D).sum()
        S = S.where(wide[ids].rolling(D).count() == D)
        arr = S.to_numpy("float32")
        filled = np.where(np.isfinite(arr), arr, 0.0)
        valid = np.isfinite(arr).astype("float32")

        # the point quantile must come from annual maxima, like the areal one;
        # fitting the whole daily series (zeros included) gives a badly low value
        point = {}
        am_pt = pd.DataFrame(arr, index=days).groupby(year).max()
        for j, sid in enumerate(ids):
            x = am_pt.iloc[:, j].dropna().to_numpy(float)
            if len(x) < 15:
                continue
            point[sid] = gev_q(*lmoments(x), T)

        for r in RADII:
            inside = DM <= r
            n_in = inside.sum(axis=1).astype("float32")
            W = np.where(inside, 1.0 / np.maximum(n_in, 1)[None, :], 0.0).astype("float32")
            num = filled @ W
            den = valid @ W
            cnt_in = valid @ inside.astype("float32")      # gauges reporting in the circle
            with np.errstate(divide="ignore", invalid="ignore"):
                M = np.where((cnt_in >= 2) & (den > 0), num / den, np.nan)
            # the areal series must be defined on the same days as the point series,
            # otherwise the two quantiles come from different samples
            M = np.where(valid > 0, M, np.nan)
            dfm = pd.DataFrame(M, index=days)
            am = dfm.groupby(year).max()
            cnt = dfm.notna().groupby(year).sum()
            am = am.where(cnt >= MIN_DAYS)
            ratios = []
            for j, sid in enumerate(ids):
                if sid not in point or n_in[j] < 2:
                    continue
                y = am.iloc[:, j].dropna().to_numpy(float)
                if len(y) < 15:
                    continue
                qa = gev_q(*lmoments(y), T)
                if np.isfinite(qa) and np.isfinite(point[sid]) and point[sid] > 0:
                    ratios.append(qa / point[sid])
            ratios = np.array([q for q in ratios if 0.05 < q < 1.20])
            if len(ratios) < 10:
                continue
            rows.append(dict(duration_h=D * 24, return_period=T, radius_km=r,
                             area_km2=math.pi * r * r, arf=float(np.median(ratios)),
                             arf_p25=float(np.percentile(ratios, 25)),
                             arf_p75=float(np.percentile(ratios, 75)), n_stations=len(ratios)))
            print(f"  T{T} {D}d r{r:>4.0f} km: ARF {np.median(ratios):.3f} ({len(ratios)} stations)")
        sub = [x for x in rows if x["duration_h"] == D * 24 and x["return_period"] == T]
        if sub:
            ax.plot([x["area_km2"] for x in sub], [x["arf"] for x in sub], "o-", label=f"{D} day")
    ax.set_xscale("log"); ax.set_xlabel("area (km2)")
    ax.set_title(f"ARF, {T}-year"); ax.grid(alpha=0.3); ax.legend(title="duration", fontsize=8)
axes[0].set_ylabel("ARF")
fig.tight_layout(); fig.savefig(FIG)

out = pd.DataFrame(rows)
out.to_parquet(OUT, index=False)

def pava(y, inc=True):
    v, w = [], []
    for yi in (y if inc else -y):
        v.append(yi); w.append(1)
        while len(v) > 1 and v[-2] > v[-1]:
            v2, w2 = v.pop(), w.pop(); v1, w1 = v.pop(), w.pop()
            v.append((v1 * w1 + v2 * w2) / (w1 + w2)); w.append(w1 + w2)
    r = np.repeat(v, w)[:len(y)]
    return r if inc else -r

# ARF must fall as area grows and rise as duration grows; smooth any reversals
tbl = []
for T in RET:
    sub = out[out.return_period == T]
    areas = sorted(sub.area_km2.unique()); durs = sorted(sub.duration_h.unique())
    M = np.array([[sub[(sub.area_km2 == a) & (sub.duration_h == d)].arf.mean() for d in durs] for a in areas])
    M = np.where(np.isfinite(M), M, np.nanmean(M))
    for _ in range(20):
        for j in range(len(durs)):
            M[:, j] = pava(M[:, j], inc=False)
        for i in range(len(areas)):
            M[i, :] = pava(M[i, :], inc=True)
    for i, a in enumerate(areas):
        for j, d in enumerate(durs):
            raw = sub[(sub.area_km2 == a) & (sub.duration_h == d)]
            tbl.append(dict(return_period=T, area_km2=round(a, 0), duration_h=d,
                            arf=round(float(M[i, j]), 3),
                            arf_raw=round(float(raw.arf.iloc[0]), 3) if len(raw) else np.nan,
                            n_stations=int(raw.n_stations.iloc[0]) if len(raw) else 0))
pd.DataFrame(tbl).to_csv(TABLE, index=False)
print(f"written: {TABLE}")
print(pd.DataFrame(tbl).pivot_table(index="area_km2", columns=["return_period", "duration_h"],
                                    values="arf").round(3).to_string())
print(f"written: {OUT} ({len(out)} rows) | figure: {FIG}")
for T in RET:
    print(f"ARF at the {T}-year return period (median across stations):")
    print(out[out.return_period == T].pivot_table(index="area_km2", columns="duration_h",
                                                  values="arf").round(3).to_string())
