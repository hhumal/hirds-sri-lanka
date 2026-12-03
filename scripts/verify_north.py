"""Verification report for the northern gauges (Jaffna, Mannar, Vavunia, Kilinochchi).

Answers four questions per station: is the record complete, are its peaks
corroborated by neighbours, is it stationary, and do its design values survive
removing the largest observations. Writes data/04_derived/north_verification.csv.
"""
import os, math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
AM = os.path.join(ROOT, "data", "04_derived", "annual_maxima.parquet")
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
TIV = os.path.join(ROOT, "data", "04_derived", "top_value_influence.csv")
EV = os.path.join(ROOT, "data", "04_derived", "extreme_events_verified.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "north_verification.csv")

TARGETS = {
    "Jaffna": "SL-0129", "Mannar": "SL-0189", "Vavunia": "SL-0294", "Kilinochchi": "SL-0128",
}
RADIUS_KM = 100.0

st = pd.read_csv(ST)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs.date)

def lmoments(x):
    x = np.sort(np.asarray(x, float)); n = len(x); i = np.arange(1, n + 1)
    l1 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l2 = 2 * b1 - l1; l3 = 6 * b2 - 6 * b1 + l1
    return l1, l2, (l3 / l2 if l2 > 0 else np.nan)

def gev_from_lmom(l1, l2, t3):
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

def at_site_100(x):
    l1, l2, t3 = lmoments(x)
    if not np.isfinite(t3) or l2 <= 0:
        return np.nan
    xi, a, k = gev_from_lmom(l1, l2, t3)
    return gev_q(100, xi, a, k)

def pettitt(x):
    x = np.asarray(x, float); n = len(x)
    U = np.array([np.sum(np.sign(x[:t + 1, None] - x[None, t + 1:])) for t in range(n - 1)])
    K = np.abs(U).max(); k = int(np.argmax(np.abs(U)))
    p = min(1.0, 2 * math.exp(-6 * K * K / (n ** 3 + n ** 2)))
    return int(k), float(p)

def km_tree():
    pts = st.dropna(subset=["longitude", "latitude"])
    xy = np.column_stack([pts.longitude.to_numpy() * 111.32 * np.cos(np.radians(pts.latitude.to_numpy())),
                          pts.latitude.to_numpy() * 110.57])
    return cKDTree(xy), pts.station_id.to_numpy(), xy

tree, ids, xy = km_tree()
am = pd.read_parquet(AM)
am = am[(am.valid) & (am.duration_h == 24)]
ddf = pd.read_parquet(DDF)
tiv = pd.read_csv(TIV) if os.path.exists(TIV) else pd.DataFrame()
tiv24 = tiv[tiv.duration_h == 24] if len(tiv) else pd.DataFrame()
ev = pd.read_csv(EV) if os.path.exists(EV) else pd.DataFrame()
by_date = obs.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="first")
obs_by_station = {k: v.sort_values("date") for k, v in obs.groupby("station_id")}

def spatial_profile(sid, nb_ids, thresh=50.0):
    """Typical ratio to the neighbour median on heavy days, and the share of days
    that exceed three times that ratio. Returns (typical, rate, n)."""
    o2 = obs_by_station.get(sid)
    if o2 is None or not nb_ids:
        return np.nan, np.nan, 0
    h = o2[o2.rainfall_mm >= thresh]
    if h.empty:
        return np.nan, np.nan, 0
    mat = by_date.reindex(index=h.date.to_numpy(), columns=nb_ids).to_numpy(float)
    cnt = np.sum(np.isfinite(mat), axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(mat), mat, np.nan), axis=1)
    ok = (cnt >= 3) & np.isfinite(med) & (med > 0)
    if ok.sum() < 5:
        return np.nan, np.nan, int(ok.sum())
    ratio = h.rainfall_mm.to_numpy(float)[ok] / med[ok]
    typ = float(np.median(ratio))
    return typ, float(np.mean(ratio > 3 * typ)), int(ok.sum())

rows = []
# national baseline for the spatial-consistency metric, so a station's rate can be ranked
nat = {}
for j, s2 in enumerate(ids):
    nb2 = [k for k in tree.query_ball_point(xy[j], RADIUS_KM) if ids[k] != s2]
    _, rate2, n2 = spatial_profile(s2, [ids[k] for k in nb2])
    if np.isfinite(rate2) and n2 >= 20:
        nat[s2] = rate2
nat_rates = np.array(list(nat.values()))
print(f"spatial-consistency baseline: {len(nat_rates)} gauges, median rate {np.median(nat_rates):.1%}, "
      f"p90 {np.percentile(nat_rates, 90):.1%}")

for name, sid in TARGETS.items():
    if sid not in set(st.station_id):
        rows.append(dict(station=name, station_id=None, verdict="no gauge in network",
                         note="No station file exists; nothing to verify."))
        continue
    o = obs[obs.station_id == sid].sort_values("date")
    if o.empty:
        rows.append(dict(station=name, station_id=sid, verdict="no daily record", note=""))
        continue
    y = o.date.dt.year
    per_year = o.groupby(y).size()
    gaps = o.date.diff().dt.days.fillna(1)
    # annual 24h maxima
    a = am[am.station_id == sid].sort_values("year")
    x = a.max_mm.to_numpy(float)
    k_cp, p_cp = pettitt(x) if len(x) >= 10 else (np.nan, np.nan)
    rho, p_tr = spearmanr(a.year.to_numpy(), x) if len(x) >= 8 else (np.nan, np.nan)
    # peak corroboration
    i = int(np.where(ids == sid)[0][0])
    nb = [j for j in tree.query_ball_point(xy[i], RADIUS_KM) if ids[j] != sid]
    top = o.nlargest(10, "rainfall_mm")
    corr = []
    for _, r in top.iterrows():
        others = by_date.loc[r.date, [ids[j] for j in nb]] if r.date in by_date.index else pd.Series(dtype=float)
        others = pd.Series(others).dropna()
        corr.append(dict(date=r.date.date(), value=round(float(r.rainfall_mm), 1), n=len(others),
                         neighbour_median=round(float(others.median()), 1) if len(others) else np.nan))
    c = pd.DataFrame(corr)
    # spatial consistency, measured against the same gauge's own usual exaggeration
    typical, out_rate, n_heavy = spatial_profile(sid, [ids[j] for j in nb])
    # design values, with and without the largest observations
    v = ddf[(ddf.station_id == sid) & (ddf.duration_h == 24) & (ddf.return_period == 100)]
    q_all = at_site_100(x)
    q_trim = at_site_100(np.sort(x)[:-3]) if len(x) > 6 else np.nan
    evs = ev[ev.station_id == sid] if len(ev) else pd.DataFrame()
    verified = evs[evs.status.astype(str).str.startswith("verified")].shape[0] if len(evs) else 0
    chart = ""
    if len(evs):
        topv = float(o.rainfall_mm.max())
        hit = evs[(evs.value_mm - topv).abs() < 0.5]
        if len(hit):
            chart = str(hit.status.iloc[0])
    rows.append(dict(
        station=name, station_id=sid, top_event_status=chart or None, verified_charts=int(verified),
        first=o.date.min().date(), last=o.date.max().date(),
        years=len(per_year), complete_years=int((per_year >= 330).sum()),
        min_days_year=int(per_year.min()), median_days_year=int(per_year.median()),
        longest_gap_days=int(gaps.max()),
        n_annual_max=len(x), max_obs_mm=round(float(np.max(o.rainfall_mm)), 1),
        pettitt_year=int(a.year.iloc[k_cp]) if np.isfinite(k_cp) else None,
        pettitt_p=round(p_cp, 3) if np.isfinite(p_cp) else None,
        trend_rho=round(float(rho), 2) if np.isfinite(rho) else None,
        trend_p=round(float(p_tr), 3) if np.isfinite(p_tr) else None,
        outlier_rate=round(out_rate, 3) if np.isfinite(out_rate) else None,
        spatial_pctile=(round(float((nat_rates < out_rate).mean() * 100), 0)
                        if np.isfinite(out_rate) and len(nat_rates) else None),
        typical_ratio=round(typical, 2) if np.isfinite(typical) else None,
        top_change_pct=(round(float(tiv24[tiv24.station_id == sid].change_pct.iloc[0]), 1)
                        if len(tiv24) and (tiv24.station_id == sid).any() else None),
        top_change_pctile=(
            round(float((tiv24.change_pct < tiv24[tiv24.station_id == sid].change_pct.iloc[0]).mean() * 100), 0)
            if len(tiv24) and (tiv24.station_id == sid).any() else None),
        n_neighbours=len(nb),
        top1_ratio=round(c.value.iloc[0] / c.neighbour_median.iloc[0], 2) if len(c) and c.neighbour_median.iloc[0] > 0 else None,
        q100_at_site=round(q_all, 0) if np.isfinite(q_all) else None,
        q100_without_top3=round(q_trim, 0) if np.isfinite(q_trim) else None,
        q100_regional=round(float(v.depth_mm.iloc[0]), 0) if len(v) else None,
        verdict="",
    ))
    print(f"\n== {name} ({sid})")
    print(f"  {o.date.min().date()} to {o.date.max().date()} | {len(per_year)} years, "
          f"{int((per_year>=330).sum())} complete | longest gap {int(gaps.max())} d")
    print(f"  annual maxima n={len(x)} | max observed {o.rainfall_mm.max():.1f} mm")
    print(f"  Pettitt break {int(a.year.iloc[k_cp]) if np.isfinite(k_cp) else '-'} (p={p_cp:.3f}) | "
          f"trend rho={rho:.2f} (p={p_tr:.3f})" if np.isfinite(p_tr) else "  too few years for tests")
    print(f"  inconsistent days (>3x its own usual exaggeration of {typical:.1f}x): {out_rate:.1%} of {n_heavy} heavy days")
    print(f"  100-yr 24h: regional {v.depth_mm.iloc[0]:.0f} | at-site {q_all:.0f} | without top 3 {q_trim:.0f}" if len(v) else "")
    print("  top 3 peaks:")
    print(c.head(3).to_string(index=False, header=False))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"\nwritten: {OUT}")

# verdicts
for i, r in out.iterrows():
    if r.get("station_id") is None or pd.isna(r.get("station_id")):
        out.loc[i, "verdict"] = "no gauge in network"
        continue
    issues = []
    if r.complete_years and r.complete_years < 18:
        issues.append("short record")
    if pd.notna(r.pettitt_p) and r.pettitt_p < 0.10:
        issues.append(f"break ~{r.pettitt_year}")
    if pd.notna(r.outlier_rate) and r.outlier_rate > 0.10:
        issues.append("inconsistent days")
    if pd.notna(r.get("top_change_pctile")) and r.top_change_pctile < 10:
        issues.append(f"top-value driven ({r.get('top_event_status') or 'uncharted'})")
    out.loc[i, "verdict"] = "; ".join(issues) if issues else "passes"
out.to_csv(OUT, index=False)
print("\nverdicts:")
print(out[["station", "complete_years", "pettitt_p", "outlier_rate", "typical_ratio",
           "spatial_pctile", "top_change_pct", "top_change_pctile", "q100_at_site", "verdict"]].to_string(index=False))
