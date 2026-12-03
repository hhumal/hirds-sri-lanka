"""Temporal patterns for 2-5 day storms.

A multi-day profile is the hourly sequence across the whole window: each day
contributes its gauge total times its within-day fraction. Windows containing a
missing day are dropped. The 2026 hourly gauges give an independent peak share.
"""
import os, re
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
OBS = os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet")
GAUGE = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "temporal_patterns_multiday.csv")
CHECK = os.path.join(ROOT, "data", "04_derived", "temporal_patterns_multiday_check.csv")

DUR_D = [2, 3, 4, 5]
N_CLASS, TOP_N, MIN_MM, CAP = 10, 20, 25.0, 5000
SEASONS = ["FIM", "SWM", "SIM", "NEM"]
rng = np.random.default_rng(0)

def season_of(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def align(W):
    D = W.shape[1]
    shift = (D // 2 - np.argmax(W, axis=1)) % D
    cols = (np.arange(D)[None, :] - shift[:, None]) % D
    return np.take_along_axis(W, cols, axis=1)

def storm_profiles(tot, frac, D):
    """Wettest D-day windows: hourly fractions and their start indices."""
    n = len(tot)
    if n < D + 30:
        return np.empty((0, D * 24)), np.array([], int)
    good = np.isfinite(tot) & np.all(np.isfinite(frac), axis=1)
    hourly = np.where(good[:, None], tot[:, None] * np.nan_to_num(frac), 0.0).ravel()
    csum = np.concatenate([[0.0], np.cumsum(np.where(good, tot, 0.0))])
    starts = np.arange(0, n - D + 1)
    wsum = csum[starts + D] - csum[starts]
    full = np.convolve(good.astype(int), np.ones(D, int), mode='valid') == D
    wsum = np.where(full, wsum, -1.0)
    order = np.argsort(wsum)[::-1][:TOP_N * 10]
    keep = [s for s in order if wsum[s] >= MIN_MM][:TOP_N]
    if not keep:
        return np.empty((0, D * 24)), np.array([], int)
    W = np.stack([hourly[s * 24:(s + D) * 24] for s in keep]).astype("float32")
    ssum = W.sum(axis=1, keepdims=True)
    W = np.divide(W, ssum, out=np.zeros_like(W), where=ssum > 0)
    return align(W), np.array(keep)

def collect(store, tot, frac, days, D):
    W, starts = storm_profiles(tot, frac, D)
    for k, s in enumerate(starts):
        seas = season_of(days[s + D - 1].month)
        cell = store[(D * 24, seas)]
        if len(cell) < CAP:
            cell.append((float(W[k].max()), W[k]))

# ---- library, per gauge --------------------------------------------------
lib = pd.read_parquet(LIB)
fcols = [c for c in lib.columns if re.fullmatch(r"f\d\d", c)]
lib["date"] = pd.to_datetime(lib.date)
obs = pd.read_parquet(OBS, columns=["station_id", "date", "rainfall_mm", "is_primary"])
obs = obs[obs.is_primary].copy()
obs["date"] = pd.to_datetime(obs.date)
obs_by = {k: v.sort_values("date") for k, v in obs.groupby("station_id")}
lib_by = {k: v for k, v in lib.groupby("station_id")}
print(f"library stations {len(lib_by)} | observations {len(obs_by)}")

store = defaultdict(list)
done = 0
for sid, g in obs_by.items():
    days = pd.date_range(g.date.min(), g.date.max(), freq="D")
    tot = g.set_index("date").rainfall_mm.reindex(days).to_numpy(float)
    F = np.full((len(days), 24), np.nan, "float32")
    if sid in lib_by:
        lg = lib_by[sid].set_index("date")
        pos = pd.Series(np.arange(len(days)), index=days)
        idx = pos.reindex(lg.index).dropna().astype(int)
        F[idx.to_numpy()] = lg.loc[idx.index, fcols].to_numpy("float32")
    for D in DUR_D:
        collect(store, tot, F, days, D)
    done += 1
    if done % 50 == 0:
        print(f"  {done} stations", flush=True)

rows = []
for (dur, seas), items in sorted(store.items()):
    if len(items) < 500:
        continue
    peaks = np.array([p for p, _ in items])
    W = np.stack([w for _, w in items])
    order = np.argsort(peaks)
    for i in range(N_CLASS):
        lo, hi = int(len(order) * i / N_CLASS), int(len(order) * (i + 1) / N_CLASS)
        sel = order[lo:hi]
        if len(sel) < 50:
            continue
        prof = W[sel].mean(axis=0)
        prof = prof / prof.sum()
        for h in range(dur):
            rows.append(dict(season=seas, duration_h=dur, pattern=i + 1, hour=h + 1,
                             fraction=float(prof[h]), cum_pct=float(np.cumsum(prof)[h] * 100),
                             peak_share=round(float(peaks[sel].mean()), 3), n_events=len(sel)))
    med = np.median(W, axis=0); med = med / med.sum()
    for h in range(dur):
        rows.append(dict(season=seas, duration_h=dur, pattern=0, hour=h + 1,
                         fraction=float(med[h]), cum_pct=float(np.cumsum(med)[h] * 100),
                         peak_share=float(np.median(peaks)), n_events=len(W)))

pt = pd.DataFrame(rows)
pt.to_csv(OUT, index=False)
print(f"written: {OUT} ({len(pt)} rows, {pt.duration_h.nunique()} durations)")

# ---- gauge check ---------------------------------------------------------
g = pd.read_parquet(GAUGE)
gf = [c for c in g.columns if re.fullmatch(r"f\d\d", c)]
g["date"] = pd.to_datetime(g.date)
chk = defaultdict(list)
for sid, gg in g.groupby("station"):
    gg = gg.sort_values("date")
    days = pd.date_range(gg.date.min(), gg.date.max(), freq="D")
    tot = gg.set_index("date").total_mm.reindex(days).to_numpy(float)
    F = np.full((len(days), 24), np.nan, "float32")
    pos = pd.Series(np.arange(len(days)), index=days)
    idx = pos.reindex(gg.date).dropna().astype(int)
    F[idx.to_numpy()] = gg[gf].to_numpy("float32")
    for D in DUR_D:
        W, starts = storm_profiles(tot, F, D)
        for k, s in enumerate(starts):
            chk[(D * 24, season_of(days[s + D - 1].month))].append(float(W[k].max()))

crows = []
for (dur, seas), v in chk.items():
    if len(v) < 20:
        continue
    crows.append(dict(duration_h=dur, season=seas, n_events=len(v),
                      peak_share_gauge=round(float(np.median(v)), 3)))
ch = pd.DataFrame(crows)
lib_med = (pt[pt.pattern == 0].rename(columns={"peak_share": "peak_share_library"})
           .drop_duplicates(["duration_h", "season"])[["duration_h", "season", "peak_share_library"]])
ch = ch.merge(lib_med, on=["duration_h", "season"], how="left")
ch["ratio"] = (ch.peak_share_gauge / ch.peak_share_library).round(3)
ch.to_csv(CHECK, index=False)
print(f"written: {CHECK}")
print(ch.sort_values(['duration_h', 'season']).to_string(index=False))
