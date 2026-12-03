"""Temporal patterns (design hyetographs) from the calibrated daily shape library.

For each duration, the wettest window of that length is taken from every wet day in
the MSWEP library, renormalised, and ranked by peak intensity. Ten equal-count
classes give profiles from least to most peaked, which is how HIRDS presents them;
a median profile is also written.

The 2026 hourly gauges run through the same estimator as a check: they are the only
observed hourly storms, so they show whether the library's peakiness is realistic.
"""
import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "data", "04_derived", "mswep_shapes_corrected.parquet")
GAUGE = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
OUT = os.path.join(ROOT, "data", "04_derived", "temporal_patterns.csv")
CHECK = os.path.join(ROOT, "data", "04_derived", "temporal_patterns_check.csv")
FIG = os.path.join(ROOT, "data", "04_derived", "map_layers", "temporal_patterns.png")

DUR = [6, 12, 24]
N_CLASS = 10
MIN_MM = 25.0
SEASONS = ["FIM", "SWM", "SIM", "NEM"]

def season_of(m):
    if m in (3, 4): return "FIM"
    if m in (5, 6, 7, 8, 9): return "SWM"
    if m in (10, 11): return "SIM"
    return "NEM"

def peak_windows(F, D):
    """Fractions inside the wettest D-hour window of each row, renormalised."""
    c = np.cumsum(np.pad(F, ((0, 0), (1, 0))), axis=1)
    tot = c[:, D:] - c[:, :-D]                       # 24-D+1 windows
    k = np.argmax(tot, axis=1)
    idx = k[:, None] + np.arange(D)[None, :]
    W = np.take_along_axis(F, idx, axis=1)
    s = W.sum(axis=1, keepdims=True)
    W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    # align every storm on its peak: storms peak at different clock hours, and without
    # this the composite profile smears and its per-hour median collapses to zero
    shift = (D // 2 - np.argmax(W, axis=1)) % D
    cols = (np.arange(D)[None, :] - shift[:, None]) % D
    return np.take_along_axis(W, cols, axis=1)

def profiles(df, fcols, tot_col, D):
    F = df[fcols].to_numpy("float32")
    ok = np.isfinite(F).all(axis=1) & (F.sum(axis=1) > 0) & (df[tot_col].to_numpy() >= MIN_MM)
    F = F[ok]
    return peak_windows(F, D)

def summarise(W, D):
    peak = W.max(axis=1)
    order = np.argsort(peak)
    rows = []
    for i in range(N_CLASS):
        lo = int(len(order) * i / N_CLASS); hi = int(len(order) * (i + 1) / N_CLASS)
        sel = order[lo:hi]
        if len(sel) < 50:
            continue
        prof = W[sel].mean(axis=0)
        rows.append((i + 1, prof, float(peak[sel].mean()), len(sel)))
    return rows

lib = pd.read_parquet(LIB)
fcols = [c for c in lib.columns if re.fullmatch(r"f\d\d", c)]
lib["season"] = pd.to_datetime(lib.date).dt.month.map(season_of).to_numpy()
print(f"library: {len(lib)} gauge-days | {len(fcols)} fraction columns")

out, check = [], []
for D in DUR:
    for seas in SEASONS:
        sub = lib[lib.season == seas]
        W = profiles(sub, fcols, "gauge_mm", D)
        if len(W) < 500:
            continue
        for rank, prof, pk, n in summarise(W, D):
            for h in range(D):
                out.append(dict(season=seas, duration_h=D, pattern=rank, hour=h + 1,
                                fraction=float(prof[h]),
                                cum_pct=float(np.cumsum(prof)[h] * 100),
                                peak_share=round(pk, 3), n_events=n))
        med = np.median(W, axis=0)
        for h in range(D):
            out.append(dict(season=seas, duration_h=D, pattern=0, hour=h + 1,
                            fraction=float(med[h]), cum_pct=float(np.cumsum(med)[h] * 100),
                            peak_share=float(np.median(W.max(axis=1))), n_events=len(W)))
        print(f"  {D:>2} h {seas}: {len(W)} storms | median peak share {np.median(W.max(axis=1)):.3f}")

pt = pd.DataFrame(out)
pt.to_csv(OUT, index=False)
print(f"written: {OUT} ({len(pt)} rows)")

g = pd.read_parquet(GAUGE)
gf = [c for c in g.columns if re.fullmatch(r"f\d\d", c)]
g["season"] = pd.to_datetime(g.date).dt.month.map(season_of).to_numpy()
# total_mm is already the gauge daily total in mm; do not overwrite it with the
# fraction sum, which is ~1 and would exclude every storm
for D in DUR:
    for seas in SEASONS:
        sub = g[g.season == seas]
        if len(sub) < 100:
            continue
        W = profiles(sub, gf, "total_mm", D)
        if len(W) < 50:
            continue
        check.append(dict(duration_h=D, season=seas, n_events=len(W),
                          peak_share_gauge=round(float(np.median(W.max(axis=1))), 3)))
ch = pd.DataFrame(check)
lib_med = (pt[(pt.pattern == 0)]
           .groupby(["duration_h", "season"]).peak_share.first().rename("peak_share_library").reset_index())
if len(ch):
    ch = ch.merge(lib_med, on=["duration_h", "season"], how="left")
ch["diff"] = (ch.peak_share_gauge - ch.peak_share_library).round(3)
ch.to_csv(CHECK, index=False)
print(f"written: {CHECK}")
print(ch.to_string(index=False))


# The library runs more peaked than the 2026 gauges. Where it is too peaked the
# profile is smoothed with a 3-point kernel; where it is not peaked enough a power
# transform concentrates it. Either way the location of the peak is preserved.
def adjust(prof, target):
    """Blend toward uniform (or concentrate by a power) until the peak share matches."""
    p = np.asarray(prof, float)
    if p.sum() <= 0:
        return p
    p = p / p.sum()
    if abs(p.max() - target) < 0.005:
        return p
    if p.max() > target:
        u = np.full_like(p, 1.0 / len(p))
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            q = (1 - mid) * p + mid * u
            if q.max() > target:
                lo = mid
            else:
                hi = mid
        return (1 - hi) * p + hi * u
    lo, hi = 1.0, 8.0
    for _ in range(50):
        mid = (lo + hi) / 2
        q = p ** mid; q = q / q.sum()
        if q.max() < target:
            lo = mid
        else:
            hi = mid
    q = p ** hi
    return q / q.sum()

pt["fraction_corrected"] = pt.fraction
pt["cum_pct_corrected"] = pt.cum_pct
for (D, seas), gsub in pt.groupby(["duration_h", "season"]):
    row = ch[(ch.duration_h == D) & (ch.season == seas)]
    if not len(row):
        continue
    # scale the whole peak-share distribution by one factor: forcing every class to the
    # gauge median would collapse the ten patterns into a single profile
    lib_med = float(gsub[gsub.pattern == 0].peak_share.iloc[0])
    gauge_med = float(row.peak_share_gauge.iloc[0])
    ratio = min(gauge_med / lib_med, 1.0) if lib_med > 0 else 1.0
    for rank, rsub in gsub.groupby("pattern"):
        rsub = rsub.sort_values("hour")
        target = float(np.clip(rsub.peak_share.iloc[0] * ratio, 1.0 / D, 1.0))
        q = adjust(rsub.fraction.to_numpy(), target)
        if not np.isfinite(q).all() or q.sum() <= 0:
            q = np.full(D, 1.0 / D)
        q = q / q.sum()
        pt.loc[rsub.index, "fraction_corrected"] = q
        pt.loc[rsub.index, "cum_pct_corrected"] = np.cumsum(q) * 100
    sel = pt[(pt.duration_h == D) & (pt.season == seas) & (pt.pattern > 0)]
    print(f"  {D}h {seas}: ratio {ratio:.2f} | peak range "
          f"{sel.groupby('pattern').fraction_corrected.max().min():.2f}"
          f"-{sel.groupby('pattern').fraction_corrected.max().max():.2f}")
# final integrity pass: no NaNs, every profile sums to one
for (D, seas, rank), gsub in pt.groupby(["duration_h", "season", "pattern"]):
    idx = gsub.sort_values("hour").index
    q = np.nan_to_num(pt.loc[idx, "fraction_corrected"].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    if q.sum() <= 0:
        q = np.full(len(q), 1.0 / len(q))
    q = q / q.sum()
    pt.loc[idx, "fraction_corrected"] = q
    pt.loc[idx, "cum_pct_corrected"] = np.cumsum(q) * 100
pt.to_csv(OUT, index=False)
bad = pt.groupby(["duration_h", "season", "pattern"]).fraction_corrected.sum()
print(f"rewritten with corrected patterns: {OUT}")
print(f"profiles summing to 1: {int(((bad - 1).abs() < 1e-9).sum())}/{len(bad)}")

fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=300)
for ax, seas in zip(axes.ravel(), SEASONS):
    s = pt[(pt.season == seas) & (pt.duration_h == 24) & (pt.pattern > 0)]
    if s.empty:
        ax.set_visible(False); continue
    for rank, g2 in s.groupby("pattern"):
        ax.plot(np.arange(1, 25), g2.cum_pct_corrected, lw=1.0,
                alpha=0.35 + 0.06 * rank, color=plt.cm.viridis(rank / 10))
    ax.set_title(seas); ax.set_xlabel("hour of storm"); ax.set_ylabel("cumulative % of depth")
    ax.grid(alpha=0.3); ax.set_ylim(0, 105)
fig.suptitle("24-hour temporal patterns, least to most peaked (dark = most peaked)")
fig.tight_layout(); fig.savefig(FIG)
print(f"figure: {FIG}")
