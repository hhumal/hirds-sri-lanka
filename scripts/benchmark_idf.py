"""Refresh the Ponrajah (1984) and IESL (2020) benchmark comparisons against the current regional DDF."""
import os, re, difflib
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
DER = os.path.join(ROOT, "data", "04_derived")

def norm(x):
    return re.sub(r"[^a-z]", "", str(x).lower())

st = pd.read_csv(ST)
names = {}
for _, r in st.iterrows():
    names.setdefault(norm(r.station_name), r.station_id)
    for a in str(r.aliases).split("|"):
        if a.strip() and a.lower() != "nan":
            names.setdefault(norm(a), r.station_id)
keys = list(names)

def sid_for(name):
    n = norm(name)
    if n in names:
        return names[n], "exact"
    near = difflib.get_close_matches(n, keys, n=1, cutoff=0.85)
    return (names[near[0]], "fuzzy") if near else (None, "missing")

ddf = pd.read_parquet(DDF)

def refresh(fname, value_col, ref_col):
    d = pd.read_csv(os.path.join(DER, fname))
    ids, notes = [], []
    for nm in d.station:
        s, how = sid_for(nm)
        ids.append(s)
        if how != "exact":
            notes.append((nm, s, how))
    d["station_id"] = ids
    for nm, s, how in dict.fromkeys(notes):
        print(f"  {fname}: {nm} -> {s or 'no station'} ({how})")
    keep = d.copy()
    if "return_period" not in keep:
        keep["return_period"] = 100     # Ponrajah tabulates the 100-year curve only
    keep = keep.merge(ddf[["station_id", "duration_h", "return_period", "depth_mm"]],
                      on=["station_id", "duration_h", "return_period"], how="left")
    keep[value_col] = keep.depth_mm
    keep["ratio"] = keep[value_col] / keep[ref_col]
    keep = keep.drop(columns="depth_mm")
    keep.to_csv(os.path.join(DER, fname), index=False)
    return d, keep

print("Ponrajah 1984 (100-year)")
raw_p, p = refresh("benchmark_ponrajah.csv", "ours", "ponrajah")
print(f"  matched {p.ratio.notna().groupby(p.station).any().sum()}/{raw_p.station.nunique()} stations, "
      f"ratio median {p.ratio.median():.2f}, p10 {p.ratio.quantile(.1):.2f}, p90 {p.ratio.quantile(.9):.2f}")
print(p.groupby("duration_h").ratio.agg(["size", "median", "min", "max"]).round(2).to_string())

print("\nIESL 2020")
raw_i, i = refresh("benchmark_iesl.csv", "ours_mm", "paper_mm")
print(f"  matched {i.ratio.notna().groupby(i.station).any().sum()}/{raw_i.station.nunique()} stations, "
      f"ratio median {i.ratio.median():.2f}, p10 {i.ratio.quantile(.1):.2f}, p90 {i.ratio.quantile(.9):.2f}")
print(i.groupby(["duration_h", "return_period"]).ratio.agg(["size", "median"]).round(2).to_string())
print("\nby station (median ratio):")
print(i.groupby("station").ratio.agg(["size", "median"]).round(2).sort_values("median").to_string())
