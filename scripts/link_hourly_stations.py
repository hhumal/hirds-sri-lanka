"""Link the 2026 hourly gauge names to the station registry.

Most of the 37 hourly sites are registry gauges under a different spelling; a few
are new sites that appear only in the telemetry extract.
"""
import os, re, difflib
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, "data", "04_derived", "hourly_gauges_shapes.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "hourly_station_link.csv")

MANUAL = {
    "ampara": "SL-0010",       # AMPARAI TANK
    "baddegama": "SL-0022",    # BADDEGAMA ESTATE
    "hanwella": "SL-0108",     # HANWELLA GROUP
    "moraketiya": "SL-0207",   # Moraketiya Udawalawa reservoir
}

def norm(x):
    return re.sub(r"[^a-z]", "", str(x).lower())

st = pd.read_csv(ST)
cand = {}
for _, r in st.iterrows():
    cand.setdefault(norm(r.station_name), r.station_id)
    for a in str(r.aliases).split("|"):
        if a.strip() and a.lower() != "nan":
            cand.setdefault(norm(a), r.station_id)
keys = list(cand)

h = pd.read_parquet(H, columns=["station"])
names = sorted(h.station.unique())
rows = []
for n in names:
    k = norm(n)
    if k in MANUAL:
        rows.append(dict(hourly_name=n, station_id=MANUAL[k], match="manual"))
    elif k in cand:
        rows.append(dict(hourly_name=n, station_id=cand[k], match="exact"))
    else:
        near = difflib.get_close_matches(k, keys, n=1, cutoff=0.90)
        if near:
            rows.append(dict(hourly_name=n, station_id=cand[near[0]], match="fuzzy"))
        else:
            rows.append(dict(hourly_name=n, station_id=None, match="new_site"))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"written: {OUT}")
print(out.match.value_counts().to_string())
print(f"linked {out.station_id.notna().sum()} of {len(out)} hourly sites "
      f"({out.station_id.nunique()} distinct gauges)")
print("\nnew sites not in the registry:")
print("  " + ", ".join(out[out.match == "new_site"].hourly_name))
