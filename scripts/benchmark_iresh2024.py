"""Third benchmark: the regional IDF equations of Iresh et al. (2024).

Source: J. Hydrol. Eng. 29(5), doi:10.1061/JHYEFF.HEENG-6167, reproduced in the
Hydrological Annual 2020/21, Table 4 (coefficients A, B, E by region and
return period) and Table 5 (which region each of six named stations belongs to).
Eq. 26 of the study spells the form out for region 1 at the 2-year return period:
I = 108.108 x (D + 0.845)^-0.873, against Table 4's A=108.108, B=-0.845, E=-0.873.
So the equation is  I = A (D - B)^E  -- the table's B is the shift and its E the
exponent. Table 2 states the curves are valid for durations of 1 to 72 hours.
"""
import os, difflib, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "benchmark_iresh2024.csv")

# Table 4: region -> {T: (A, B, E)}
REG = {
 1: {2:(108.108,-0.845,-0.873), 5:(129.049,-0.812,-0.816), 10:(144.852,-0.775,-0.787),
     25:(166.192,-0.689,-0.752), 50:(181.826,-0.584,-0.710), 100:(195.650,-0.435,-0.693),
     200:(206.101,-0.239,-0.656)},
 2: {2:(54.072,-0.185,-0.769), 5:(75.002,-0.166,-0.763), 10:(88.612,-0.171,-0.748),
     25:(107.222,-0.211,-0.725), 50:(124.003,-0.279,-0.710), 100:(145.925,-0.378,-0.701),
     200:(175.024,-0.441,-0.698)},
 3: {2:(78.439,-0.417,-0.898), 5:(102.213,-0.426,-0.890), 10:(120.799,-0.431,-0.886),
     25:(149.366,-0.437,-0.882), 50:(175.373,-0.440,-0.880), 100:(206.300,-0.444,-0.878),
     200:(243.272,-0.447,-0.877)},
 4: {2:(70.501,-0.313,-0.900), 5:(86.076,-0.352,-0.859), 10:(100.563,-0.458,-0.848),
     25:(123.397,-0.615,-0.843), 50:(143.191,-0.723,-0.844), 100:(164.702,-0.813,-0.846),
     200:(187.422,-0.880,-0.849)},
 5: {2:(47.611,-0.092,-0.784), 5:(64.598,-0.144,-0.783), 10:(78.226,-0.172,-0.782),
     25:(99.643,-0.201,-0.782), 50:(119.551,-0.220,-0.782), 100:(143.649,-0.236,-0.782),
     200:(172.969,-0.251,-0.781)},
 6: {2:(54.567,-0.166,-0.785), 5:(66.349,-0.133,-0.710), 10:(76.360,-0.175,-0.676),
     25:(80.224,-0.127,-0.614), 50:(79.121,-0.055,-0.566), 100:(77.276,-0.014,-0.522),
     200:(75.814,0.065,-0.486)},
 7: {2:(48.308,-0.029,-0.716), 5:(72.068,-0.186,-0.684), 10:(88.361,-0.259,-0.677),
     25:(109.416,-0.331,-0.675), 50:(125.316,-0.372,-0.674), 100:(141.301,-0.407,-0.675),
     200:(157.410,-0.437,-0.677)},
 8: {2:(54.861,-0.194,-0.713), 5:(70.719,-0.393,-0.684), 10:(81.597,-0.527,-0.677),
     25:(95.395,-0.688,-0.675), 50:(105.540,-0.800,-0.674), 100:(115.456,-0.905,-0.675),
     200:(125.134,-1.002,-0.677)},
 9: {2:(66.758,-0.704,-0.782), 5:(52.408,0.267,-0.684), 10:(50.123,0.546,-0.536),
     25:(49.404,0.736,-0.479), 50:(49.476,0.818,-0.447), 100:(49.756,0.873,-0.420),
     200:(50.127,0.910,-0.397)},
 10:{2:(68.509,-0.229,-0.814), 5:(65.966,0.103,-0.733), 10:(66.631,0.230,-0.698),
     25:(68.667,0.345,-0.665), 50:(70.777,0.410,-0.646), 100:(73.275,0.463,-0.629),
     200:(76.113,0.507,-0.614)},
 11:{2:(47.611,-0.0918,-0.7838), 5:(64.598,-0.1440,-0.7829), 10:(78.226,-0.1716,-0.7824),
     25:(99.643,-0.2012,-0.7820), 50:(119.551,-0.2200,-0.7818), 100:(143.649,-0.2364,-0.7816),
     200:(172.959,-0.2506,-0.7814)},
}
# Table 5: station -> region
STATION_REGION = {"Siyambalanduwa": 4, "Monaragala": 6, "Ampara": 7,
                  "Batticaloa": 8, "Anuradhapura": 9, "Vavuniya": 10}
MANUAL = {"ampara": "SL-0010"}
DUR = [1, 3, 6, 12, 24, 48, 72]
RET = [2, 5, 10, 25, 50, 100]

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

def sid_for(name):
    n = norm(name)
    if n in MANUAL:
        return MANUAL[n]
    if n in cand:
        return cand[n]
    near = difflib.get_close_matches(n, keys, n=1, cutoff=0.85)
    return cand[near[0]] if near else None

ddf = pd.read_parquet(DDF).set_index(["station_id", "duration_h", "return_period"]).depth_mm

rows = []
for name, reg in STATION_REGION.items():
    sid = sid_for(name)
    if sid is None:
        print(f"  {name}: no gauge in network")
        continue
    for D in DUR:
        for T in RET:
            A, B, E = REG[reg][T]
            if D - B <= 0:
                continue                     # the shift is undefined below D = B
            intensity = A * (D - B) ** E
            paper = intensity * D
            ours = ddf.get((sid, D, T), np.nan)
            if np.isfinite(ours):
                rows.append(dict(station=name, station_id=sid, region=reg, duration_h=D,
                                 return_period=T, paper_mm=round(paper, 1),
                                 ours_mm=round(float(ours), 1), ratio=float(ours) / paper))

r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(f"\nwritten: {OUT} ({len(r)} comparisons, {r.station.nunique()} stations)")
print("\nratio by duration:")
print(r.groupby("duration_h").ratio.agg(n="size", median="median",
                                        p10=lambda x: x.quantile(.1),
                                        p90=lambda x: x.quantile(.9)).round(2).to_string())
print("\nby station (median ratio):")
print(r.groupby("station").ratio.median().round(2).sort_values().to_string())
print(f"\noverall median ratio {r.ratio.median():.2f} | p10 {r.ratio.quantile(.1):.2f} | "
      f"p90 {r.ratio.quantile(.9):.2f}")
