"""Full benchmark against the IESL IDF equations (Table 5).

The paper gives Y = a * X^-b, intensity in mm/h against storm duration X in hours,
for 19 stations and return periods 2-200 years. Coefficients are transcribed from
Table 5 of the paper (the text layer of the multi-column blocks is scrambled, so the
table image is the source of record).

Durations up to 24 h are the paper's working range; 48-120 h are reported separately
because evaluating the equations there is extrapolation.
"""
import os, re, difflib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "data", "04_derived", "benchmark_iesl_full.csv")

A = {
 "Anuradhapura": {2:(48.056,-0.767), 5:(61.443,-0.764), 10:(70.304,-0.762), 25:(81.500,-0.760), 50:(89.805,-0.759), 100:(98.048,-0.759), 200:(106.26,-0.758)},
 "Badulla":      {2:(38.365,-0.727), 5:(45.870,-0.695), 10:(50.908,-0.681), 25:(57.315,-0.668), 50:(62.088,-0.661), 100:(66.838,-0.655), 200:(71.578,-0.649)},
 "Bandarawela":  {2:(36.612,-0.742), 5:(47.900,-0.732), 10:(55.346,-0.727), 25:(64.734,-0.723), 50:(71.691,-0.720), 100:(78.590,-0.718), 200:(85.461,-0.716)},
 "Batticaloa":   {2:(41.835,-0.644), 5:(53.651,-0.627), 10:(61.454,-0.620), 25:(71.299,-0.613), 50:(78.597,-0.609), 100:(85.838,-0.605), 200:(93.049,-0.603)},
 "Colombo":      {2:(59.526,-0.727), 5:(78.086,-0.706), 10:(90.356,-0.698), 25:(105.85,-0.690), 50:(117.34,-0.686), 100:(128.74,-0.682), 200:(140.09,-0.679)},
 "Galle":        {2:(56.142,-0.733), 5:(74.318,-0.724), 10:(86.327,-0.721), 25:(101.49,-0.717), 50:(112.73,-0.715), 100:(123.88,-0.714), 200:(134.99,-0.712)},
 "Hambantota":   {2:(43.870,-0.769), 5:(59.774,-0.767), 10:(70.297,-0.765), 25:(83.590,-0.764), 50:(93.449,-0.764), 100:(103.240,-0.763), 200:(112.98,-0.763)},
 "Jaffna":       {2:(31.828,-0.590), 5:(44.503,-0.577), 10:(52.889,-0.573), 25:(63.481,-0.569), 50:(71.336,-0.567), 100:(79.133,-0.565), 200:(86.901,-0.564)},
 "Katugastota":  {2:(41.983,-0.734), 5:(56.200,-0.728), 10:(65.603,-0.726), 25:(77.478,-0.724), 50:(86.285,-0.723), 100:(95.026,-0.722), 200:(103.73,-0.721)},
 "Katunayake":   {2:(52.483,-0.701), 5:(70.297,-0.693), 10:(82.083,-0.690), 25:(96.967,-0.687), 50:(108.01,-0.685), 100:(118.96,-0.683), 200:(129.88,-0.682)},
 "Kurunegala":   {2:(64.454,-0.784), 5:(82.332,-0.772), 10:(94.173,-0.767), 25:(109.14,-0.762), 50:(120.24,-0.759), 100:(131.26,-0.757), 200:(142.24,-0.755)},
 "Mannar":       {2:(40.010,-0.705), 5:(52.415,-0.676), 10:(60.683,-0.665), 25:(71.158,-0.655), 50:(78.942,-0.650), 100:(86.675,-0.646), 200:(94.385,-0.642)},
 "Monaragala":   {2:(56.468,-0.759), 5:(67.215,-0.730), 10:(74.145,-0.716), 25:(82.759,-0.702), 50:(89.072,-0.693), 100:(95.287,-0.685), 200:(101.44,-0.679)},
 "Nuwara Eliya": {2:(25.272,-0.595), 5:(34.975,-0.593), 10:(41.394,-0.592), 25:(49.501,-0.591), 50:(55.514,-0.591), 100:(61.482,-0.590), 200:(67.428,-0.590)},
 "Polonnaruwa":  {2:(43.657,-0.643), 5:(63.186,-0.625), 10:(76.042,-0.618), 25:(92.249,-0.612), 50:(104.26,-0.609), 100:(116.17,-0.606), 200:(128.03,-0.604)},
 "Puttalam":     {2:(47.930,-0.784), 5:(64.910,-0.764), 10:(76.184,-0.756), 25:(90.445,-0.750), 50:(101.03,-0.746), 100:(111.54,-0.743), 200:(122.02,-0.741)},
 "Rathnapura":   {2:(55.587,-0.684), 5:(78.873,-0.687), 10:(94.255,-0.688), 25:(113.67,-0.689), 50:(128.06,-0.690), 100:(142.35,-0.690), 200:(156.57,-0.691)},
 "Trincomalee":  {2:(41.620,-0.654), 5:(57.457,-0.654), 10:(67.909,-0.655), 25:(81.095,-0.655), 50:(90.868,-0.655), 100:(100.56,-0.655), 200:(110.22,-0.655)},
 "Vavuniya":     {2:(48.396,-0.716), 5:(63.834,-0.690), 10:(74.025,-0.679), 25:(86.884,-0.669), 50:(96.415,-0.664), 100:(105.87,-0.659), 200:(115.29,-0.656)},
}
MANUAL = {"bandarawela": "SL-0027"}   # "Bandarawela Irrigation", 12 complete years
DUR = [1, 2, 3, 6, 12, 24]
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
        return MANUAL[n], "manual"
    if n in cand:
        return cand[n], "exact"
    near = difflib.get_close_matches(n, keys, n=1, cutoff=0.85)
    return (cand[near[0]], "fuzzy") if near else (None, "missing")

ddf = pd.read_parquet(DDF).set_index(["station_id", "duration_h", "return_period"]).depth_mm

rows, unmatched = [], []
for name, eqs in A.items():
    sid, how = sid_for(name)
    if sid is None:
        unmatched.append((name, how)); continue
    if how != "exact":
        print(f"  {name} -> {sid} ({how})")
    for X in DUR:
        for T in RET:
            if T not in eqs:
                continue
            a, b = eqs[T]
            paper = a * X ** b * X          # intensity -> depth
            ours = ddf.get((sid, X, T), np.nan)
            if np.isfinite(ours):
                rows.append(dict(station=name, station_id=sid, duration_h=X, return_period=T,
                                 paper_mm=paper, ours_mm=float(ours), ratio=float(ours) / paper))

r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(f"\nwritten: {OUT} ({len(r)} comparisons, {r.station.nunique()} stations)")
if unmatched:
    print("unmatched stations:", unmatched)

print("\nratio by duration (all return periods):")
print(r.groupby("duration_h").ratio.agg(n="size", median="median",
                                        p10=lambda x: x.quantile(.1),
                                        p90=lambda x: x.quantile(.9)).round(2).to_string())
print("\nby return period:")
print(r.groupby("return_period").ratio.median().round(2).to_string())
print("\nby station (median ratio):")
print(r.groupby("station").ratio.median().round(2).sort_values().to_string())
print(f"\noverall median ratio {r.ratio.median():.2f} | "
      f"p10 {r.ratio.quantile(.1):.2f} | p90 {r.ratio.quantile(.9):.2f}")
