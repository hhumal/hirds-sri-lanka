"""Build a self-contained interactive map of station design depths.

Writes data/07_products/map.html with the station table embedded, so it opens in a
browser without a server. Markers are coloured by 100-year 24-hour depth; clicking
one shows the full depth table and the uncertainty band.
"""
import os, json
import geopandas as gpd
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDF = os.path.join(ROOT, "data", "04_derived", "idf_regional_ddf.parquet")
UNC = os.path.join(ROOT, "data", "04_derived", "idf_uncertainty.csv")
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
BOUND = os.path.join(ROOT, "GIS_Data", "admin_boundaries", "lka_admin2.shp")
OUT = os.path.join(ROOT, "data", "07_products")
os.makedirs(OUT, exist_ok=True)

DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120]
RET = [2, 5, 10, 20, 25, 50, 100, 250]

ddf = pd.read_parquet(DDF)
unc = pd.read_csv(UNC).set_index(["station_id", "duration_h", "return_period"])
st = pd.read_csv(ST)[["station_id", "station_name", "longitude", "latitude",
                      "elevation_dem_m", "complete_years", "suitability"]]

features = []
for _, s in st.iterrows():
    sid = s.station_id
    d = ddf[ddf.station_id == sid]
    if d.empty:
        continue
    table = {}
    for dur in DUR:
        row = []
        for T in RET:
            q = d[(d.duration_h == dur) & (d.return_period == T)]
            if q.empty:
                row.append(None); continue
            v = float(q.depth_mm.iloc[0])
            try:
                u = unc.loc[(sid, dur, T)]
                row.append([round(v, 1), round(v * float(u.r_lower), 0), round(v * float(u.r_upper), 0)])
            except KeyError:
                row.append([round(v, 1), None, None])
        table[str(dur)] = row
    q100 = d[(d.duration_h == 24) & (d.return_period == 100)]
    features.append(dict(
        type="Feature",
        geometry=dict(type="Point", coordinates=[float(s.longitude), float(s.latitude)]),
        properties=dict(name=s.station_name, id=sid, elev=float(s.elevation_dem_m) if pd.notna(s.elevation_dem_m) else None,
                        years=int(s.complete_years) if pd.notna(s.complete_years) else None,
                        suitability=s.suitability,
                        d24=float(q100.depth_mm.iloc[0]) if len(q100) else None,
                        table=table)))

geo = dict(type="FeatureCollection", features=features)

# basemap drawn from the district boundaries: no external tile server, so nothing to
# block, and the geometry is the same layer the analysis uses
bm = gpd.read_file(BOUND)[["adm2_pcode", "geometry"]].to_crs(4326)
bm["geometry"] = bm.geometry.simplify(0.004, preserve_topology=True)
basemap = json.loads(bm.to_json())
geo_path = os.path.join(OUT, "stations_idf.geojson")
with open(geo_path, "w", encoding="utf-8") as f:
    json.dump(geo, f)

html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Sri Lanka design rainfall</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 body{margin:0;font-family:system-ui,sans-serif;background:#eaf2f7}
 #map{height:100vh}
 .legend{background:#fff;padding:8px 10px;border-radius:4px;font-size:12px;line-height:1.5}
 .sw{display:inline-block;width:12px;height:12px;margin-right:6px;border-radius:50%}
 table{border-collapse:collapse;font-size:11px}
 td,th{border:1px solid #ccc;padding:2px 4px;text-align:right}
</style></head><body>
<div id="map"></div><script>
const data = __DATA__;
const DUR=[1,2,3,6,12,24,48,72,96,120], RET=[2,5,10,20,25,50,100,250];
const map = L.map('map').setView([7.6,80.7],7.5);
L.geoJSON(__BASEMAP__, {style:{color:'#8899a6', weight:0.6, fillColor:'#f7f7f4', fillOpacity:1}}).addTo(map);
function colour(v){ return v==null?'#999': v<150?'#fde0c5': v<200?'#fbb87e':
 v<250?'#f47a3c': v<320?'#d63b1f':'#8c1a0a'; }
function popup(p){
  let h = `<b>${p.name}</b><br>${p.id} · ${p.elev?Math.round(p.elev):'-'} m · ${p.years??'-'} yrs · ${p.suitability}<br>
  <table><tr><th>h</th>${RET.map(t=>`<th>${t}</th>`).join('')}</tr>`;
  for(const d of DUR){
    const row = p.table[d]; if(!row) continue;
    h += `<tr><td>${d}</td>${row.map(c=>`<td>${c?c[0]:'-'}</td>`).join('')}</tr>`;
  }
  return h+'</table><div style="font-size:10px">100-yr depth (mm); band on the map layer</div>';
}
const ly = L.geoJSON(data, {pointToLayer:(f,latlng)=>L.circleMarker(latlng,{
  radius:5, weight:0.6, color:'#444', fillColor:colour(f.properties.d24), fillOpacity:0.85}),
  onEachFeature:(f,l)=>l.bindPopup(popup(f.properties))}).addTo(map);
const legend = L.control({position:'bottomright'});
legend.onAdd = ()=>{ const d=L.DomUtil.create('div','legend');
 d.innerHTML='<b>100-yr 24-h depth (mm)</b><br>'+
 ['#fde0c5|&lt;150','#fbb87e|150-200','#f47a3c|200-250','#d63b1f|250-320','#8c1a0a|&gt;320']
 .map(s=>{const[a,b]=s.split('|');return `<span class="sw" style="background:${a}"></span>${b}`}).join('<br>');
 return d;};
legend.addTo(map);
</script></body></html>
"""
html = html.replace("__BASEMAP__", json.dumps(basemap)).replace("__DATA__", json.dumps(geo))
path = os.path.join(OUT, "map.html")
with open(path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"written: {geo_path} ({len(features)} stations)")
print(f"written: {path} ({os.path.getsize(path)/1e3:.0f} kB)")
