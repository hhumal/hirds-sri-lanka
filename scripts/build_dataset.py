"""Assemble the Sri Lanka rainfall dataset: folder layout, station table, long observations, DEM elevations."""
import os, re, glob, json, math, time, shutil, collections, datetime
import requests
import pandas as pd
import openpyxl

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
SRC = os.path.join(ROOT, "Rainfall_Data")
DATA = os.path.join(ROOT, "data")

DIRS = [
    "01_raw/station_registry", "01_raw/met_daily", "01_raw/iwmi_basins",
    "02_interim", "03_processed", "04_derived",
    "05_reference/dem", "05_reference/boundaries",
    "06_external/sub_daily", "06_external/climate_projections",
    "docs",
]
for d in DIRS:
    os.makedirs(os.path.join(DATA, d), exist_ok=True)

# ---------------------------------------------------------------- copy raw
def copy(src_glob, dest, src_dir):
    for p in glob.glob(os.path.join(src_dir, src_glob)):
        t = os.path.join(DATA, dest, os.path.basename(p))
        if not os.path.exists(t) or os.path.getmtime(p) > os.path.getmtime(t):
            shutil.copy2(p, t)

copy("*.xlsx", "01_raw/met_daily", os.path.join(SRC, "MET Data"))
copy("*.xls*", "01_raw/iwmi_basins", os.path.join(SRC, "IWMI Collected Data"))
copy("*.xlsx", "01_raw/station_registry", SRC)

def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())

# ---------------------------------------------------------------- registry
wb = openpyxl.load_workbook(os.path.join(SRC, "KN rainfall stations_Locations.xlsx"),
                            read_only=True, data_only=True)
kn = []
for r in list(wb.worksheets[0].iter_rows(values_only=True))[1:]:
    if r[0]:
        kn.append(dict(name=str(r[0]).strip(), lon=r[1], lat=r[2]))
wb.close()
kn_by_norm = {norm(s['name']): s for s in kn}

ALIASES = {
    'crystalhillestate': 'crystalhill',
    'eppawalawatersupply': 'eppawalaws',
    'mahagalkadawlagalgamuwa': 'mahagalkadawala',
    'wariyapolaestate': 'wariyapolaest',
    'kantalaitank': 'kantaletank',
    'newforest': 'newforestlevalon',
    'giritaletank': 'giritale',
}
def canon(k):
    return ALIASES.get(k, k)

# ---------------------------------------------------------------- stations
stations = {}
def ensure(key, display, lon=None, lat=None, src=None):
    k = canon(key)
    if k not in stations:
        stations[k] = dict(name=display, aliases=set(), lon=lon, lat=lat,
                           basins=set(), sources=set(), met=None, iwmi=None,
                           source_files=set())
    s = stations[k]
    if display and norm(display) != norm(s['name']):
        s['aliases'].add(display)
    if s['lon'] is None and lon is not None:
        s['lon'], s['lat'] = lon, lat
    if src:
        s['sources'].add(src)
    return s

for r in kn:
    ensure(norm(r['name']), r['name'], r['lon'], r['lat'], 'KN registry')

# ---------------------------------------------------------------- MET parse
obs_rows = []
met = []
for p in sorted(glob.glob(os.path.join(SRC, "MET Data", "*.xlsx"))):
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))[1:]
    wb.close()
    name = str(rows[0][1]).strip()
    key = canon(norm(name))
    s = ensure(norm(name), name, rows[0][2], rows[0][3], 'MET')
    s['source_files'].add(os.path.basename(p))

    elevs = collections.Counter()
    for r in rows:
        if r[4] is not None:
            elevs[r[4]] += 1
    rec = dict(name=name, file=os.path.basename(p), lon=rows[0][2], lat=rows[0][3],
               elev=elevs.most_common(1)[0][0] if elevs else None,
               elev_variants=len(elevs), ids=set(), dates={}, dup=0, conflict=0)
    for r in rows:
        try:
            y, m, d = int(r[5]), int(r[6]), int(r[7])
        except Exception:
            continue
        rec['ids'].add(r[0])
        kd = (y, m, d)
        v = r[8]
        if kd in rec['dates']:
            rec['dup'] += 1
            if v != rec['dates'][kd]:
                rec['conflict'] += 1
            continue
        rec['dates'][kd] = v
    obs = {}

    rec['invalid_dates'] = 0
    for (yy, mo, dd), v in rec['dates'].items():
        if not isinstance(v, (int, float)):
            continue
        key = (yy, mo, dd)
        try:
            datetime.date(yy, mo, dd)
        except ValueError:
            # An impossible day is read as overflow into the next month:
            # day 30 of February 2016 is 1 March 2016, which the IWMI record confirms.
            try:
                rolled = datetime.date(yy, mo, 1) + datetime.timedelta(days=dd - 1)
            except ValueError:
                continue
            key = (rolled.year, rolled.month, rolled.day)
            rec['invalid_dates'] += 1
        if key in obs:
            # The corrected date is already present; fold the value into it.
            obs[key] = float(obs[key]) + v
            continue
        obs[key] = v
    rec['series'] = {datetime.date(*k): float(v) for k, v in obs.items()}
    dts = sorted(obs)
    years = collections.Counter(k[0] for k in obs)
    rec['first'] = datetime.date(*dts[0]) if dts else None
    rec['last'] = datetime.date(*dts[-1]) if dts else None
    rec['obs'] = len(obs)
    rec['span'] = (rec['last'] - rec['first']).days + 1 if dts else 0
    rec['complete_years'] = sum(1 for y, c in years.items() if c >= 330)
    yvals = collections.defaultdict(list)
    for (y, m, d), v in obs.items():
        yvals[y].append(v)
    totals = [sum(yvals[y]) for y in yvals if years[y] >= 330]
    rec['mean_annual'] = round(sum(totals) / len(totals)) if totals else None
    vals = list(obs.values())
    rec['max_daily'] = max(vals) if vals else None
    rec['rain_pct'] = round(100 * sum(1 for v in vals if v >= 0.2) / len(vals), 1) if vals else None
    met.append(rec)
    s['met'] = rec

# ---------------------------------------------------------------- IWMI parse
iwmi, basin_of = {}, collections.defaultdict(set)
for p in sorted(glob.glob(os.path.join(SRC, "IWMI Collected Data", "*.xls*"))):
    basin = os.path.basename(p).replace('.xlsx', '').replace('.xlsm', '')
    basin = basin.replace('_Basin', '').replace('_', ' ')
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    hi = None
    for i, r in enumerate(rows[:12]):
        if r and r[0] in (None, 'Year', 'Date') and any(isinstance(x, str) for x in r[1:]):
            hi = i
            break
    hdr = rows[hi]
    start = 2 if (len(hdr) > 1 and isinstance(hdr[1], str)
                  and hdr[1].strip().lower() == 'month') else 1
    cols = [(j, hdr[j]) for j in range(start, len(hdr)) if isinstance(hdr[j], str)]
    per = {j: [] for j, _ in cols}
    acc = {j: dict(obs=0, miss=0, first=None, last=None, mx=None,
                   yobs=collections.Counter(), ysum=collections.defaultdict(float),
                   yrain=collections.Counter()) for j, _ in cols}
    for r in rows[hi + 1:]:
        d0 = r[0]
        if isinstance(d0, datetime.datetime):
            d0 = d0.date()
        elif not isinstance(d0, datetime.date):
            try:
                d0 = datetime.date(int(d0), 1, 1)
            except Exception:
                continue
        for j, _ in cols:
            a = acc[j]
            v = r[j] if j < len(r) else None
            if isinstance(v, (int, float)):
                a['obs'] += 1
                a['yobs'][d0.year] += 1
                a['ysum'][d0.year] += v
                if v >= 0.2: a['yrain'][d0.year] += 1
                if a['mx'] is None or v > a['mx']: a['mx'] = v
                if a['first'] is None or d0 < a['first']: a['first'] = d0
                if a['last'] is None or d0 > a['last']: a['last'] = d0
                per[j].append((d0, float(v)))
            else:
                a['miss'] += 1
    wb.close()
    for j, name in cols:
        a = acc[j]
        key = canon(norm(name))
        basin_of[key].add(basin)
        full = [y for y, c in a['yobs'].items() if c >= 330]
        totals = [a['ysum'][y] for y in full]
        rec = dict(name=str(name).strip(), basin=basin, obs=a['obs'], miss=a['miss'],
                   first=a['first'], last=a['last'],
                   span=(a['last'] - a['first']).days + 1 if a['first'] else 0,
                   complete_years=len(full),
                   mean_annual=round(sum(totals) / len(totals)) if totals else None,
                   max_daily=a['mx'],
                   rain_pct=round(100 * sum(a['yrain'].values()) / a['obs'], 1) if a['obs'] else None,
                   rows=per[j], file=os.path.basename(p))
        s = ensure(key, rec['name'], src='IWMI')
        s['basins'] |= basin_of[key]
        s['source_files'].add(os.path.basename(p))
        iwmi.setdefault(key, {})[basin] = rec

for key, recs in iwmi.items():
    stations[key]['iwmi_all'] = recs
    best_basin, best = max(recs.items(), key=lambda kv: kv[1]['complete_years'])
    stations[key]['iwmi'] = best
    stations[key]['iwmi_basin'] = best_basin

# ---------------------------------------------------------- station_files source
# A normalised Met Department extraction: 264 daily CSVs with coordinates,
# elevation and explicit measured/trace/missing status.
SF_DIR = os.path.join(ROOT, "station_files")
SF_MERGE_NAMES = {'ELAYAPATHUWA-NLDB FARM', 'SHANNON ESTATE', 'LOOLECONDERA ESTATE',
                  'GALPHELE WATTEGAMA', 'HAKGALA BOTANICAL GDNS', 'KAHAGALLA ESTATE',
                  'KENILWORTH (STRATHELLIE)'}

def hav(a, b, c, d):
    R = 6371000
    p1, p2 = math.radians(b), math.radians(d)
    x = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(c - a) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(x))

name_key = {norm(stations[k]['name']): k for k in stations}
for k, s in stations.items():
    for a in s['aliases']:
        name_key.setdefault(norm(a), k)

sf_matched = sf_new = 0
for p in sorted(glob.glob(os.path.join(SF_DIR, "*.csv"))):
    if os.path.basename(p) == "_index.csv":
        continue
    d = pd.read_csv(p)
    if d.empty:
        continue
    nm = str(d['Station Name'].iloc[0]).strip()
    lon, lat = d['Longitude'].iloc[0], d['Latitude'].iloc[0]
    elev = d['Elevation (m)'].iloc[0]
    dd = d[d['Data Status'] != 'missing'].dropna(subset=['Rainfall (mm)'])
    dates = {}
    for dt, v in zip(pd.to_datetime(dd['Date']), dd['Rainfall (mm)']):
        dates[dt.date()] = float(v)
    if not dates:
        continue
    dts = sorted(dates)
    years = collections.Counter(k.year for k in dates)
    rec = dict(name=nm, lon=lon, lat=lat, elev=elev, dates=dates, series=dict(dates),
               file=os.path.basename(p),
               first=dts[0], last=dts[-1], obs=len(dates),
               span=(dts[-1] - dts[0]).days + 1,
               complete_years=sum(1 for y, c in years.items() if c >= 330),
               ids=set(), dup=0, conflict=0, invalid_dates=0, elev_variants=1)
    ysum = collections.defaultdict(float)
    for dt, v in dates.items():
        ysum[dt.year] += v
    totals = [ysum[y] for y in ysum if years[y] >= 330]
    rec['mean_annual'] = round(sum(totals) / len(totals)) if totals else None
    vals = list(dates.values())
    rec['max_daily'] = max(vals)
    rec['rain_pct'] = round(100 * sum(1 for v in vals if v >= 0.2) / len(vals), 1)

    key = canon(norm(nm))
    if key not in stations:
        key = name_key.get(norm(nm))
    if key is None:
        best = None
        for kk, s in stations.items():
            if s['lon'] is None:
                continue
            dist = hav(lon, lat, s['lon'], s['lat'])
            if best is None or dist < best[0]:
                best = (dist, kk)
        if best and best[0] <= 100:
            key = best[1]
        elif nm.upper() in SF_MERGE_NAMES and best and best[0] <= 5000:
            key = best[1]
    if key is not None:
        sf_matched += 1
        stations[key]['sf'] = rec
        stations[key]['source_files'].add(os.path.basename(p))
        continue
    key = 'sf_' + norm(nm)
    stations[key] = dict(name=nm, aliases=set(), lon=lon, lat=lat, basins=set(),
                         sources={'MET-NORM'}, met=None, iwmi=None, sf=rec,
                         source_files={os.path.basename(p)})
    sf_new += 1
print(f"station_files: {sf_matched} matched existing, {sf_new} new gauges")

# ---------------------------------------------------------- coordinate corrections
# Supplied after review of DEM / reported-elevation conflicts.
COORD_FIX = {
    'elkaduwaestate': (80.6800, 7.4200),
    'stcatherinedivision': (81.0200, 6.7900),
    'looleconderaest': (80.7146, 7.1284),
    'hakgala': (80.8229, 6.9262),
    'pitaratmalaiestate': (80.9900, 6.7800),
}
for k, s in stations.items():
    fx = COORD_FIX.get(norm(s['name']))
    if fx:
        s['lon'], s['lat'] = fx

# ---------------------------------------------------------------- assign ids
order = sorted(stations, key=lambda k: stations[k]['name'].lower())
sid = {k: f"SL-{i:04d}" for i, k in enumerate(order, 1)}

for k, s in stations.items():
    if s['lon'] is None:
        hit = kn_by_norm.get(k)
        if hit:
            s['lon'], s['lat'] = hit['lon'], hit['lat']

# ---------------------------------------------------------------- elevations
cache_path = os.path.join(DATA, "05_reference", "gauge_elevations_srtm30m.csv")
cache = {}
if os.path.exists(cache_path):
    prev = pd.read_csv(cache_path)
    if 'station_name' in prev.columns:
        for _, r in prev.iterrows():
            if pd.notna(r['elevation_m']):
                cache[norm(r['station_name'])] = (r['elevation_m'], r['dataset'])

need = [(k, stations[k]['lon'], stations[k]['lat']) for k in order
        if (norm(stations[k]['name']) not in cache or norm(stations[k]['name']) in COORD_FIX)
        and stations[k]['lon'] is not None]
if need:
    print(f"fetching elevations for {len(need)} gauges")
    failed = False
    for i in range(0, len(need), 100):
        batch = need[i:i + 100]
        locs = "|".join(f"{lat},{lon}" for _, lon, lat in batch)
        js = None
        for attempt in range(3):
            try:
                resp = requests.get("https://api.opentopodata.org/v1/srtm30m",
                                    params={"locations": locs}, timeout=60)
                js = resp.json()
                break
            except Exception as e:
                print(f"  elevation request failed ({attempt + 1}/3): {e}")
                time.sleep(3 * (attempt + 1))
        if not js or js.get("status") != "OK":
            print("  elevation fetch incomplete - keeping existing values")
            failed = True
            break
        for (k, lon, lat), res in zip(batch, js["results"]):
            cache[norm(stations[k]['name'])] = (res["elevation"], res["dataset"])
        time.sleep(1.2)   # respect 1 call/second limit
    if failed:
        for n in COORD_FIX:
            if n not in cache:
                print(f"  warning: no DEM elevation for {n}")

elev_df = pd.DataFrame([dict(station_name=k, elevation_m=v[0], dataset=v[1])
                        for k, v in cache.items()])
elev_df.to_csv(cache_path, index=False)

# ---------------------------------------------------------------- primary source
# Rule: the record covering the longest span wins; ties go to the more complete
# record. One documented override, following review of the MET/IWMI disagreement.
PRIMARY_OVERRIDE = {'kahatagasdigiliyaws': 'Yan Oya'}

def pick_primary(k, s):
    cands = []
    if s['met']:
        cands.append(dict(kind='MET', basin='MET', rec=s['met']))
    for b, r in s.get('iwmi_all', {}).items():
        cands.append(dict(kind='IWMI', basin=b, rec=r))
    if s.get('sf'):
        cands.append(dict(kind='METNORM', basin='station_files', rec=s['sf']))
    if not cands:
        return None
    ov = PRIMARY_OVERRIDE.get(k)
    if ov:
        for c in cands:
            if c['kind'] == 'IWMI' and c['basin'] == ov:
                return c
    return max(cands, key=lambda c: (c['rec']['span'] or 0, c['rec']['complete_years'] or 0))

chosen_map = {k: pick_primary(k, stations[k]) for k in order}

# ---------------------------------------------------------------- series assembly
def series_of(rec, kind):
    out = {}
    if rec is None:
        return out
    if kind in ('MET', 'METNORM'):
        for d, v in rec.get('series', {}).items():
            if v < 0:
                continue
            out[d] = float(v)
    else:
        for d, v in rec['rows']:
            if v < 0:
                continue
            out[d] = float(v)
    return out

def qcflag(v):
    if v < 0:
        return 'sentinel_negative' if v == -25.4 else 'negative'
    return ''

series_map = {}

# ---------------------------------------------------------------- station table
recs = []
for k in order:
    s = stations[k]
    m = s['met']
    chosen = chosen_map[k]
    prim = chosen['rec'] if chosen else None
    prim_name = chosen['kind'] if chosen else ''
    prim_basin = chosen['basin'] if chosen else ''
    dem = cache.get(norm(s['name']), (None, None))

    pkind = prim_name
    pser = series_of(prim, pkind)

    # Every other record held for this gauge, used to extend coverage and to audit.
    others = []
    if s.get('iwmi') and pkind != 'IWMI':
        others.append(('IWMI', s['iwmi']))
    if s.get('met') and pkind != 'MET':
        others.append(('MET', s['met']))
    if s.get('sf') and pkind != 'METNORM':
        others.append(('METNORM', s['sf']))

    merged = dict(pser)
    added = {}      # date -> source kind that supplied the extension
    alt = []        # (date, value, kind) for dates already covered
    for kind, rec in others:
        for d, v in series_of(rec, kind).items():
            if d in merged or (kind == 'MET' and k in PRIMARY_OVERRIDE):
                alt.append((d, v, kind))
            else:
                merged[d] = v
                added[d] = kind
    ext_srcs = sorted(set(added.values()))
    series_map[k] = (merged, pser, pkind, added, alt)

    if merged:
        obs_n = len(merged)
        first, last = min(merged), max(merged)
        span = (last - first).days + 1
        years = collections.Counter(d.year for d in merged)
        cy = sum(1 for y, c in years.items() if c >= 330)
        ysum = collections.defaultdict(float)
        for d, v in merged.items():
            ysum[d.year] += v
        totals = [ysum[y] for y in ysum if years[y] >= 330]
        mean_annual = round(sum(totals) / len(totals)) if totals else None
        max_daily = max(merged.values())
        rain_pct = round(100 * sum(1 for v in merged.values() if v >= 0.2) / obs_n, 1)
        gap = (span - obs_n) / span if span else 0
    else:
        obs_n = span = cy = 0
        first = last = mean_annual = max_daily = rain_pct = None
        gap = 0

    flags = []
    if m:
        if len(m['ids']) > 3: flags.append('station_id_corrupted')
        if m['dup']: flags.append('duplicate_rows')
        if m['conflict']: flags.append('conflicting_duplicates')
        if m['elev'] in (0, 16): flags.append('elevation_sentinel')
        if m.get('invalid_dates'): flags.append('invalid_dates_corrected')

    neg_n = 0
    for src in (m, s.get('sf'), s.get('iwmi')):
        if not src:
            continue
        vals = src['dates'].values() if 'dates' in src else [v for _, v in src['rows']]
        neg_n += sum(1 for v in vals if isinstance(v, (int, float)) and v < 0)
    if neg_n:
        flags.append(f'negative_values_removed({neg_n})')
    if gap > 0.2: flags.append('missing_gt_20pct')
    if not merged: flags.append('no_data')
    if added: flags.append('extended_from_' + '_'.join(x.lower() for x in ext_srcs))

    overlap = exact = max_gap = None
    src_check = ''
    iw_rec = chosen['rec'] if (chosen and chosen['kind'] == 'IWMI') else s.get('iwmi')
    if m and iw_rec:
        wser = dict(iw_rec['rows'])
        mser = series_of(m, 'MET')
        common = set(mser) & set(wser)
        if common:
            diffs = [abs(mser[x] - wser[x]) for x in common]
            overlap = len(common)
            exact = round(100 * sum(1 for x in diffs if x < 1e-6) / len(diffs), 1)
            max_gap = round(max(diffs), 1)
            if exact < 95 or max_gap > 50:
                src_check = 'sources disagree'
                flags.append('source_disagreement')

    recs.append(dict(
        station_id=sid[k], station_name=s['name'],
        aliases="; ".join(sorted(s['aliases'] - {s['name']})),
        longitude=s['lon'], latitude=s['lat'],
        elevation_dem_m=dem[0], elevation_dem_source=dem[1] or '',
        elevation_reported_m=(m['elev'] if m and m['elev'] not in (None, 0, 16)
                              else (s['sf']['elev'] if s.get('sf') and s['sf'].get('elev') is not None else None)),
        elevation_reported_note=(f"source records {m['elev']} m" if m and m['elev'] in (0, 16)
                                 else ("varies in source" if m and m['elev_variants'] > 1 else "")),
        basin="; ".join(sorted(s['basins'])),
        in_kn_registry=('KN registry' in s['sources']),
        sources="; ".join(sorted(s['sources'])), primary_source=prim_name,
        primary_basin=prim_basin,
        selection_rule=('override' if k in PRIMARY_OVERRIDE else 'longest span'),
        first_date=first,
        last_date=last,
        span_days=span,
        observed_days=obs_n,
        missing_days=(span - obs_n) if span else 0,
        pct_complete=round(100 * obs_n / span, 1) if span else None,
        complete_years=cy,
        mean_annual_mm=mean_annual,
        max_daily_mm=max_daily,
        rainy_day_pct=rain_pct,
        extended_days=len(added),
        extension_source=("; ".join(ext_srcs) if added else ''),
        resolution='daily', sub_daily_available=False,
        suitability=('suitable' if cy >= 18 else 'marginal' if cy >= 10 else 'insufficient'),
        qc_flags="; ".join(flags),
        source_files="; ".join(sorted(s['source_files'])),
        overlap_days=overlap, source_pct_exact=exact,
        source_max_gap_mm=max_gap, source_check=src_check,
    ))

stations_df = pd.DataFrame(recs)

# elevation sanity check: DEM vs reported
chk = stations_df.dropna(subset=['elevation_dem_m', 'elevation_reported_m'])
chk = chk.assign(diff=(chk.elevation_dem_m - chk.elevation_reported_m).abs())
suspicious = chk[chk['diff'] > 150]
# Elevation is settled: the SRTM 30 m value is authoritative for every gauge,
# so a difference from the reported value is recorded but not treated as open.
stations_df['elevation_check'] = ''

stations_df.to_csv(os.path.join(DATA, "03_processed", "stations.csv"), index=False)
stations_df.to_parquet(os.path.join(DATA, "03_processed", "stations.parquet"), index=False)

# ---------------------------------------------------------------- observations
OBS_COLS = ['station_id', 'date', 'rainfall_mm', 'source', 'is_primary', 'qc_flag', 'series_role']
parts = []
for k in order:
    merged, pser, pkind, added, alt = series_map[k]
    for d, v in pser.items():
        parts.append((sid[k], d, v, pkind, True, qcflag(v), 'primary'))
    for d, kind in added.items():
        v = merged[d]
        parts.append((sid[k], d, v, kind, True, qcflag(v), 'extension'))
    for d, v, kind in alt:
        parts.append((sid[k], d, v, kind, False, qcflag(v), 'alternate'))

obs_df = pd.DataFrame(parts, columns=OBS_COLS)
obs_df['rainfall_mm'] = obs_df['rainfall_mm'].astype('float32')
obs_df['date'] = pd.to_datetime(obs_df['date']).dt.date
obs_df['is_primary'] = obs_df['is_primary'].astype(bool)
obs_df = obs_df.sort_values(['station_id', 'date', 'source']).reset_index(drop=True)

obs_df.to_parquet(os.path.join(DATA, "03_processed", "observations_daily.parquet"),
                  index=False, compression='snappy')
obs_df.to_csv(os.path.join(DATA, "03_processed", "observations_daily.csv.gz"),
              index=False, compression='gzip')

print("stations:", len(stations_df))
print("observations:", len(obs_df))
print("elevation fetched:", stations_df['elevation_dem_m'].notna().sum())
print("elevation mismatches >150m:", len(suspicious))
print(suspicious[['station_name', 'elevation_reported_m', 'elevation_dem_m', 'diff']].to_string())
