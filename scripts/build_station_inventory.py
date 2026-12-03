"""Build the consolidated Sri Lanka rainfall station inventory workbook."""
import os, re, glob, math, collections, datetime
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
DATA = os.path.join(ROOT, "Rainfall_Data")
OUT = os.path.join(ROOT, "Sri_Lanka_Rainfall_Station_Inventory.xlsx")

def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())

# ------------------------------------------------------------------ registry
wb = openpyxl.load_workbook(os.path.join(DATA, "KN rainfall stations_Locations.xlsx"),
                            read_only=True, data_only=True)
kn = []
for r in list(wb.worksheets[0].iter_rows(values_only=True))[1:]:
    if r[0]:
        kn.append(dict(name=str(r[0]).strip(), lon=r[1], lat=r[2]))
wb.close()
kn_by_norm = {norm(s['name']): s for s in kn}

# ------------------------------------------------------------------ MET data
met, met_issues = [], collections.Counter()
for p in sorted(glob.glob(os.path.join(DATA, "MET Data", "*.xlsx"))):
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))[1:]
    wb.close()
    rec = dict(name=str(rows[0][1]).strip(), file=os.path.basename(p),
               lon=rows[0][2], lat=rows[0][3], elev=rows[0][4],
               ids=set(), dates={}, dup=0, conflict=0)
    elevs = collections.Counter()
    for r in rows:
        if r[4] is not None:
            elevs[r[4]] += 1
    rec['elev'] = elevs.most_common(1)[0][0] if elevs else None
    rec['elev_variants'] = len(elevs)
    for r in rows:
        try:
            y, m, d = int(r[5]), int(r[6]), int(r[7])
        except Exception:
            continue
        rec['ids'].add(r[0])
        key = (y, m, d)
        v = r[8]
        if key in rec['dates']:
            rec['dup'] += 1
            if v != rec['dates'][key]:
                rec['conflict'] += 1
            continue
        rec['dates'][key] = v
    obs = {k: v for k, v in rec['dates'].items() if isinstance(v, (int, float))}
    vals = list(obs.values())
    years = collections.Counter(k[0] for k in obs)
    dts = sorted(obs)
    rec['neg'] = sum(1 for v in vals if v < 0)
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
    rec['max_daily'] = max(vals) if vals else None
    rec['rain_pct'] = round(100 * sum(1 for v in vals if v >= 0.2) / len(vals), 1) if vals else None
    met.append(rec)
    if rec['dup']: met_issues['Duplicate date rows'] += 1
    if rec['conflict']: met_issues['Conflicting duplicate dates'] += 1
    if rec['neg']: met_issues['Negative values'] += 1
    if len(rec['ids']) > 3: met_issues['Station ID column corrupted'] += 1
    if rec['elev'] in (0, 16): met_issues['Elevation recorded as sentinel (0 or 16)'] += 1

# ------------------------------------------------------------------ IWMI data
iwmi, basin_of = {}, collections.defaultdict(set)
BASIN_LABEL = {'Kala Oya': 'Kala Oya', 'Mahaweli Ganga': 'Mahaweli Ganga',
               'Malwathu Oya': 'Malwathu Oya', 'Yan Oya': 'Yan Oya'}
for p in sorted(glob.glob(os.path.join(DATA, "IWMI Collected Data", "*.xls*"))):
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
            else:
                a['miss'] += 1
    wb.close()
    for j, name in cols:
        a = acc[j]
        key = norm(name)
        basin_of[key].add(basin)
        full = [y for y, c in a['yobs'].items() if c >= 330]
        totals = [a['ysum'][y] for y in full]
        rec = dict(name=str(name).strip(), basin=basin, obs=a['obs'], miss=a['miss'],
                   first=a['first'], last=a['last'],
                   span=(a['last'] - a['first']).days + 1 if a['first'] else 0,
                   complete_years=len(full),
                   mean_annual=round(sum(totals) / len(totals)) if totals else None,
                   max_daily=a['mx'],
                   rain_pct=round(100 * sum(a['yrain'].values()) / a['obs'], 1) if a['obs'] else None)
        prev = iwmi.get(key)
        if prev is None or rec['complete_years'] > prev['complete_years']:
            iwmi[key] = rec

# ------------------------------------------------------------------ merge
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

stations = {}
def ensure(key, display, lon=None, lat=None):
    k = canon(key)
    if k not in stations:
        stations[k] = dict(name=display, aliases=set(), lon=lon, lat=lat,
                           basins=set(), sources=set(), met=None, iwmi=None)
    s = stations[k]
    if display and norm(display) != norm(s['name']):
        s['aliases'].add(display)
    if s['lon'] is None and lon is not None:
        s['lon'], s['lat'] = lon, lat
    return s

for r in kn:
    ensure(norm(r['name']), r['name'], r['lon'], r['lat'])['sources'].add('KN registry')
for r in met:
    ensure(norm(r['name']), r['name'], r['lon'], r['lat'])['sources'].add('MET')
    ensure(norm(r['name']), r['name'])['met'] = r
for k, r in iwmi.items():
    s = ensure(k, r['name'])
    s['sources'].add('IWMI')
    s['iwmi'] = r
    s['basins'] |= basin_of[k]

for k, s in stations.items():
    if s['lon'] is None:
        hit = kn_by_norm.get(k)
        if hit:
            s['lon'], s['lat'] = hit['lon'], hit['lat']

# co-located (<250 m) detection
pts = [(k, s['lon'], s['lat']) for k, s in stations.items() if s['lon'] is not None]
def hav(a, b, c, d):
    R = 6371000
    p1, p2 = math.radians(b), math.radians(d)
    x = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(c - a) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(x))
co = collections.defaultdict(set)
for i in range(len(pts)):
    for j in range(i + 1, len(pts)):
        if hav(pts[i][1], pts[i][2], pts[j][1], pts[j][2]) <= 250:
            co[pts[i][0]].add(stations[pts[j][0]]['name'])
            co[pts[j][0]].add(stations[pts[i][0]]['name'])

# ------------------------------------------------------------------ rows
rows = []
for k, s in stations.items():
    m, w = s['met'], s['iwmi']
    if m and (not w or (m['complete_years'] or 0) >= (w['complete_years'] or 0)):
        prim = ('MET', m)
    elif w:
        prim = ('IWMI', w)
    else:
        prim = (None, None)

    elev, elev_note = None, ''
    if m and m['elev'] not in (None, 0, 16):
        elev = m['elev']
        if m['elev_variants'] > 1:
            elev_note = f"Most common of {m['elev_variants']} values in source"
    elif m:
        elev_note = f"Unreliable (source records {m['elev']} m)"
    else:
        elev_note = "Not available - derive from DEM"

    p = prim[1]
    flags = []
    if m:
        if len(m['ids']) > 3: flags.append("Station ID column corrupted")
        if m['dup']: flags.append(f"{m['dup']} duplicate date rows")
        if m['conflict']: flags.append(f"{m['conflict']} conflicting duplicates")
        if m['neg']: flags.append(f"{m['neg']} negative values")
        if m['elev'] in (0, 16): flags.append("Elevation sentinel")
    if p and p['span']:
        gap = (p['span'] - p['obs']) / p['span']
        if gap > 0.2:
            flags.append(f"{round(100 * gap)}% missing within record span")
    if co.get(k):
        flags.append("Co-located with " + ", ".join(sorted(co[k])))

    cy = (p['complete_years'] or 0) if p else 0
    rows.append(dict(
        name=s['name'],
        aliases="; ".join(sorted(s['aliases'] - {s['name']})),
        lon=s['lon'], lat=s['lat'], elev=elev, elev_note=elev_note,
        basin="; ".join(sorted(s['basins'])),
        primary=prim[0] or "",
        sources="; ".join(sorted(s['sources'])),
        first=p['first'].year if p and p['first'] else None,
        last=p['last'].year if p and p['last'] else None,
        span=round(p['span'] / 365.25, 1) if p and p['span'] else None,
        obs=p['obs'] if p else 0,
        miss=(p['span'] - p['obs']) if p and p['span'] else 0,
        pct=round(100 * p['obs'] / p['span'], 1) if p and p['span'] else None,
        cy=cy,
        mean_annual=p['mean_annual'] if p else None,
        max_daily=p['max_daily'] if p else None,
        rain_pct=p['rain_pct'] if p else None,
        flags="; ".join(flags) if flags else "None recorded",
        suitability=("Suitable (>=18 yrs)" if cy >= 18 else
                     "Marginal (10-17 yrs)" if cy >= 10 else
                     "Insufficient (<10 yrs)"),
    ))

rows.sort(key=lambda r: r['name'].lower())

# overlay DEM elevations from the processed dataset
_proc = os.path.join(ROOT, "data", "03_processed", "stations.csv")
if os.path.exists(_proc):
    import csv
    dem = {}
    with open(_proc, newline='', encoding='utf-8') as f:
        for rec in csv.DictReader(f):
            dem[rec['station_name']] = rec
    for r in rows:
        d = dem.get(r['name'])
        if not d:
            continue
        if d['elevation_dem_m']:
            r['elev'] = float(d['elevation_dem_m'])
            note = 'SRTM 30 m'
            if d['elevation_check']:
                note += ' - differs from reported by >150 m'
            elif d['elevation_reported_m']:
                note += f" (reported {float(d['elevation_reported_m']):.0f} m)"
            r['elev_note'] = note
        if d['primary_source']:
            r['primary'] = d['primary_source'] + (
                f" ({d['primary_basin']})" if d['primary_source'] == 'IWMI' and d['primary_basin'] else '')
        if d['first_date']: r['first'] = int(str(d['first_date'])[:4])
        if d['last_date']: r['last'] = int(str(d['last_date'])[:4])
        if d['span_days']: r['span'] = round(float(d['span_days']) / 365.25, 1)
        if d['observed_days']: r['obs'] = int(float(d['observed_days']))
        if d['missing_days']: r['miss'] = int(float(d['missing_days']))
        if d['pct_complete']: r['pct'] = float(d['pct_complete'])
        if d['complete_years']: r['cy'] = int(float(d['complete_years']))
        if d['mean_annual_mm']: r['mean_annual'] = float(d['mean_annual_mm'])
        if d['max_daily_mm']: r['max_daily'] = float(d['max_daily_mm'])
        if d['rainy_day_pct']: r['rain_pct'] = float(d['rainy_day_pct'])
        r['suitability'] = {'suitable': 'Suitable (>=18 yrs)',
                            'marginal': 'Marginal (10-17 yrs)',
                            'insufficient': 'Insufficient (<10 yrs)'}[d['suitability']]
        if d['source_check']:
            sep = '' if r['flags'] in ('', 'None recorded') else '; '
            r['flags'] = (r['flags'] if r['flags'] != 'None recorded' else '') + sep + 'Sources disagree (MET vs IWMI)'
        if d['extended_days'] and int(float(d['extended_days'])) > 0:
            base = '' if r['flags'] in ('', 'None recorded') else r['flags'] + '; '
            r['flags'] = base + f"Extended from {d['extension_source']} (+{int(float(d['extended_days']))} days)"

for i, r in enumerate(rows, 1):
    r['id'] = f"SL-{i:04d}"
N = len(rows)

# ------------------------------------------------------------------ workbook
wb = openpyxl.Workbook()
FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F4E79")
HDR_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
BODY = Font(name=FONT, size=9)
BOLD = Font(name=FONT, size=9, bold=True)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

ws = wb.active
ws.title = "Station Inventory"
COLS = [
    ("Station ID", 11), ("Station Name", 24), ("Other Names / Aliases", 22),
    ("Longitude", 10), ("Latitude", 10), ("Elevation DEM (m)", 11),
    ("Elevation Note", 24), ("River Basin", 20), ("Primary Source", 18),
    ("Sources", 18), ("First Year", 8), ("Last Year", 8),
    ("Span (yrs)", 8), ("Observed Days", 11), ("Missing Days", 10),
    ("% Complete", 9), ("Complete Years", 10), ("Mean Annual Rainfall (mm)", 13),
    ("Max Daily Rainfall (mm)", 12), ("Rain Days >=0.2mm (%)", 12),
    ("Resolution", 10), ("Sub-daily Data", 10), ("QC Flags", 46),
    ("Suitability", 20),
]
ws.append([c[0] for c in COLS])
for i, (h, w) in enumerate(COLS, 1):
    c = ws.cell(row=1, column=i)
    c.font = HDR_FONT; c.fill = HDR_FILL; c.border = BORDER
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.column_dimensions[get_column_letter(i)].width = w
ws.row_dimensions[1].height = 32

for r in rows:
    ws.append([r['id'], r['name'], r['aliases'], r['lon'], r['lat'], r['elev'],
               r['elev_note'], r['basin'], r['primary'], r['sources'],
               r['first'], r['last'], r['span'], r['obs'], r['miss'], r['pct'],
               r['cy'], r['mean_annual'], r['max_daily'], r['rain_pct'],
               "Daily", "No", r['flags'], r['suitability']])

for row in ws.iter_rows(min_row=2, max_row=N + 1):
    for c in row:
        c.font = BODY; c.border = BORDER
        c.alignment = Alignment(vertical="top", wrap_text=c.column in (3, 7, 8, 10, 23))
    for col, fmt in {4: "0.000", 5: "0.000", 6: "0", 11: "0", 12: "0",
                     13: "0.0", 14: "#,##0", 15: "#,##0", 16: "0.0",
                     17: "0", 18: "#,##0", 19: "0.0", 20: "0.0"}.items():
        row[col - 1].number_format = fmt
    s = row[23].value
    row[23].fill = PatternFill("solid", fgColor=(
        "E2EFDA" if s.startswith("Suitable") else
        "FFF2CC" if s.startswith("Marginal") else "FCE4E4"))

ws.freeze_panes = "B2"
ws.auto_filter.ref = f"A1:{get_column_letter(len(COLS))}{N + 1}"

# ------------------------------------------------------------------ summary
sm = wb.create_sheet("Summary")
sm.column_dimensions["A"].width = 46
sm.column_dimensions["B"].width = 14
sm.column_dimensions["C"].width = 62
sm["A1"] = "Sri Lanka Daily Rainfall Gauge Inventory"
sm["A1"].font = Font(name=FONT, size=14, bold=True, color="1F4E79")
sm["A2"] = "Summary of stations held in Rainfall_Data. Figures are live formulas over the Station Inventory sheet."
sm["A2"].font = Font(name=FONT, size=9, italic=True, color="595959")

RR = f"'Station Inventory'!{{c}}2:{{c}}{N + 1}"
def rng(c): return RR.format(c=c)

summary = [
    ("Coverage", None, None),
    ("Total distinct stations", f"=COUNTA({rng('A')})", "Rows in Station Inventory"),
    ("With >=18 complete years (HIRDS daily minimum)", f'=COUNTIF({rng("Q")},">=18")', "Complete year = >=330 observed days"),
    ("With >=30 complete years", f'=COUNTIF({rng("Q")},">=30")', ""),
    ("Marginal (10-17 complete years)", f'=COUNTIF({rng("X")},"Marginal*")', ""),
    ("Insufficient (<10 complete years)", f'=COUNTIF({rng("X")},"Insufficient*")', ""),
    ("Total observed gauge-years", f"=ROUND(SUM({rng('N')})/365.25,0)", "Sum of observed days / 365.25"),
    ("Median record length (complete years)", f"=MEDIAN({rng('Q')})", ""),
    ("Longest record (complete years)", f"=MAX({rng('Q')})", ""),
    ("", None, None),
    ("Rainfall", None, None),
    ("Mean annual rainfall - median of stations (mm)", f"=MEDIAN({rng('R')})", ""),
    ("Mean annual rainfall - minimum (mm)", f"=MIN({rng('R')})", ""),
    ("Mean annual rainfall - maximum (mm)", f"=MAX({rng('R')})", ""),
    ("Largest daily total recorded (mm)", f"=MAX({rng('S')})", ""),
    ("", None, None),
    ("Data availability", None, None),
    ("Stations with sub-daily data", '=0', "None - all sources are 24-hour totals"),
    ("Stations also in MET extract", f'=COUNTIF({rng("J")},"*MET*")', ""),
    ("Stations in an IWMI basin dataset", f'=COUNTIF({rng("J")},"*IWMI*")', ""),
    ("Stations with usable elevation", f'=COUNTIF({rng("F")},">0")', "Remainder need DEM-derived elevation"),
    ("Stations missing elevation", f"=COUNTBLANK({rng('F')})", ""),
    ("", None, None),
    ("Quality", None, None),
    ("Stations with QC flags raised", f'=COUNTIF({rng("W")},"<>None recorded")', ""),
    ("Stations with duplicate date rows", f'=COUNTIF({rng("W")},"*duplicate date rows*")', ""),
    ("Stations with corrupted Station ID", f'=COUNTIF({rng("W")},"*ID column corrupted*")', ""),
    ("Stations with >20% missing within record", f'=COUNTIF({rng("W")},"*missing within*")', ""),
    ("Co-located station pairs (<250 m)", f'=COUNTIF({rng("W")},"*Co-located*")/2', ""),
]
r0 = 4
for i, (label, formula, note) in enumerate(summary):
    r = r0 + i
    if formula is None:
        sm.cell(row=r, column=1, value=label).font = Font(name=FONT, size=10, bold=True, color="1F4E79")
        continue
    a = sm.cell(row=r, column=1, value=label); a.font = Font(name=FONT, size=9)
    b = sm.cell(row=r, column=2, value=formula)
    b.font = Font(name=FONT, size=9, bold=True); b.alignment = Alignment(horizontal="right")
    b.number_format = "#,##0"
    c = sm.cell(row=r, column=3, value=note); c.font = Font(name=FONT, size=8, italic=True, color="595959")

# ------------------------------------------------------------------ sources
ds = wb.create_sheet("Data Sources")
ds.append(["Source", "Location", "Stations", "Format", "Period", "Notes"])
for i, w in enumerate([26, 34, 10, 30, 16, 60], 1):
    ds.column_dimensions[get_column_letter(i)].width = w
src_rows = [
    ("KN station registry", "KN rainfall stations_Locations.xlsx", 189, "Name, longitude, latitude",
     "n/a", "Master station list. No elevation, no station ID, no period of record, no operating agency."),
    ("MET daily extract", "MET Data/*.xlsx (45 files)", 45, "Long format: ID, name, lon, lat, elev, year, month, day, mm",
     "1952-2024", "Daily totals only. 9 names are aliases of registry stations; 5 are additional sites."),
    ("IWMI - Kala Oya", "IWMI Collected Data/Kala_Oya_Basin.xlsm", 28, "Wide, Year + Month + station columns",
     "1976-2024", "Two sheets: raw quality-assured and regression-infilled. Raw is 38% missing."),
    ("IWMI - Mahaweli Ganga", "IWMI Collected Data/Mahaweli_Ganga_Basin.xlsx", 147, "Wide, unlabelled date column + station columns",
     "1976-2024", "Largest basin dataset. Header has no label on the date column."),
    ("IWMI - Malwathu Oya", "IWMI Collected Data/Malwathu_Oya_Basin.xlsm", 30, "Wide, Date + station columns, 4 preamble rows",
     "1976-2024", "Header starts at row 5."),
    ("IWMI - Yan Oya", "IWMI Collected Data/Yan_Oya_Basin.xlsm", 26, "Wide, Year + station columns, 4 preamble rows",
     "1976-2024", "Header starts at row 5."),
]
for r in src_rows: ds.append(list(r))
for row in ds.iter_rows(min_row=1, max_row=len(src_rows) + 1):
    for c in row:
        c.font = HDR_FONT if c.row == 1 else BODY
        c.fill = HDR_FILL if c.row == 1 else PatternFill()
        c.border = BORDER
        c.alignment = Alignment(vertical="top", wrap_text=True)
ds.freeze_panes = "A2"

# ------------------------------------------------------------------ quality
qi = wb.create_sheet("Quality Issues")
qi.append(["Issue", "Affected stations", "Detail", "Action required"])
widths = [40, 18, 62, 54]
for i, w in enumerate(widths, 1):
    qi.column_dimensions[get_column_letter(i)].width = w

def affected(pred):
    return [r['name'] for r in rows if pred(r)]
def fmt_names(lst, lim=8):
    return ", ".join(lst[:lim]) + (f" (+{len(lst)-lim} more)" if len(lst) > lim else "")

issues = [
    ("No sub-daily or sub-hourly data", len(rows),
     "Every source is a 24-hour daily total. HIRDS requires 10-min to 12-h records for 7 of its 12 durations.",
     "Acquire 10-min/hourly records from Met Dept AWS, Irrigation Dept, Mahaweli Authority, NWSDB, CEB."),
    ("Coverage limited to the dry zone", len(rows),
     "Stations fall between 80.05-81.43E and 6.77-8.97N. The wet zone (Western, Sabaragamuwa, Southern) is absent.",
     "Source gauges for the wet zone before claiming national coverage."),
    ("Gauges where DEM differs from reported elevation", len(affected(lambda r: 'differs from reported' in str(r['elev_note']))),
     "All 194 gauges now carry an SRTM 30 m elevation. The MET files had 0/16 m sentinels and IWMI stations had none.",
     "Review the gauges flagged as differing from their reported elevation by more than 150 m."),
    ("Station ID column corrupted", len(affected(lambda r: 'ID column corrupted' in r['flags'])),
     "Excel autofill produced thousands of sequential IDs in some MET files.",
     "Discard source IDs and key on the canonical SL-xxxx ID in this workbook."),
    ("Duplicate date rows", len(affected(lambda r: 'duplicate date rows' in r['flags'])),
     "Exact duplicate rows, plus a few dates carrying two different values.",
     "De-duplicate on (station, date); reconcile the conflicting values manually."),
    ("Negative or sentinel values", len(affected(lambda r: 'negative' in r['flags'])),
     "Values of -25.4 appear as a repeated sentinel rather than real rainfall.",
     "Convert to null and flag, do not delete the whole record."),
    ("Infilled data must not be used as observed", 4,
     "Each IWMI workbook has a regression-filled sheet with 0% missing and synthetic decimals.",
     "Use the raw (Not In Filled) sheets for extremes; treat infilled sheets as a separate product."),
    ("Records shorter than the HIRDS minimum", len(affected(lambda r: r['cy'] < 18)),
     "Fewer than 18 complete years cannot support a stable GEV fit at the daily durations.",
     "Use shorter records only as donors in regionalisation, not as analysis sites."),
    ("Co-located gauges", len(affected(lambda r: 'Co-located' in r['flags'])),
     "Several stations sit within 250 m of each other under different names.",
     "Merge into composite series following the 500 m rule in HIRDS section 2.4."),
    ("MET and IWMI series disagree", len(affected(lambda r: 'Sources disagree' in r['flags'])),
     "Where both sources hold the same gauge their daily values can differ, including the maximum.",
     "Primary series is the longest span; verify the flagged gauges against original charts."),
]
for r in issues: qi.append(list(r))
for row in qi.iter_rows(min_row=1, max_row=len(issues) + 1):
    for c in row:
        c.font = HDR_FONT if c.row == 1 else BODY
        c.fill = HDR_FILL if c.row == 1 else PatternFill()
        c.border = BORDER
        c.alignment = Alignment(vertical="top", wrap_text=True)
qi.freeze_panes = "A2"

# ------------------------------------------------------------------ notes
nt = wb.create_sheet("Notes & Definitions")
nt.column_dimensions["A"].width = 34
nt.column_dimensions["B"].width = 96
notes = [
    ("Purpose", "Inventory of daily rainfall gauges available for building a HIRDS-style design rainfall platform for Sri Lanka."),
    ("Complete year", "A calendar year with at least 330 observed daily values. Years below this threshold are excluded from the mean annual rainfall calculation."),
    ("Observed Days", "Count of non-null daily values after de-duplication. Missing Days = record span minus observed days."),
    ("Primary Source", "The source contributing the longer record for that station. MET wins ties because it carries elevation metadata."),
    ("Mean Annual Rainfall", "Mean of annual totals over complete years only. Confirms the units are millimetres and the records are physically plausible."),
    ("Suitability", "Suitable = 18 or more complete years; Marginal = 10 to 17; Insufficient = under 10."),
    ("Aliases", "Station names that resolve to the same site, merged by name normalisation and coordinate matching."),
    ("Co-located", "Separate registry entries within 250 m of each other. Not merged in this workbook, flagged for review."),
    ("Sub-daily Data", "No source in Rainfall_Data contains sub-daily or sub-hourly records. This is the principal blocking gap."),
    ("Left censoring", "The IWMI raw sheets are quality-assured but not infilled, so missing values are genuine gaps rather than zeros."),
]
nt["A1"] = "Definitions and assumptions"
nt["A1"].font = Font(name=FONT, size=12, bold=True, color="1F4E79")
for i, (k, v) in enumerate(notes, 3):
    nt.cell(row=i, column=1, value=k).font = BOLD
    c = nt.cell(row=i, column=2, value=v)
    c.font = BODY
    c.alignment = Alignment(wrap_text=True, vertical="top")

wb.save(OUT)
print("saved", OUT)
print("stations:", N)
print("suitable:", sum(1 for r in rows if r['cy'] >= 18))
print("no elevation:", sum(1 for r in rows if r['elev'] is None))
print("co-located entries:", sum(1 for r in rows if 'Co-located' in r['flags']))
