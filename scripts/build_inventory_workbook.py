"""Presentation workbook built from data/03_processed/stations.csv."""
import os
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
CSV = os.path.join(ROOT, "data", "03_processed", "stations.csv")
OUT = os.path.join(ROOT, "Sri_Lanka_Rainfall_Station_Inventory.xlsx")

st = pd.read_csv(CSV)
st = st.sort_values("station_name", key=lambda s: s.str.lower()).reset_index(drop=True)
N = len(st)

_obs = pd.read_parquet(os.path.join(ROOT, "data", "03_processed", "observations_daily.parquet"),
                       columns=["station_id", "qc_flag"])
NEG_IDS = set(_obs.loc[_obs.qc_flag.ne(""), "station_id"].unique())

SUIT = {"suitable": "Suitable (>=18 yrs)",
        "marginal": "Marginal (10-17 yrs)",
        "insufficient": "Insufficient (<10 yrs)"}

def num(v):
    return float(v) if pd.notna(v) and v != "" else None

def year(v):
    return int(str(v)[:4]) if pd.notna(v) and v != "" else None

rows = []
for r in st.itertuples():
    elev_note = "SRTM 30 m"
    if isinstance(r.elevation_check, str) and r.elevation_check:
        elev_note += " - differs from reported by >150 m"
    elif pd.notna(r.elevation_reported_m):
        elev_note += f" (reported {float(r.elevation_reported_m):.0f} m)"

    primary = str(r.primary_source)
    if primary == "IWMI" and isinstance(r.primary_basin, str) and r.primary_basin:
        primary = f"IWMI ({r.primary_basin})"
    elif primary == "METNORM":
        primary = "MET-NORM"

    flags = str(r.qc_flags) if isinstance(r.qc_flags, str) and r.qc_flags else "None recorded"
    if flags != "None recorded":
        flags = "; ".join(p for p in flags.split("; ") if not p.startswith("extended_from_")) or "None recorded"
    if pd.notna(r.extended_days) and float(r.extended_days) > 0:
        base = "" if flags == "None recorded" else flags + "; "
        flags = base + f"Extended from {r.extension_source} (+{int(float(r.extended_days))} days)"

    rows.append([
        r.station_id, r.station_name,
        "" if pd.isna(r.aliases) else r.aliases,
        num(r.longitude), num(r.latitude), num(r.elevation_dem_m), elev_note,
        "" if pd.isna(r.basin) else r.basin,
        primary, r.sources,
        year(r.first_date), year(r.last_date),
        round(float(r.span_days) / 365.25, 1) if pd.notna(r.span_days) and r.span_days else None,
        int(r.observed_days) if pd.notna(r.observed_days) else 0,
        int(r.missing_days) if pd.notna(r.missing_days) else 0,
        num(r.pct_complete), int(r.complete_years) if pd.notna(r.complete_years) else 0,
        num(r.mean_annual_mm), num(r.max_daily_mm), num(r.rainy_day_pct),
        "Daily", "No", flags, SUIT.get(str(r.suitability), str(r.suitability)),
    ])

wb = openpyxl.Workbook()
FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F4E79")
HDR_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
BODY = Font(name=FONT, size=9)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

ws = wb.active
ws.title = "Station Inventory"
COLS = [
    ("Station ID", 11), ("Station Name", 26), ("Other Names / Aliases", 20),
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
    ws.append(r)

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
sm.column_dimensions["A"].width = 48
sm.column_dimensions["B"].width = 14
sm.column_dimensions["C"].width = 62
sm["A1"] = "Sri Lanka Daily Rainfall Gauge Inventory"
sm["A1"].font = Font(name=FONT, size=14, bold=True, color="1F4E79")
sm["A2"] = "Summary of every gauge held for the study. Figures are live formulas over the Station Inventory sheet."
sm["A2"].font = Font(name=FONT, size=9, italic=True, color="595959")

def rng(c): return f"'Station Inventory'!{c}2:{c}{N + 1}"

summary = [
    ("Coverage", None, None),
    ("Total distinct gauges", f"=COUNTA({rng('A')})", ""),
    ("Suitable (>=18 complete years)", f'=COUNTIF({rng("X")},"Suitable*")', ""),
    ("Marginal (10-17 complete years)", f'=COUNTIF({rng("X")},"Marginal*")', ""),
    ("Insufficient (<10 complete years)", f'=COUNTIF({rng("X")},"Insufficient*")', ""),
    ("Total observed gauge-years", f"=ROUND(SUM({rng('N')})/365.25,0)", ""),
    ("Median record length (complete years)", f"=MEDIAN({rng('Q')})", ""),
    ("Longest record (complete years)", f"=MAX({rng('Q')})", ""),
    ("", None, None),
    ("Rainfall", None, None),
    ("Mean annual rainfall - median (mm)", f"=MEDIAN({rng('R')})", ""),
    ("Mean annual rainfall - minimum (mm)", f"=MIN({rng('R')})", ""),
    ("Mean annual rainfall - maximum (mm)", f"=MAX({rng('R')})", ""),
    ("Largest daily total (mm)", f"=MAX({rng('S')})", ""),
    ("", None, None),
    ("Data availability", None, None),
    ("Gauges with sub-daily data", "=0", "None - every source is a 24-hour total"),
    ("Gauges from the MET-NORM extraction", f'=COUNTIF({rng("I")},"MET-NORM")', ""),
    ("Gauges from an IWMI basin", f'=COUNTIF({rng("J")},"*IWMI*")', ""),
    ("Gauges with a DEM elevation", f'=COUNTIF({rng("F")},">0")', ""),
    ("", None, None),
    ("Quality", None, None),
    ("Gauges with QC flags raised", f'=COUNTIF({rng("W")},"<>None recorded")', ""),
    ("Gauges with duplicate date rows", f'=COUNTIF({rng("W")},"*duplicate*")', ""),
    ("Gauges extended from a second source", f'=COUNTIF({rng("W")},"*Extended*")', ""),
    ("Gauges where MET and IWMI disagree", f'=COUNTIF({rng("W")},"*Sources disagree*")', ""),
]
for i, (label, formula, note) in enumerate(summary):
    r = 4 + i
    if formula is None:
        sm.cell(row=r, column=1, value=label).font = Font(name=FONT, size=10, bold=True, color="1F4E79")
        continue
    sm.cell(row=r, column=1, value=label).font = Font(name=FONT, size=9)
    b = sm.cell(row=r, column=2, value=formula)
    b.font = Font(name=FONT, size=9, bold=True)
    b.alignment = Alignment(horizontal="right"); b.number_format = "#,##0"
    sm.cell(row=r, column=3, value=note).font = Font(name=FONT, size=8, italic=True, color="595959")

# ------------------------------------------------------------------ sources
ds = wb.create_sheet("Data Sources")
ds.append(["Source", "Location", "Gauges", "Format", "Period", "Notes"])
for i, w in enumerate([24, 36, 9, 34, 16, 62], 1):
    ds.column_dimensions[get_column_letter(i)].width = w
src_rows = [
    ("MET daily extract", "Rainfall_Data/MET Data/*.xlsx (45 files)", 45,
     "Long: ID, name, lon, lat, elev, year, month, day, mm", "1952-2024",
     "Daily totals. 9 names are aliases of registry stations; 5 are additional sites."),
    ("MET-NORM extraction", "station_files/*.csv (264 files)", 264,
     "One CSV per gauge: ID, name, lon, lat, elev, date, mm, status", "1900-2024",
     "Normalised Met Department extract with measured/trace/missing status. "
     "122 gauges are new; 142 duplicate gauges already held."),
    ("IWMI Kala Oya", "Rainfall_Data/IWMI Collected Data/Kala_Oya_Basin.xlsm", 28,
     "Wide, Year + Month + station columns", "1976-2024",
     "Raw sheet used; 38% missing. Infilled sheet excluded."),
    ("IWMI Mahaweli Ganga", "Rainfall_Data/IWMI Collected Data/Mahaweli_Ganga_Basin.xlsx", 147,
     "Wide, unlabelled date column + stations", "1976-2024", "Largest basin dataset."),
    ("IWMI Malwathu Oya", "Rainfall_Data/IWMI Collected Data/Malwathu_Oya_Basin.xlsm", 30,
     "Wide, Date + stations, 4 preamble rows", "1976-2024", ""),
    ("IWMI Yan Oya", "Rainfall_Data/IWMI Collected Data/Yan_Oya_Basin.xlsm", 26,
     "Wide, Year + stations, 4 preamble rows", "1976-2024", ""),
    ("KN station registry", "Rainfall_Data/KN rainfall stations_Locations.xlsx", 189,
     "Name, longitude, latitude", "n/a", "Master name list. No elevation or period."),
]
for r in src_rows:
    ds.append(list(r))
for row in ds.iter_rows(min_row=1, max_row=len(src_rows) + 1):
    for c in row:
        c.font = HDR_FONT if c.row == 1 else BODY
        c.fill = HDR_FILL if c.row == 1 else PatternFill()
        c.border = BORDER
        c.alignment = Alignment(vertical="top", wrap_text=True)
ds.freeze_panes = "A2"

# ------------------------------------------------------------------ quality
qi = wb.create_sheet("Quality Issues")
qi.append(["Issue", "Gauges", "Detail", "Action required"])
for i, w in enumerate([40, 8, 64, 54], 1):
    qi.column_dimensions[get_column_letter(i)].width = w

def count(pred):
    return int(sum(1 for r in st.itertuples() if pred(r)))

issues = [
    ("No sub-daily or sub-hourly data", N,
     "Every source is a 24-hour daily total. HIRDS needs 10-min to 12-h records for 7 of its 12 durations.",
     "Acquire 10-min/hourly records from Met Dept AWS, Irrigation Dept, Mahaweli Authority, NWSDB, CEB."),
    ("Wet-zone coverage now present", count(lambda r: r.longitude < 80.4),
     "The MET-NORM extraction adds gauges west of 80.4E, including the wet zone that was previously absent.",
     "Confirm the new gauges are independent sites, not re-sites of existing ones."),
    ("Gauges where DEM differs from reported elevation", count(lambda r: isinstance(r.elevation_check, str) and r.elevation_check),
     "SRTM 30 m elevation disagrees with the reported value by more than 150 m.",
     "Check coordinates for these gauges; a misplaced coordinate misplaces the rainfall."),
    ("Station ID column corrupted (MET source)", count(lambda r: 'station_id_corrupted' in str(r.qc_flags)),
     "Excel autofill produced thousands of sequential IDs in two MET files.",
     "Use the canonical SL-xxxx ID in this workbook."),
    ("Duplicate date rows (MET source)", count(lambda r: 'duplicate_rows' in str(r.qc_flags)),
     "Exact duplicate rows, plus a few dates carrying two different values.",
     "De-duplicated on (station, date); conflicts resolved in favour of the value IWMI agrees with."),
    ("Negative or sentinel values", count(lambda r: r.station_id in NEG_IDS),
     "Values of -25.4 appear as a repeated sentinel rather than real rainfall.",
     "Flagged, not deleted."),
    ("Infilled IWMI data excluded", 4,
     "Each IWMI workbook has a regression-filled sheet with synthetic values.",
     "Use the raw sheets for extremes; infilled sheets remain in 01_raw."),
    ("Records shorter than the HIRDS minimum", count(lambda r: float(r.complete_years) < 18),
     "Fewer than 18 complete years cannot support a stable GEV fit at the daily durations.",
     "Use as donor sites in regionalisation, not as analysis sites."),
    ("MET and IWMI series disagree", count(lambda r: isinstance(r.source_check, str) and r.source_check),
     "Where both sources hold the same gauge their daily values can differ, including the maximum.",
     "Primary series is the longest span; verify flagged gauges against original charts."),
]
for r in issues:
    qi.append(list(r))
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
    ("Complete year", "A calendar year with at least 330 observed daily values. Years below this threshold are excluded from mean annual rainfall."),
    ("Observed Days", "Count of non-null daily values in the analysis series, after de-duplication and extension."),
    ("Primary Series", "The source record covering the longest span. Ties go to the more complete record."),
    ("Extension", "Dates the primary series lacks are filled from the other source and marked as extension. Primary values always win on overlap."),
    ("Kahatagasdigiliya W/S", "Uses the Yan Oya record. Its MET and IWMI records are different series (correlation near zero), so no extension is applied."),
    ("Suitability", "Suitable = 18 or more complete years; Marginal = 10 to 17; Insufficient = under 10."),
    ("MET-NORM", "The station_files extraction. New gauges use it as their only source; gauges already held keep their existing primary source."),
    ("Trace", "Recorded as a small depth rather than zero. Retained unchanged."),
    ("Sub-daily Data", "No source contains sub-daily or sub-hourly records. This remains the principal blocking gap."),
]
nt["A1"] = "Definitions and assumptions"
nt["A1"].font = Font(name=FONT, size=12, bold=True, color="1F4E79")
for i, (k, v) in enumerate(notes, 3):
    nt.cell(row=i, column=1, value=k).font = Font(name=FONT, size=9, bold=True)
    c = nt.cell(row=i, column=2, value=v)
    c.font = BODY
    c.alignment = Alignment(wrap_text=True, vertical="top")

wb.save(OUT)
print("saved", OUT, "| gauges:", N)
