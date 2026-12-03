"""Build the station metadata request workbook for the Met Department."""
import os
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST = os.path.join(ROOT, "data", "03_processed", "stations.csv")
RES = os.path.join(ROOT, "data", "04_derived", "station_resolution_inferred.csv")
OUT = os.path.join(ROOT, "Met_Dept_Station_Metadata_Request.xlsx")

st = pd.read_csv(ST).sort_values("station_name", key=lambda s: s.str.lower())
res = pd.read_csv(RES).set_index("station_id").unit
lab = {1.0: "whole mm", 0.5: "0.5 mm", 0.2: "0.2 mm", 0.1: "0.1 mm"}

st["priority"] = st.suitability.map({"suitable": "High", "marginal": "Medium",
                                     "insufficient": "Low"}).fillna("Low")
st["recorded"] = st.station_id.map(lambda s: lab.get(res.get(s), "mixed"))

FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F4E79")
HDR_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
BODY = Font(name=FONT, size=9)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
FILLIN = PatternFill("solid", fgColor="FFF2CC")

wb = openpyxl.Workbook()

# ---------------------------------------------------------------- instructions
ins = wb.active
ins.title = "Instructions"
ins.column_dimensions["A"].width = 28
ins.column_dimensions["B"].width = 96
ins["A1"] = "Station metadata request — Sri Lanka rainfall gauge network"
ins["A1"].font = Font(name=FONT, size=14, bold=True, color="1F4E79")
rows = [
    ("Purpose",
     "To support a national depth-duration-frequency (design rainfall) study, we need the "
     "instrument history of each rain gauge. Instrument type and resolution determine whether "
     "sub-daily data can exist, and changes of either create step changes in the record that "
     "would otherwise be mistaken for climate trends."),
    ("What to fill in",
     "Please complete the yellow columns on the 'Station Request' sheet for every station. "
     "If a station has changed instrument, been relocated, or changed reading time, record each "
     "change on the 'Change Log' sheet with its date — the history matters more than the current state."),
    ("Instrument type",
     "Manual non-recording (cylinder read once a day) / Autographic (float or siphon recorder "
     "drawing a continuous trace) / Tipping bucket (logger) / Telemetry (automatic transmission)."),
    ("Resolution",
     "The smallest amount the gauge can record: 0.1 mm, 0.2 mm, 0.5 mm, 1 mm, or whole millimetres "
     "on a dip stick."),
    ("Reading time",
     "Local time of the daily reading (for example 08:30). This confirms or corrects the 24-hour "
     "window used to align the data with other sources."),
    ("Chart or digital",
     "Whether the daily value was read from a paper chart, produced by a digital logger, or "
     "digitised from an archive chart."),
    ("Priority",
     "High = 18 or more complete years (used directly in the analysis). Medium = 10-17 years. "
     "Low = under 10 years. Please cover High first if the full list is not feasible."),
    ("Recorded precision (our column)",
     "Our inference from the daily values: the coarsest unit that explains 99% of recorded amounts. "
     "It reflects how the data were digitised, not necessarily the instrument. Please confirm or correct."),
    ("Return",
     "Please return this workbook with the yellow columns and the Change Log completed. "
     "Partial returns are useful — a completed High-priority subset is better than none."),
]
for i, (k, v) in enumerate(rows, 3):
    ins.cell(row=i, column=1, value=k).font = Font(name=FONT, size=9, bold=True)
    c = ins.cell(row=i, column=2, value=v)
    c.font = BODY
    c.alignment = Alignment(wrap_text=True, vertical="top")

# ---------------------------------------------------------------- station sheet
ws = wb.create_sheet("Station Request")
COLS = [
    ("Station ID", 11), ("Station Name", 26), ("Latitude", 9), ("Longitude", 9),
    ("Elevation (m)", 10), ("Basin", 18), ("Record Start", 12), ("Record End", 12),
    ("Complete Years", 9), ("Priority", 9), ("Our Source File(s)", 26),
    ("Recorded Precision (ours)", 12),
    ("Instrument Type", 22), ("Resolution (mm)", 12), ("Installed (date)", 12),
    ("Decommissioned (date)", 13), ("Reading Time (local)", 12),
    ("Chart or Digital", 16), ("Relocation / Re-site Notes", 30),
    ("Other Changes", 30), ("Contact / Notes", 26),
]
ws.append([c[0] for c in COLS])
for i, (h, w) in enumerate(COLS, 1):
    c = ws.cell(row=1, column=i)
    c.font = HDR_FONT; c.fill = HDR_FILL; c.border = BORDER
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.column_dimensions[get_column_letter(i)].width = w
ws.row_dimensions[1].height = 32

def v(x):
    return "" if (x is None or (isinstance(x, float) and pd.isna(x))) else x

for r in st.itertuples():
    ws.append([r.station_id, r.station_name, v(r.latitude), v(r.longitude), v(r.elevation_dem_m),
               v(r.basin), v(r.first_date), v(r.last_date), v(r.complete_years), r.priority,
               v(r.source_files), r.recorded, "", "", "", "", "", "", "", "", ""])

n = len(st) + 1
for row in ws.iter_rows(min_row=2, max_row=n):
    for c in row:
        c.font = BODY; c.border = BORDER
        c.alignment = Alignment(vertical="top", wrap_text=c.column in (6, 11, 19, 20, 21))
        if c.column >= 13:
            c.fill = FILLIN
    for col in (3, 4):
        row[col - 1].number_format = "0.0000"
    row[4].number_format = "0"
    row[8].number_format = "0"

ws.freeze_panes = "C2"
ws.auto_filter.ref = f"A1:{get_column_letter(len(COLS))}{n}"

dv_inst = DataValidation(type="list", allow_blank=True, formula1='"Manual non-recording,Autographic,Tipping bucket,Telemetry,Unknown"')
dv_res = DataValidation(type="list", allow_blank=True, formula1='"0.1,0.2,0.5,1.0,other"')
dv_chart = DataValidation(type="list", allow_blank=True, formula1='"Paper chart,Digital logger,Digitised chart,Unknown"')
for dv, col in ((dv_inst, "M"), (dv_res, "N"), (dv_chart, "R")):
    ws.add_data_validation(dv)
    dv.add(f"{col}2:{col}{n}")

# ---------------------------------------------------------------- change log
cl = wb.create_sheet("Change Log")
CL = [("Station ID", 12), ("Station Name", 26), ("Effective Date", 13),
      ("Change Type", 24), ("Value Before", 26), ("Value After", 26),
      ("Distance Moved (m)", 14), ("Evidence / Notes", 44)]
cl.append([c[0] for c in CL])
for i, (h, w) in enumerate(CL, 1):
    c = cl.cell(row=1, column=i)
    c.font = HDR_FONT; c.fill = HDR_FILL; c.border = BORDER
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cl.column_dimensions[get_column_letter(i)].width = w
example = ["SL-0008", "Anuradhapura", "2005-01-01", "Instrument change",
           "Autographic 0.1 mm", "Tipping bucket 0.2 mm", "", "Example row - delete before returning"]
cl.append(example)
for c in cl[2]:
    c.font = Font(name=FONT, size=9, italic=True, color="808080")
    c.border = BORDER
for r in range(3, 60):
    for col in range(1, len(CL) + 1):
        c = cl.cell(row=r, column=col)
        c.font = BODY; c.border = BORDER; c.fill = FILLIN
cl.freeze_panes = "A2"
dv_type = DataValidation(type="list", allow_blank=True,
                         formula1='"Instrument change,Relocation,Reading time change,Gauge type change,Other"')
cl.add_data_validation(dv_type)
dv_type.add("D2:D200")

# ---------------------------------------------------------------- field guide
fg = wb.create_sheet("Field Guide")
fg.column_dimensions["A"].width = 26
fg.column_dimensions["B"].width = 100
fg["A1"] = "Field definitions"
fg["A1"].font = Font(name=FONT, size=12, bold=True, color="1F4E79")
guide = [
    ("Instrument type", "What physically measured the rain. Decides whether sub-daily data can exist at all."),
    ("Resolution (mm)", "Smallest amount recordable. Sets the quantisation floor for rain-day counts and small events."),
    ("Installed (date)", "Date this instrument began operating at this site."),
    ("Decommissioned (date)", "Date it stopped, if it has. Leave blank if still operating."),
    ("Reading Time (local)", "Local clock time of the daily reading; confirms the 24-hour window."),
    ("Chart or Digital", "Origin of the daily value: paper chart, logger output, or digitised archive."),
    ("Change Type", "Instrument change, Relocation, Reading time change, Gauge type change, or Other."),
    ("Value Before / After", "For a change row, what it was and what it became, e.g. '0.5 mm bucket' to '0.2 mm bucket'."),
    ("Distance Moved", "For a relocation, distance in metres between the old and new sites."),
]
for i, (k, v) in enumerate(guide, 3):
    fg.cell(row=i, column=1, value=k).font = Font(name=FONT, size=9, bold=True)
    c = fg.cell(row=i, column=2, value=v)
    c.font = BODY
    c.alignment = Alignment(wrap_text=True, vertical="top")

wb.save(OUT)
print(f"written: {OUT}")
print(f"stations: {len(st)} | High {int((st.priority=='High').sum())} | "
      f"Medium {int((st.priority=='Medium').sum())} | Low {int((st.priority=='Low').sum())}")
