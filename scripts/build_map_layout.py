"""Single-panel Sri Lanka gauge map: climatic zones as background, gauges on top.

Style: classic cartographic layout (outside DMS graticule, boxed legend,
compass rose, inset locator, centred scale bar, thick frame).

Run inside QGIS (MCP execute_code):
    exec(compile(open(r"...\\scripts\\build_map_layout.py").read(), "build_map_layout.py", "exec"))
"""
import base64
import importlib.util
import os

if importlib.util.find_spec("qgis") is None:
    raise SystemExit(
        "build_map_layout.py requires QGIS (qgis.core). Run it from the QGIS Python "
        "console, as described in the module docstring; it is not part of the analysis "
        "pipeline and is not needed to reproduce the published products.")

from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsCoordinateReferenceSystem,
    QgsFillSymbol,
    QgsGraduatedSymbolRenderer,
    QgsLayoutExporter,
    QgsLayoutItemLabel,
    QgsLayoutItemLegend,
    QgsLayoutItemMap,
    QgsLayoutItemMapGrid,
    QgsLayoutItemPicture,
    QgsLayoutItemScaleBar,
    QgsLayoutMeasurement,
    QgsLayoutPoint,
    QgsLayoutSize,
    QgsLegendStyle,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsPrintLayout,
    QgsProject,
    QgsRectangle,
    QgsRendererCategory,
    QgsRendererRange,
    QgsSingleSymbolRenderer,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFont

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
MAPDIR = os.path.join(ROOT, "data", "04_derived", "map_layers")
BOUND = os.path.join(ROOT, "data", "05_reference", "boundaries")
REGION = r"C:\Users\hhuma\AppData\Local\Temp\sl_map_data\ne_countries_110m.geojson"
COMPASS = os.path.join(ROOT, "scripts", "assets", "compass_rose.svg")
OUT_PNG = os.path.join(MAPDIR, "figure_gauge_network.png")
OUT_PDF = os.path.join(MAPDIR, "figure_gauge_network.pdf")

FONT = "Arial"
INK = QColor("#111111")
GREY = QColor("#4d4d4d")

ZONES = ["Arid zone", "Dry zone", "Intermediate zone", "Wet zone"]
ZONE_FILL = {
    "Arid zone": QColor("#D9985F"),
    "Dry zone": QColor("#EFD07E"),
    "Intermediate zone": QColor("#A5CE9F"),
    "Wet zone": QColor("#74B0D4"),
}
YEAR_CLASSES = [
    (0, 9, QColor("#74A9CF")),
    (10, 19, QColor("#3690C0")),
    (20, 29, QColor("#0570B0")),
    (30, 39, QColor("#045A8D")),
    (40, 1000, QColor("#023858")),
]
proj = QgsProject.instance()


def purge(*names):
    for layer in list(proj.mapLayers().values()):
        if layer.name() in names:
            proj.removeMapLayer(layer.id())


def get_or_load(path, name):
    existing = proj.mapLayersByName(name)
    if existing:
        return existing[0]
    layer = QgsVectorLayer(path, name, "ogr")
    if not layer.isValid():
        raise RuntimeError("cannot load " + path)
    proj.addMapLayer(layer)
    return layer


purge("zones_bg", "admin0_line", "admin1_line", "admin0_inset",
      "stations_map", "region_countries")

admin0 = get_or_load(os.path.join(BOUND, "lka_admin0.geojson"), "admin0")
admin1 = get_or_load(os.path.join(BOUND, "lka_admin1.geojson"), "admin1")
stations = get_or_load(os.path.join(MAPDIR, "stations_official_zones.gpkg") + "|layername=stations_official_zones",
                       "stations_official_zones")
zones = get_or_load(os.path.join(MAPDIR, "climate_zones_official.gpkg") + "|layername=climate_zones_official",
                    "climate_zones_official")
region = get_or_load(REGION, "region_countries")


def marker(color, size=2.2, outline=QColor("#2b2b2b"), outline_w=0.16):
    return QgsMarkerSymbol.createSimple({
        "name": "circle",
        "color": color.name(),
        "size": str(size),
        "outline_color": outline.name(),
        "outline_width": str(outline_w),
    })


def boundary_layer(source, name, width, color):
    layer = source.clone()
    layer.setName(name)
    sym = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": color, "outline_width": str(width)})
    layer.setRenderer(QgsSingleSymbolRenderer(sym))
    proj.addMapLayer(layer)
    return layer


counts = {z: 0 for z in ZONES}
for f in stations.getFeatures():
    if f["zone"] in counts:
        counts[f["zone"]] += 1

zones_bg = zones.clone()
zones_bg.setName("zones_bg")
rend = QgsCategorizedSymbolRenderer("Name", [])
for zone in ZONES:
    sym = QgsFillSymbol.createSimple({
        "color": ZONE_FILL[zone].name(), "outline_color": "#6f6f6f", "outline_width": "0.18"})
    rend.addCategory(QgsRendererCategory(zone, sym, "{} ({})".format(zone, counts[zone])))
zones_bg.setRenderer(rend)
proj.addMapLayer(zones_bg)

admin0_line = boundary_layer(admin0, "admin0_line", 0.45, "#1f1f1f")
admin1_line = boundary_layer(admin1, "admin1_line", 0.10, "#c9c9c9")

stations_map = stations.clone()
stations_map.setName("stations_map")
ranges = []
for lo, hi, col in YEAR_CLASSES:
    label = "{}\u2013{}".format(lo, hi) if hi < 1000 else "{}+".format(lo)
    ranges.append(QgsRendererRange(lo, hi, marker(col), label))
renderer = QgsGraduatedSymbolRenderer("complete_years", ranges)
renderer.setMode(QgsGraduatedSymbolRenderer.Custom)
stations_map.setRenderer(renderer)

stations_map.setLabelsEnabled(False)
proj.addMapLayer(stations_map)

# ---------------------------------------------------------------- layout
manager = proj.layoutManager()
old = manager.layoutByName("GaugeNetwork")
if old:
    manager.removeLayout(old)

layout = QgsPrintLayout(proj)
layout.initializeDefaults()
layout.setName("GaugeNetwork")
page = layout.pageCollection().pages()[0]
PAGE_W, PAGE_H = 190.0, 210.0
page.setPageSize(QgsLayoutSize(PAGE_W, PAGE_H, QgsUnitTypes.LayoutMillimeters))

MARGIN = 10.0
MAP_X = 72.0
MAP_Y = 24.0
MAP_W = 108.0
MAP_H = 152.0


def fit(ext, w, h):
    aspect = w / h
    c = ext.center()
    ew, eh = ext.width(), ext.height()
    if ew / eh < aspect:
        ew = eh * aspect
    else:
        eh = ew / aspect
    return QgsRectangle(c.x() - ew / 2, c.y() - eh / 2, c.x() + ew / 2, c.y() + eh / 2)


EXT = fit(admin0.extent().buffered(0.06), MAP_W, MAP_H)

m = QgsLayoutItemMap(layout)
m.attemptMove(QgsLayoutPoint(MAP_X, MAP_Y, QgsUnitTypes.LayoutMillimeters))
m.attemptResize(QgsLayoutSize(MAP_W, MAP_H, QgsUnitTypes.LayoutMillimeters))
m.setLayers([stations_map, admin0_line, admin1_line, zones_bg])
m.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
m.setExtent(EXT)
m.setBackgroundColor(QColor("#FFFFFF"))
m.setFrameEnabled(True)
m.setFrameStrokeColor(QColor("#111111"))
m.setFrameStrokeWidth(QgsLayoutMeasurement(1.0, QgsUnitTypes.LayoutMillimeters))
g = m.grid()
g.setEnabled(True)
g.setIntervalX(0.5)
g.setIntervalY(0.5)
g.setStyle(QgsLayoutItemMapGrid.Solid)
g.setLineSymbol(QgsLineSymbol.createSimple({"color": "#cfcfcf", "width": "0.10"}))
g.setAnnotationEnabled(False)
try:
    g.setFrameDivisions(QgsLayoutItemMapGrid.ShowAll)
except TypeError:
    pass
layout.addLayoutItem(m)


def add_label(x, y, w, h, text, size, bold=False, color=INK, h_align=None):
    item = QgsLayoutItemLabel(layout)
    item.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    item.attemptResize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
    item.setText(text)
    f = QFont(FONT, int(size))
    f.setBold(bold)
    item.setFont(f)
    item.setFontColor(color)
    if h_align is not None:
        item.setHAlign(h_align)
    layout.addLayoutItem(item)
    return item


add_label(0, 3.5, PAGE_W, 10, "Rainfall Gauge Network of Sri Lanka", 20, bold=True, h_align=Qt.AlignHCenter)
add_label(0, 13.4, PAGE_W, 5, "Climatic zones and completeness of gauge records", 10, color=GREY,
          h_align=Qt.AlignHCenter)


# compass
def add_compass(x, y, w=13.0, h=15.0):
    pic = QgsLayoutItemPicture(layout)
    data = base64.b64encode(open(COMPASS, "rb").read()).decode()
    pic.setPicturePath("base64:" + data)
    pic.attemptMove(QgsLayoutPoint(x, y, QgsUnitTypes.LayoutMillimeters))
    pic.attemptResize(QgsLayoutSize(w, h, QgsUnitTypes.LayoutMillimeters))
    layout.addLayoutItem(pic)
    return pic


add_compass(MAP_X + MAP_W - 16.0, MAP_Y + 3.0)

# graticule labels outside the frame
def lonlat_to_page(lon, lat):
    px = MAP_X + (lon - EXT.xMinimum()) / EXT.width() * MAP_W
    py = MAP_Y + (EXT.yMaximum() - lat) / EXT.height() * MAP_H
    return px, py


def dms(value, hemi):
    v = abs(value)
    d = int(v)
    mn = int(round((v - d) * 60))
    s = int(round(((v - d) * 60 - mn) * 60))
    return "{}°{}′{}″{}".format(d, mn, s, hemi)


for lon in (80.0, 81.0, 82.0):
    px, _ = lonlat_to_page(lon, 0)
    text = dms(lon, "E")
    t = add_label(px - 11, MAP_Y - 5.7, 22, 4.6, text, 8, color=INK)
    t.setHAlign(Qt.AlignHCenter)
    b = add_label(px - 11, MAP_Y + MAP_H + 1.5, 22, 4.6, text, 8, color=INK)
    b.setHAlign(Qt.AlignHCenter)

for lat in (6.0, 7.0, 8.0, 9.0):
    _, py = lonlat_to_page(0, lat)
    text = dms(lat, "N")
    left = add_label(MAP_X - 6.0, py + 10.0, 22, 4.6, text, 8, color=INK)
    left.setHAlign(Qt.AlignHCenter)
    left.setRotation(-90)
    right = add_label(MAP_X + MAP_W + 1.4, py + 10.0, 22, 4.6, text, 8, color=INK)
    right.setHAlign(Qt.AlignHCenter)
    right.setRotation(-90)

# zone names are carried by the legend; no on-map text to avoid clashes with labels


# legend, top-left outside the map frame
lg = QgsLayoutItemLegend(layout)
lg.setTitle("Legend")
lg.setLinkedMap(m)
lg.setAutoUpdateModel(True)
lg.updateLegend()
lg.setAutoUpdateModel(False)
root = lg.model().rootGroup()
for tree_layer in list(root.findLayers()):
    root.removeLayer(tree_layer.layer())
root.addLayer(zones_bg)
root.addLayer(stations_map)
for tree_layer in root.findLayers():
    if tree_layer.layer() is zones_bg:
        tree_layer.setCustomProperty("legend/title-label", "Climatic zones")
    else:
        tree_layer.setCustomProperty("legend/title-label", "Complete years (n = 316)")
lg.setColumnCount(1)
lg.setSymbolWidth(6.5)
lg.setSymbolHeight(3.4)
lg.setLineSpacing(0.9)
lg.setBoxSpace(1.0)
lg.setStyleFont(QgsLegendStyle.Title, QFont(FONT, 12, QFont.Bold))
lg.setStyleFont(QgsLegendStyle.Subgroup, QFont(FONT, 9, QFont.Bold))
lg.setStyleFont(QgsLegendStyle.SymbolLabel, QFont(FONT, 8))
lg.attemptMove(QgsLayoutPoint(MARGIN, 26.0, QgsUnitTypes.LayoutMillimeters))
lg.setResizeToContents(False)
lg.attemptResize(QgsLayoutSize(58.0, 78.0, QgsUnitTypes.LayoutMillimeters))
lg.setBackgroundEnabled(True)
lg.setBackgroundColor(QColor("#FFFFFF"))
if hasattr(lg, "setFrameEnabled"):
    lg.setFrameEnabled(True)
    lg.setFrameStrokeColor(QColor("#333333"))
    lg.setFrameStrokeWidth(QgsLayoutMeasurement(0.4, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(lg)

cap_label = add_label(MARGIN, 106, 58, 8,
                      "Complete year = ≥330 daily records.", 7, color=GREY)

# inset locator, in the left column below the legend
INSET_W, INSET_H = 44.0, 34.0
INSET_X = MARGIN
INSET_Y = 119.0
region_sym = QgsFillSymbol.createSimple({"color": "#ECECEC", "outline_color": "#FFFFFF", "outline_width": "0.1"})
region.setRenderer(QgsSingleSymbolRenderer(region_sym))
admin0_inset = boundary_layer(admin0, "admin0_inset", 0.2, "#8a3f3c")
admin0_inset.setRenderer(QgsSingleSymbolRenderer(
    QgsFillSymbol.createSimple({"color": "#C0504D", "outline_color": "#7f2f2d", "outline_width": "0.2"})))
inset = QgsLayoutItemMap(layout)
inset.attemptMove(QgsLayoutPoint(INSET_X, INSET_Y, QgsUnitTypes.LayoutMillimeters))
inset.attemptResize(QgsLayoutSize(INSET_W, INSET_H, QgsUnitTypes.LayoutMillimeters))
inset.setLayers([admin0_inset, region])
inset.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
inset.setExtent(fit(QgsRectangle(76.5, 5.2, 85.0, 12.8), INSET_W, INSET_H))
inset.setFrameEnabled(True)
inset.setFrameStrokeColor(QColor("#333333"))
inset.setFrameStrokeWidth(QgsLayoutMeasurement(0.4, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(inset)
loc_label = add_label(INSET_X, INSET_Y - 5.0, INSET_W, 4.0, "Location", 8, bold=True, color=GREY)

zone_label = add_label(MARGIN, 158, 58, 10,
                       "Zone area:  arid 10% · dry 48% ·\nintermediate 22% · wet 19%",
                       7, color=GREY)

# scale bar, inside the map bottom-centre
sb = QgsLayoutItemScaleBar(layout)
sb.setStyle("Single Box")
sb.setLinkedMap(m)
sb.setUnits(QgsUnitTypes.DistanceKilometers)
sb.setUnitsPerSegment(25)
sb.setNumberOfSegments(4)
sb.setNumberOfSegmentsLeft(0)
sb.setHeight(3.2)
sb.setFont(QFont(FONT, 9))
sb.setUnitLabel("Kilometers")
sb.attemptMove(QgsLayoutPoint(MAP_X + MAP_W / 2 - 30, MAP_Y + MAP_H + 9.0, QgsUnitTypes.LayoutMillimeters))
layout.addLayoutItem(sb)

# attribution
add_label(MARGIN, PAGE_H - 9, PAGE_W - 2 * MARGIN, 8,          "Data: 316 daily rain gauges compiled from the Department of Meteorology and IWMI archives (HIRDS station "
          "inventory).  Climatic zones: \u201cClimatic zones of Sri Lanka\u201d dataset.  Administrative boundaries: "
          "GADM 4.1.  Cartography: QGIS 3.44; WGS 84 (EPSG:4326); graticule interval 30′; scale bar valid at the map centre.",
          7, color=GREY)

manager.addLayout(layout)

png_settings = QgsLayoutExporter.ImageExportSettings()
png_settings.dpi = 300
exporter = QgsLayoutExporter(layout)
res = exporter.exportToImage(OUT_PNG, png_settings)
pdf_settings = QgsLayoutExporter.PdfExportSettings()
pdf_settings.dpi = 300
exp_pdf = exporter.exportToPdf(OUT_PDF, pdf_settings)
print("png:", res, os.path.getsize(OUT_PNG) if os.path.exists(OUT_PNG) else None)
print("pdf:", exp_pdf, os.path.getsize(OUT_PDF) if os.path.exists(OUT_PDF) else None)
print("counts:", counts)
