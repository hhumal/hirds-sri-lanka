"""Export every GIS layer needed to rebuild the gauge map, as shapefiles.

Writes to <ROOT>/Map_Data. All layers in EPSG:4326 (WGS 84).

Run with the QGIS/conda Python (needs GDAL python bindings):
    scripts\\qgis-python.bat scripts\\export_map_shapefiles.py
"""
import importlib.util
import os
import shutil

if importlib.util.find_spec("osgeo") is None:
    raise SystemExit(
        "export_map_shapefiles.py requires the GDAL Python bindings (osgeo). Run it with "
        "the QGIS Python interpreter, as described in the module docstring; it is not part "
        "of the analysis pipeline and is not needed to reproduce the published products.")

from osgeo import ogr, osr

ROOT = r"D:\My_Projects\High Intensity Rainfall Design System (HIRDS)"
OUT = os.path.join(ROOT, "Map_Data")
SRC = os.path.join(ROOT, "data", "04_derived", "map_layers")
BOUND = os.path.join(ROOT, "data", "05_reference", "boundaries")
REGION = r"C:\Users\hhuma\AppData\Local\Temp\sl_map_data\ne_countries_110m.geojson"

ZONE_CODE = {"Arid zone": 1, "Dry zone": 2, "Intermediate zone": 3, "Wet zone": 4}


def srs_wgs84():
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def open_source(path, layer_name=None):
    ds = ogr.Open(path)
    if ds is None:
        raise RuntimeError("cannot open " + path)
    lyr = ds.GetLayerByName(layer_name) if layer_name else ds.GetLayer(0)
    if lyr is None:
        raise RuntimeError("no layer {} in {}".format(layer_name, path))
    return ds, lyr


def new_shapefile(filename, layer_name, geom_type, fields):
    path = os.path.join(OUT, filename)
    drv = ogr.GetDriverByName("ESRI Shapefile")
    if os.path.exists(path):
        drv.DeleteDataSource(path)
    ds = drv.CreateDataSource(path)
    lyr = ds.CreateLayer(layer_name, srs_wgs84(), geom_type, options=["ENCODING=UTF-8"])
    for fname, ftype, width in fields:
        fd = ogr.FieldDefn(fname, ftype)
        if width:
            fd.SetWidth(width)
        lyr.CreateField(fd)
    return ds, lyr


def set_fields(feature, values):
    for key, value in values.items():
        feature.SetField(key, value)


def pretty(name):
    return str(name).replace("_", " ").strip().title()


def write_gauges():
    ds, src = open_source(os.path.join(SRC, "stations_official_zones.gpkg"), "stations_official_zones")
    fields = [
        ("stn_id", ogr.OFTString, 12),
        ("stn_name", ogr.OFTString, 60),
        ("lon", ogr.OFTReal, None),
        ("lat", ogr.OFTReal, None),
        ("years", ogr.OFTInteger, None),
        ("ann_mm", ogr.OFTReal, None),
        ("elev_m", ogr.OFTReal, None),
        ("basin", ogr.OFTString, 40),
        ("first_rec", ogr.OFTString, 10),
        ("last_rec", ogr.OFTString, 10),
        ("zone", ogr.OFTString, 24),
        ("zone_cd", ogr.OFTInteger, None),
    ]
    out_ds, out = new_shapefile("rain_gauges.shp", "rain_gauges", ogr.wkbPoint, fields)
    count = 0
    for f in src:
        geom = f.GetGeometryRef()
        if geom is None:
            continue
        fdefn = out.GetLayerDefn()
        feat = ogr.Feature(fdefn)
        pt = geom.GetPoint()
        zone = f["zone"] or ""
        set_fields(feat, {
            "stn_id": f["station_id"],
            "stn_name": pretty(f["station_name"]),
            "lon": round(pt[0], 5),
            "lat": round(pt[1], 5),
            "years": f["complete_years"],
            "ann_mm": f["mean_annual_mm"],
            "elev_m": f["elev_m"],
            "basin": f["basin"] or "",
            "first_rec": f["first_date"] or "",
            "last_rec": f["last_date"] or "",
            "zone": zone,
            "zone_cd": ZONE_CODE.get(zone, 0),
        })
        feat.SetGeometry(geom.Clone())
        out.CreateFeature(feat)
        count += 1
    out_ds = None
    ds = None
    print("rain_gauges.shp:", count, "features")


def write_zones():
    ds, src = open_source(os.path.join(SRC, "climate_zones_official.gpkg"), "climate_zones_official")
    fields = [
        ("name", ogr.OFTString, 24),
        ("code", ogr.OFTInteger, None),
        ("area_km2", ogr.OFTReal, None),
        ("n_gauges", ogr.OFTInteger, None),
    ]
    out_ds, out = new_shapefile("climate_zones.shp", "climate_zones", ogr.wkbPolygon, fields)

    counts = {z: 0 for z in ZONE_CODE}
    gauge_ds, gauges = open_source(os.path.join(OUT, "rain_gauges.shp"))
    for g in gauges:
        counts[g["zone"]] = counts.get(g["zone"], 0) + 1
    gauge_ds = None

    # geodesic area via Kandawala grid (EPSG:5234)
    utm = osr.SpatialReference()
    utm.ImportFromEPSG(5234)
    utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tx = osr.CoordinateTransformation(srs_wgs84(), utm)

    for f in src:
        name = f["Name"]
        geom = f.GetGeometryRef().Clone()
        geom.Transform(tx)
        area_km2 = geom.GetArea() / 1e6
        fdefn = out.GetLayerDefn()
        feat = ogr.Feature(fdefn)
        set_fields(feat, {
            "name": name,
            "code": ZONE_CODE.get(name, 0),
            "area_km2": round(area_km2, 1),
            "n_gauges": counts.get(name, 0),
        })
        feat.SetGeometry(f.GetGeometryRef().Clone())
        out.CreateFeature(feat)
    out_ds = None
    ds = None
    print("climate_zones.shp:", len(ZONE_CODE), "features")


def write_polygon_layer(src_path, src_layer, filename, layer_name, fields_spec, value_fn,
                        spatial_filter=None):
    ds, src = open_source(src_path, src_layer)
    if spatial_filter:
        src.SetSpatialFilterRect(*spatial_filter)
    out_ds, out = new_shapefile(filename, layer_name, ogr.wkbPolygon, fields_spec)
    count = 0
    for f in src:
        geom = f.GetGeometryRef()
        if geom is None:
            continue
        fdefn = out.GetLayerDefn()
        feat = ogr.Feature(fdefn)
        set_fields(feat, value_fn(f))
        feat.SetGeometry(geom.Clone())
        out.CreateFeature(feat)
        count += 1
    out_ds = None
    ds = None
    print(filename + ":", count, "features")


def main():
    os.makedirs(OUT, exist_ok=True)
    write_gauges()
    write_zones()

    write_polygon_layer(
        os.path.join(BOUND, "lka_admin0.geojson"), None,
        "sri_lanka_boundary.shp", "sri_lanka_boundary",
        [("name", ogr.OFTString, 40)],
        lambda f: {"name": "Sri Lanka"},
    )
    write_polygon_layer(
        os.path.join(BOUND, "lka_admin1.geojson"), None,
        "districts.shp", "districts",
        [("name", ogr.OFTString, 60)],
        lambda f: {"name": f["NAME_1"] if f.GetFieldIndex("NAME_1") >= 0 else ""},
    )
    write_polygon_layer(
        REGION, None,
        "region_countries.shp", "region_countries",
        [("name", ogr.OFTString, 60), ("iso_a3", ogr.OFTString, 3)],
        lambda f: {"name": f["ADMIN"], "iso_a3": f["ISO_A3"]},
        spatial_filter=(60.0, -10.0, 100.0, 35.0),
    )


if __name__ == "__main__":
    main()
