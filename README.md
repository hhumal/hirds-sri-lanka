# Sri Lanka design rainfall (HIRDS-equivalent)

Depth–duration–frequency (DDF/IDF) estimates for Sri Lanka, built on 316 daily rain
gauges, a calibrated satellite shape library, and a 1 km national surface. Modelled on
New Zealand's HIRDS v4 (NIWA report 2018022CH).

This repository holds the analysis code and the web platform. It contains **no gauge
data, satellite data or derived datasets**. The daily gauge records belong to the
Department of Meteorology, the Irrigation Department and the National Building Research
Institute and cannot be redistributed; MSWEP is licensed CC BY-NC 4.0 and is not included
either. The Data section below says where those live locally.

## What is produced

| Product | File | Contents |
|---|---|---|
| Station tables | `data/07_products/idf_tables.xlsx`, `idf_long.csv`, `idf_wide.csv` | Depth and intensity, 10 durations × 8 return periods, 241 stations |
| National surface | `data/04_derived/grid_1km_idf.parquet` | 65,842 land cells × 80 depth fields |
| Annual rainfall | `data/04_derived/map_annual_rainfall.tif` | 1 km mean annual rainfall surface |
| NetCDF | `data/04_derived/national_ddf_1km.nc` | Same surface, CF-style |
| Uncertainty | `national_ddf_1km_uncertainty.nc`, `idf_uncertainty.csv` | 95% band from a full-chain bootstrap |
| Northern provisional | `northern_provisional.parquet` | Lower band for the five northern districts |
| Areal reduction | `arf_final.csv` | 1 h – 5 d, 79 – 5,027 km², 25/100-year |
| Temporal patterns | `temporal_patterns.csv`, `temporal_patterns_multiday.csv` | 1 h – 5 d, four seasons, 10 classes; arbitrary durations interpolated |
| Climate factors | `climate_factors.csv`, `climate_factors_grid.parquet` | 24 h – 5 d, SSP2-4.5/SSP5-8.5, 2041–2060/2081–2100 |
| Climate products | `data/04_derived/climate/`, `data/07_products/climate/idf_climate_long.csv` | Scenario/epoch copies of the grid, NetCDF and station tables |
| Verification | `north_verification.csv`, `homogeneity.csv`, `heterogeneity_h1.csv`, `loo_map_validation.csv` | Gauge and map checks |
| Benchmarks | `benchmark_ponrajah.csv`, `benchmark_iesl_full.csv`, `benchmark_iresh2024.csv` | Against published Sri Lankan curves |

## Platform

    python -I platform/server.py 8765      ->  http://localhost:8765

Map of the 241 gauges over a plain background or OpenStreetMap and the selected 1 km
surface, with controls for duration, return period and opacity (default 6 h, 25 year,
100%). The surface can also show mean annual rainfall. The map view (centre and
zoom) is part of the permalink; a place-name search jumps to a town or address, gauges can
be filtered by record suitability, and district names can be shown or hidden. Points
outside the Sri Lanka boundary are rejected. Jump to a
gauge from the station list or click anywhere to get the
design depths at that point, with the 95% band and the depth-duration curve; entering a
catchment area applies the areal reduction factor and shows it by duration. Clicking a
gauge opens its record span, completeness, elevation, mean annual and maximum daily
rainfall, source and station 100-year 24-hour depth. A climate
selector applies the 24 h – 5 d factors for an SSP scenario and epoch to both the point
result and the map surface, and reports the ensemble 5th–95th percentile by duration.
Results can be switched between depth and intensity, report the
nearest gauge, and be downloaded as CSV or JSON. The current map view can be exported as
a PNG (surface, gauges, boundaries and legend) or printed to PDF with the selected point
table; PNG export uses the plain background. Results are shared by permalink and extended
into a seasonal design storm at any duration from 1 to 120 h; entering a custom duration
adds an interpolated result row and chart marker. The result panel can also be
expanded to a full-page view. The depth–duration chart shows the full 2–250-year family,
with the selected period highlighted and its 95% band shaded. At a gauge — or within
2 km of one — the table and chart also show the gauge's at-site depths alongside the
interpolated grid values. An areal-reduction panel plots ARF against catchment area for
the selected duration and return period, marking the entered area. An expandable Methods
& caveats panel documents the data,
method, at-site-versus-grid interpretation, limitations, version and citation. The JSON
endpoints are
`/api/query?lon=&lat=&area=`, `/api/patterns`, `/api/surface`, `/api/annual`, `/api/arf`,
`/api/stations`, `/api/districts`, `/api/boundary` and `/api/climate`.

## Deployment

Live site: https://hirds-sri-lanka.netlify.app

The public site is static Netlify hosting with four small JavaScript functions. The derived
data is not in git, so build the bundle locally and deploy it:

    npm install
    python -I scripts/build_web.py
    netlify dev
    netlify deploy --prod --dir=dist

`scripts/build_web.py` writes `dist/` with the frontend, compact 1 km grid chunks,
pre-rendered depth and annual-rainfall WebP surfaces, and the JSON tables. The first build
renders 241 surfaces and takes a few minutes; `--skip-surfaces` reuses them after a grid or
metadata change. Netlify Functions provide `/api/query`, `/api/surface`, `/api/arf` and
`/api/patterns`; the other endpoints are static rewrites. `dist/` and `node_modules/` are
ignored. Rebuild and redeploy after the analysis data changes.

Smoke-test the deployed site or a local Netlify/Python server:

    python -I scripts/smoke_api.py
    python -I scripts/smoke_api.py --base http://127.0.0.1:8888
    python -I scripts/smoke_api.py --base http://127.0.0.1:8765

The script checks status codes, response shapes, golden depth/band values, image content
and outside-boundary rejection, and exits nonzero on failure.

## Data

- `data/03_processed/` — `stations.csv` (316 gauges), `observations_daily.parquet` (3.3 M rows)
- `data/04_derived/` — everything computed
- `data/05_reference/` — 1 km grid, SRTM elevations
- `data/06_external/` — MSWEP hourly (1979–2024), 2026 hourly gauges, NRT
- `Rainfall_Data/`, `station_files/` — raw MET and IWMI sources
- `release/` — the code archive: scripts, requirements, MIT licence, citation metadata.
  Published at https://doi.org/10.5281/zenodo.24680161 (latest version:
  https://doi.org/10.5281/zenodo.24927722)
- `platform/` — the web application (`python -I platform/server.py 8765`)

## Pipeline

Run from the project root with `python -I scripts/<name>.py`. Stages depend on the
previous one; the order below is the order that works.

| Stage | Scripts | Main outputs |
|---|---|---|
| 1. Consolidate sources | `build_dataset.py` | `stations.csv`, `observations_daily.parquet` |
| 2. Shape library | `mswep_shapes.py`, `fit_shape_correction.py`, `apply_shape_correction.py` | `mswep_shapes_corrected.parquet`, `shape_correction.json` |
| 3. Shape calibration | `fit_magnitude_transform.py`, `fit_epoch_transform.py` | `magnitude_transform.json`, `epoch_transform.json` |
| 4. Disaggregate | `disaggregate_maxima.py` | `subdaily_maxima.parquet` |
| 5. Maxima | `build_maxima.py`, `build_multiday_maxima.py` | `annual_maxima.parquet` |
| 6. Weights | `gauge_weights.py` | `gauge_weights.csv` |
| 7. Frequency | `bootstrap_lmoments.py`, `idf_at_site.py`, `fit_ddf_model.py`, `regional_analysis.py` | `idf_at_site.parquet`, `idf_regional_ddf.parquet` |
| 8. Uncertainty | `idf_uncertainty_regional.py` | `idf_uncertainty.csv` |
| 9. Surface | `map_idf.py`, `export_maps.py`, `map_annual_rainfall.py`, `export_uncertainty_grid.py` | `grid_1km_idf.parquet`, NetCDFs, annual rainfall map |
| 10. Benchmarks | `benchmark_idf.py`, `benchmark_iesl_full.py`, `benchmark_iresh2024.py` | `benchmark_*.csv` |
| 11. Areal reduction | `arf.py`, `arf_mswep.py`, `arf_compare.py`, `arf_small_area.py` | `arf_final.csv` |
| 12. Temporal patterns | `temporal_patterns.py`, `temporal_patterns_multiday.py` | pattern tables |
| 13. Products | `export_idf_tables.py`, `northern_provisional.py` | `data/07_products/` |
| 14. Verification | `verify_north.py`, `homogeneity_test.py`, `heterogeneity_h1.py`, `loo_map_validation.py` | check tables |
| 15. Sensitivity | `sensitivity_shape_correction.py` | `sensitivity_shape_correction*.csv` |
| 16. Climate change | `fetch_nexgddp.py`, `climate_factors.py`, `apply_climate_factors.py` | factor tables, scenario/epoch products |

Setting `SHAPE_SCALE=0.5` on stage 15 runs a half-strength correction.

## Method in brief

Annual maxima at 10 durations; L-moment GEV fits; regions of influence selected by
Mahalanobis similarity on (L-CV, L-skew); at-site/regional blending weighted by record
length and gauge quality; a 7-parameter DDF model per station; thin-plate spline of the
depth fields to 1 km with isotonic pooling across duration; uncertainty from 400
bootstrap replicates of the whole chain.

Sub-daily durations are disaggregated from a calibrated satellite shape library, not
observed — see the caveats.

## Key results

- Ponrajah (1984) benchmark: median ratio **0.99**
- Iresh et al. (2024) benchmark: median ratio **1.09** (210 comparisons, 1-72 h)
- IESL (2020) benchmark, full Table 5 (14 stations, 6 durations, 6 return periods): median ratio **1.09**
- Leave-one-gauge-out error: **8.7-10.2%** median at the 100-year level (12.8% when interpolating depth fields rather than parameters)
- ARF 100-yr 24 h: 0.92 at 79 km² → 0.70 at 5,027 km²
- Homogeneity: 42.5% of neighbourhoods acceptably homogeneous
- Climate-change factors for 24 h – 5 d: 1.06–1.19 at 100 yr under SSP2-4.5 mid-century,
  rising to 1.22–1.37 under SSP5-8.5 late-century

## Caveats

1. **1–12 h are disaggregated, not observed.** Shape error translates to roughly ±20% at
   1 h, falling to −12% at 12 h and zero at 24 h and beyond.
2. **NEM (Dec–Feb) has no hourly calibration** — nine days of February. Its shape is a
   pooled fallback.
3. **Pre-2000 sub-daily** carries a +3–5% residual concentration after the epoch transform.
4. **Uncertainty band** covers sampling, index and regional-parameter error; it excludes
   DDF model error and region selection.
5. **ARF sub-daily** is satellite-derived and bias-corrected to gauges at 24 h; unreliable
   below 200 km².
6. **Map accuracy** is limited by gauge density (one per ~200 km²).
7. **Kilinochchi** has one 8-year gauge; its values are indicative.
8. **250-year** return period is extrapolation beyond the records.
9. **MSWEP is CC BY-NC 4.0** — non-commercial. Commercial use requires a licence from
   GloH2O. Cite Wang et al. (2026).
10. **Climate factors cover 24 h – 5 d only** — 1–12 h are unchanged. They are 20-year
    window GEV ratios from seven NEX-GDDP-CMIP6 models; 250-year factors are
    extrapolation, and the 0.25° climate grid is coarser than the 1 km surface.
11. **Temporal patterns are tabulated at 6, 12, 24, 48, 72, 96 and 120 h.** Other
    durations are interpolated in log-duration; the 1 h pattern is a single hourly
    interval, and 2–5 h use the 6 h shape rescaled.
12. **OpenStreetMap tiles** require internet access and are subject to the OSM tile usage
    policy; attribution is shown on the map. The plain background remains available as a
    fallback.
13. **Place search** calls the public OpenStreetMap Nominatim service from the browser and
    needs internet access. It is subject to the Nominatim usage policy; a production
    deployment should use its own geocoder or a proxy rather than relying on the public
    endpoint.
14. **Mean annual rainfall** is a thin-plate-spline surface of gauge annual totals on the
    same 1 km grid. It shares the gauge-density limits above and is not a frequency
    product.

## Licence and attribution

Code: as agreed with the project lead. Data: MET Department and IWMI for the gauges;
GloH2O for MSWEP; OpenTopoData/SRTM for elevations.
