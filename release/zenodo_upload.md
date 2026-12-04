# Zenodo upload — fields to paste

Create a new upload at zenodo.org → **New upload** → *Software*, then fill:

| Field | Value |
|---|---|
| **Title** | Sri Lanka design-rainfall platform: analysis pipeline |
| **Resource type** | Software |
| **Version** | 1.1.0 |
| **Language** | English |
| **Licence** | **Choose one** — MIT, Apache-2.0 or GPL-3.0 are the usual choices for research code. Zenodo will not publish without one. Add the matching `LICENSE` file to the archive. |
| **Keywords** | design rainfall; intensity-duration-frequency; L-moments; regional frequency analysis; rainfall disaggregation; climate change; Sri Lanka |
| **Funding** | None |

**Description** (paste as-is):

> Analysis pipeline for a national depth-duration-frequency (DDF) product for Sri Lanka,
> built from 316 daily rain gauges, a calibrated MSWEP V3.16 hourly shape library and 37
> hourly telemetry gauges.
>
> Sub-daily design depths are produced by disaggregating gauge daily totals with the shape
> library rather than by interpolation, so magnitudes remain observed. Frequency analysis
> uses L-moments with regions of influence selected by Mahalanobis similarity in (L-CV,
> L-skew), at-site and regional blending weighted by record length and a three-element
> gauge quality score, and a seven-parameter DDF model per station. Surfaces are
> interpolated to a 1 km grid and made monotone in duration by isotonic pooling.
> Uncertainty is estimated by bootstrapping the full estimation chain. The pipeline also
> produces areal reduction factors, seasonal temporal patterns and CMIP6 climate-change
> factors for 24 h - 5 d under SSP2-4.5 and SSP5-8.5.
>
> The code reproduces every figure and table of the analysis from the
> derived data, in dependency order; the README lists the stages.
>
> The daily gauge records are owned by the Department of Meteorology, the Irrigation
> Department and the National Building Research Institute and are not included. MSWEP
> V3.16 is used under CC BY-NC 4.0.

**Authors** — add each with affiliation:

| Name | Affiliation |
|---|---|
| Manjitha, Umal | Department of Civil Engineering, University of Moratuwa, Moratuwa 10400, Sri Lanka |
| Chamika, Thushan | Department of Civil Engineering, University of Moratuwa; UNESCO Madanjeet Singh Centre for South Asia Water Management, University of Moratuwa, Moratuwa 10400, Sri Lanka |
| Senarathna, Wenusha | Department of Civil Engineering, University of Moratuwa; UNESCO Madanjeet Singh Centre for South Asia Water Management, University of Moratuwa, Moratuwa 10400, Sri Lanka |

**After publishing**

1. Copy the DOI Zenodo assigns.
2. In `manuscript.tex`, replace "is being archived with a DOI" with
   "is archived at https://doi.org/10.5281/zenodo.XXXXXXX".
3. Add the same DOI to the cover letter if you mention the code there.
4. Later, when the paper is published, return to the Zenodo record and add the paper as a
   related identifier — that links the two directions and is what reviewers check.
