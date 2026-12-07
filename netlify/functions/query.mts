import proj4 from "proj4";
import {
  fetchBuffer, fetchJSON, insideGeoJSON, interpLog, json,
} from "../lib/store.mjs";

const DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120];
const RET = [2, 5, 10, 20, 25, 50, 100, 250];
const ND = DUR.length;
const NT = RET.length;
const NV = ND * NT;

proj4.defs("EPSG:5235",
  "+proj=tmerc +lat_0=7.00047152777778 +lon_0=80.7717130833333 " +
  "+k=0.9999238418 +x_0=500000 +y_0=500000 +a=6377276.345 " +
  "+b=6356075.41314024 +towgs84=-0.293,766.95,87.713," +
  "0.195704,1.695068,3.473016,-0.039338 +units=m +no_defs");

let META = null;
let INDEX = null;
const CHUNKS = new Map();

async function getMeta(req) {
  if (!META) META = await fetchJSON(req, "grid_meta.json");
  return META;
}

async function getIndex(req) {
  if (!INDEX) {
    INDEX = new Int32Array(await fetchBuffer(req, "grid/index.bin"));
  }
  return INDEX;
}

async function getChunk(req, n) {
  if (!CHUNKS.has(n)) {
    const buf = await fetchBuffer(
      req, `grid/chunk_${String(n).padStart(2, "0")}.bin`);
    CHUNKS.set(n, new DataView(buf));
  }
  return CHUNKS.get(n);
}

function nearestCell(index, meta, row, col) {
  if (row >= 0 && row < meta.ny && col >= 0 && col < meta.nx) {
    const rec = index[row * meta.nx + col];
    if (rec >= 0) return { rec, row, col };
  }
  for (let radius = 1; radius <= 6; radius++) {
    let best = null;
    let bestD = Infinity;
    for (let dr = -radius; dr <= radius; dr++) {
      for (let dc = -radius; dc <= radius; dc++) {
        if (Math.max(Math.abs(dr), Math.abs(dc)) !== radius) continue;
        const rr = row + dr;
        const cc = col + dc;
        if (rr < 0 || rr >= meta.ny || cc < 0 || cc >= meta.nx) continue;
        const rec = index[rr * meta.nx + cc];
        if (rec < 0) continue;
        const d = dr * dr + dc * dc;
        if (d < bestD) { bestD = d; best = { rec, row: rr, col: cc }; }
      }
    }
    if (best) return best;
  }
  return null;
}

function monotone(M) {
  for (let pass = 0; pass < 4; pass++) {
    for (let i = 0; i < M.length; i++) {
      for (let j = 0; j < M[i].length; j++) {
        let v = M[i][j];
        if (i > 0) v = Math.max(v, M[i - 1][j]);
        if (j > 0) v = Math.max(v, M[i][j - 1]);
        M[i][j] = v;
      }
    }
  }
}

function arfFactors(arf, area) {
  const td = arf.durations;
  const tt = arf.returns;
  const by = new Map();
  for (const r of arf.rows) {
    const key = `${r.return_period}|${r.duration_h}`;
    if (!by.has(key)) by.set(key, []);
    by.get(key).push(r);
  }
  for (const rows of by.values()) rows.sort((a, b) => a.area_km2 - b.area_km2);

  const base = {};
  for (const t of tt) {
    base[t] = td.map((d) => {
      const rows = by.get(`${t}|${d}`);
      if (!rows || !rows.length) return 1;
      const a = Math.max(area, rows[0].area_km2);
      return interpLog(a, rows.map((r) => r.area_km2),
        rows.map((r) => r.arf));
    });
  }

  const out = {};
  for (const d of DUR) {
    const atT = {};
    for (const t of tt) atT[t] = interpLog(d, td, base[t]);
    out[d] = {};
    for (const T of RET) {
      out[d][T] = interpLog(T, tt, tt.map((t) => atT[t]));
    }
  }
  return out;
}

function keep4(M) {
  return M.map((r) => r.map((v) => Math.round(v * 10000) / 10000));
}

export default async (req) => {
  try {
    const u = new URL(req.url);
    const lon = Number(u.searchParams.get("lon"));
    const lat = Number(u.searchParams.get("lat"));
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) {
      return json({ error: "missing or invalid lon/lat" }, 400);
    }

    const areaRaw = Number(u.searchParams.get("area"));
    const area = Number.isFinite(areaRaw) && areaRaw > 0 ? areaRaw : null;
    const scenario = u.searchParams.get("scenario") || null;
    const epoch = u.searchParams.get("epoch") || null;

    let climate = null;
    if (scenario || epoch) {
      if (!scenario || !epoch) {
        return json({ error: "unknown climate scenario/epoch" }, 400);
      }
      climate = await fetchJSON(req, "climate.json");
      if (!climate.combos.some((c) =>
        c.scenario === scenario && c.epoch === epoch)) {
        return json({ error: "unknown climate scenario/epoch" }, 400);
      }
    }

    const boundary = await fetchJSON(req, "boundary.json");
    if (!insideGeoJSON(lon, lat, boundary)) {
      return json({ error: "point is outside Sri Lanka" }, 400);
    }

    const meta = await getMeta(req);
    const [x, y] = proj4("EPSG:4326", "EPSG:5235", [lon, lat]);
    const col = Math.trunc((x - meta.xmin) / meta.res);
    const row = Math.trunc((meta.ymax - y) / meta.res);
    const cell = nearestCell(await getIndex(req), meta, row, col);
    if (!cell) {
      return json({ error: "point is outside the 1 km grid" }, 400);
    }

    const chunkNo = Math.floor(cell.rec / meta.chunk_records);
    const local = cell.rec % meta.chunk_records;
    const dv = await getChunk(req, chunkNo);
    const off = local * meta.record_bytes;
    const elev = dv.getFloat32(off + meta.elev_offset, true);

    const facBy = area ? arfFactors(await fetchJSON(req, "arf.json"), area) : null;
    const CF = Array.from({ length: ND }, () => Array(NT).fill(1));
    const CL = Array.from({ length: ND }, () => Array(NT).fill(1));
    const CU = Array.from({ length: ND }, () => Array(NT).fill(1));
    const D = Array.from({ length: ND }, () => Array(NT).fill(0));
    const L = Array.from({ length: ND }, () => Array(NT).fill(0));
    const U = Array.from({ length: ND }, () => Array(NT).fill(0));
    const fm = Array.from({ length: ND }, () => Array(NT).fill(1));

    for (let a = 0; a < ND; a++) {
      for (let b = 0; b < NT; b++) {
        const k = a * NT + b;
        const dep = dv.getFloat32(off + k * 4, true);
        const lo = dv.getUint16(off + NV * 4 + k * 2, true) / meta.ratio_scale;
        const up = dv.getUint16(off + NV * 6 + k * 2, true) / meta.ratio_scale;
        const fac = facBy ? facBy[DUR[a]][RET[b]] : 1;
        let cf = 1;
        let cflo = 1;
        let cfhi = 1;
        if (climate) {
          const v = climate.factors[`${DUR[a]}|${RET[b]}|${scenario}|${epoch}`];
          if (v) { [cf, cflo, cfhi] = v; }
        }
        fm[a][b] = fac;
        CF[a][b] = cf;
        CL[a][b] = cflo;
        CU[a][b] = cfhi;
        D[a][b] = dep * fac * cf;
        L[a][b] = dep * lo * fac * cf;
        U[a][b] = dep * up * fac * cf;
      }
    }
    monotone(D); monotone(L); monotone(U);

    const out = {
      lon, lat,
      elev_m: Math.round(elev * 10) / 10,
      cell: {
        x: Math.round(meta.xmin + (cell.col + 0.5) * meta.res),
        y: Math.round(meta.ymax - (cell.row + 0.5) * meta.res),
      },
      durations: DUR,
      returns: RET,
      depth: D.map((r) => r.map((v) => Math.round(v * 10) / 10)),
      lower: L.map((r) => r.map((v) => Math.round(v * 10) / 10)),
      upper: U.map((r) => r.map((v) => Math.round(v * 10) / 10)),
      intensity: D.map((r, i) => r.map((v) => Math.round((v / DUR[i]) * 100) / 100)),
      lower_intensity: L.map((r, i) =>
        r.map((v) => Math.round((v / DUR[i]) * 100) / 100)),
      upper_intensity: U.map((r, i) =>
        r.map((v) => Math.round((v / DUR[i]) * 100) / 100)),
      area_km2: area,
    };
    if (area) out.arf = keep4(fm);
    if (climate) {
      out.climate = { scenario, epoch };
      out.climate_factor = keep4(CF);
      out.climate_lower = keep4(CL);
      out.climate_upper = keep4(CU);
    }
    return json(out);
  } catch (err) {
    return json({ error: String(err && err.message ? err.message : err) }, 500);
  }
};

export const config = { path: "/api/query" };
