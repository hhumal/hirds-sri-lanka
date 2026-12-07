const jsonCache = new Map();
let dataBase = null;

function base(req) {
  if (!dataBase) dataBase = new URL("/data/", req.url).href;
  return dataBase;
}

export async function fetchJSON(req, name) {
  if (!jsonCache.has(name)) {
    const res = await fetch(new URL(name, base(req)));
    if (!res.ok) throw new Error(`data ${name}: HTTP ${res.status}`);
    jsonCache.set(name, await res.json());
  }
  return jsonCache.get(name);
}

export async function fetchBuffer(req, path) {
  const res = await fetch(new URL(path, base(req)));
  if (!res.ok) throw new Error(`data ${path}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

export function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

export function pointInRing(lon, lat, ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (((yi > lat) !== (yj > lat)) &&
        lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function pointInGeometry(lon, lat, geom) {
  const polys = geom.type === "Polygon" ? [geom.coordinates]
    : geom.type === "MultiPolygon" ? geom.coordinates : [];
  return polys.some((rings) => pointInRing(lon, lat, rings[0]) &&
    !rings.slice(1).some((hole) => pointInRing(lon, lat, hole)));
}

export function insideGeoJSON(lon, lat, fc) {
  return (fc.features || []).some((f) => f.geometry &&
    pointInGeometry(lon, lat, f.geometry));
}

export function interpLog(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 0;
  while (i < xs.length - 2 && x > xs[i + 1]) i++;
  const t = (Math.log(x) - Math.log(xs[i])) /
    (Math.log(xs[i + 1]) - Math.log(xs[i]));
  return ys[i] + t * (ys[i + 1] - ys[i]);
}
