import { fetchJSON, json } from "../lib/store.mjs";

function interpLinear(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 0;
  while (i < xs.length - 2 && x > xs[i + 1]) i++;
  const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
  return ys[i] + t * (ys[i + 1] - ys[i]);
}

function meta(rows) {
  const durations = {};
  for (const r of rows) {
    if (!durations[r.season]) durations[r.season] = new Set();
    durations[r.season].add(r.duration_h);
  }
  const out = {};
  for (const [season, set] of Object.entries(durations)) {
    out[season] = [...set].sort((a, b) => a - b);
  }
  return {
    seasons: Object.keys(out).sort(),
    durations: out,
    patterns: [...new Set(rows.map((r) => r.pattern))].sort((a, b) => a - b),
    min_h: 1,
    max_h: Object.fromEntries(
      Object.entries(out).map(([s, v]) => [s, Math.max(...v)])),
    arbitrary: true,
  };
}

function data(rows, season, duration, pattern) {
  const sub = rows.filter((r) =>
    r.season === season && r.pattern === pattern);
  const avail = [...new Set(sub.map((r) => r.duration_h))]
    .sort((a, b) => a - b);
  if (!avail.length || duration < 1 || duration > Math.max(...avail)) {
    return null;
  }
  const near = avail.reduce((a, b) =>
    Math.abs(b - duration) < Math.abs(a - duration) ? b : a);
  const nearRows = sub.filter((r) => r.duration_h === near)
    .sort((a, b) => a.hour - b.hour);
  const nEvents = nearRows[0].n_events;
  const peak = nearRows[0].peak_share;

  if (duration === 1) {
    return {
      season, duration_h: 1, pattern,
      hours: [1], fraction: [1], cum_pct: [100],
      peak_share: Math.round(peak * 10000) / 10000,
      n_events: nEvents,
      basis: "single hourly interval",
      interpolated: false,
    };
  }

  const curve = (dur) => {
    const x = sub.filter((r) => r.duration_h === dur)
      .sort((a, b) => a.hour - b.hour);
    return {
      t: x.map((r) => r.hour / dur),
      c: x.map((r) => r.cum),
    };
  };

  const t = Array.from({ length: duration }, (_, i) => (i + 1) / duration);
  let c;
  let basis;
  let interpolated;
  if (avail.includes(duration)) {
    c = curve(duration).c;
    basis = "tabulated";
    interpolated = false;
  } else if (duration < avail[0]) {
    const c0 = curve(avail[0]);
    c = t.map((x) => interpLinear(x, c0.t, c0.c));
    basis = `${avail[0]} h shape rescaled`;
    interpolated = true;
  } else {
    const d1 = Math.max(...avail.filter((a) => a < duration));
    const d2 = Math.min(...avail.filter((a) => a > duration));
    const c1 = curve(d1);
    const c2 = curve(d2);
    const r1 = t.map((x) => interpLinear(x, c1.t, c1.c));
    const r2 = t.map((x) => interpLinear(x, c2.t, c2.c));
    const w = (Math.log(duration) - Math.log(d1)) /
      (Math.log(d2) - Math.log(d1));
    c = r1.map((v, i) => (1 - w) * v + w * r2[i]);
    basis = `interpolated ${d1}-${d2} h`;
    interpolated = true;
  }

  for (let i = 1; i < c.length; i++) c[i] = Math.max(c[i], c[i - 1]);
  const last = c[c.length - 1];
  c = c.map((v) => (v / last) * 100);
  let frac = c.map((v, i) => Math.max(v - (i ? c[i - 1] : 0), 0) / 100);
  const sum = frac.reduce((a, b) => a + b, 0);
  frac = frac.map((v) => v / sum);

  return {
    season, duration_h: duration, pattern,
    hours: Array.from({ length: duration }, (_, i) => i + 1),
    fraction: frac.map((v) => Math.round(v * 1e6) / 1e6),
    cum_pct: c.map((v) => Math.round(v * 1000) / 1000),
    peak_share: Math.round(peak * 10000) / 10000,
    n_events: nEvents,
    basis,
    interpolated,
  };
}

export default async (req) => {
  try {
    const u = new URL(req.url);
    const rows = await fetchJSON(req, "patterns.json");
    if (![...u.searchParams.keys()].length) return json(meta(rows));
    const season = (u.searchParams.get("season") || "").toUpperCase();
    const duration = Number(u.searchParams.get("duration"));
    const pattern = Number(u.searchParams.get("pattern"));
    const out = data(rows, season, duration, pattern);
    if (!out) return json({ error: "no pattern for that combination" }, 404);
    return json(out);
  } catch (err) {
    return json({ error: String(err && err.message ? err.message : err) }, 500);
  }
};

export const config = { path: "/api/patterns" };
