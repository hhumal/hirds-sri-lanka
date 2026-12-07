import { fetchJSON, json } from "../lib/store.mjs";

const DUR = [1, 2, 3, 6, 12, 24, 48, 72, 96, 120];

export default async (req) => {
  try {
    const u = new URL(req.url);
    const duration = Number(u.searchParams.get("duration"));
    const T = Number(u.searchParams.get("T"));
    if (!Number.isFinite(duration) || !Number.isFinite(T)) {
      return json({ error: "missing duration/T" }, 400);
    }
    const near = DUR.reduce((a, b) =>
      Math.abs(b - duration) < Math.abs(a - duration) ? b : a);
    const arf = await fetchJSON(req, "arf.json");
    const curve = arf.curves[`${near}|${T}`];
    if (!curve) return json({ error: "unknown ARF duration/return period" }, 400);
    return json(curve);
  } catch (err) {
    return json({ error: String(err && err.message ? err.message : err) }, 500);
  }
};

export const config = { path: "/api/arf" };
