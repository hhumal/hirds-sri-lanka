import { fetchJSON, json } from "../lib/store.mjs";

export default async (req) => {
  try {
    const u = new URL(req.url);
    const duration = Number(u.searchParams.get("duration"));
    const T = Number(u.searchParams.get("T"));
    const scenario = u.searchParams.get("scenario") || "";
    const epoch = u.searchParams.get("epoch") || "";
    if (!Number.isFinite(duration) || !Number.isFinite(T)) {
      return json({ error: "missing duration/T" }, 400);
    }
    if ((scenario && !epoch) || (!scenario && epoch)) {
      return json({ error: "unknown climate scenario/epoch" }, 400);
    }
    const metas = await fetchJSON(req, "surface_meta.json");
    const meta = metas[`${duration}|${T}|${scenario}|${epoch}`];
    if (!meta) return json({ error: "unknown surface" }, 400);
    return json(meta);
  } catch (err) {
    return json({ error: String(err && err.message ? err.message : err) }, 500);
  }
};

export const config = { path: "/api/surface" };
