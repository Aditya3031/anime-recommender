/**
 * /api/lists — save a set of picked titles and get a short link to it.
 *
 *   POST { titles: [16498, 1535] }  →  { id }
 *   GET  ?id=…                      →  { titles }
 *
 * Titles are MyAnimeList ids. The list id is a hash of its titles, so saving
 * the same picks twice gives the same link instead of another row, and a list
 * can never change after it has been shared. Nothing about the visitor is stored.
 */
import { createHash } from "node:crypto";
import pg from "pg";

const MAX_TITLES = 100;
const MAX_BODY = 4_000;
const SAVES_PER_MINUTE = 20;

let pool;
let schema;
const databaseUrl = () => process.env.DATABASE_URL_POOLED || process.env.DATABASE_URL || "";

async function query(text, params) {
  if (!pool) {
    pool = new pg.Pool({ connectionString: databaseUrl(), max: 2, idleTimeoutMillis: 10_000, connectionTimeoutMillis: 8_000 });
    pool.on("error", (err) => console.error("[db] idle connection error", err.message));
  }
  // One multi-statement query is one transaction, so the lock covers the CREATE.
  schema ??= pool
    .query(`SELECT pg_advisory_xact_lock(727003);
            CREATE TABLE IF NOT EXISTS lists (
              id         text PRIMARY KEY,
              titles     integer[] NOT NULL,
              created_at timestamptz NOT NULL DEFAULT now()
            )`)
    .catch((err) => {
      schema = undefined; // retry on the next request
      throw err;
    });
  await schema;
  return (await pool.query(text, params)).rows;
}

const json = (body, status = 200, headers = {}) =>
  Response.json(body, { status, headers: { "Cache-Control": "no-store", ...headers } });

async function guarded(work) {
  if (!databaseUrl()) return json({ error: "Saved lists are not set up on this server." }, 503);
  try {
    return await work();
  } catch (err) {
    console.error("[lists] database error", err.message);
    return json({ error: "The database is unavailable. Try again in a moment." }, 503);
  }
}

// In memory, so per server instance: enough to stop one script flooding the table.
const saves = new Map();
function limited(req) {
  const ip = (req.headers.get("x-forwarded-for") ?? "local").split(",")[0].trim();
  const now = Date.now();
  const recent = (saves.get(ip) ?? []).filter((t) => now - t < 60_000);
  if (recent.length >= SAVES_PER_MINUTE) return true;
  if (saves.size > 5_000) saves.clear();
  saves.set(ip, [...recent, now]);
  return false;
}

export async function POST(req) {
  if (limited(req)) return json({ error: "Too many saves. Try again in a minute." }, 429, { "Retry-After": "60" });
  let titles;
  try {
    const text = await req.text();
    if (text.length > MAX_BODY) return json({ error: "Request too large." }, 413);
    titles = JSON.parse(text)?.titles;
  } catch {
    return json({ error: "Invalid JSON." }, 400);
  }
  if (!Array.isArray(titles) || !titles.length || titles.length > MAX_TITLES ||
      !titles.every((t) => Number.isInteger(t) && t > 0 && t < 10_000_000)) {
    return json({ error: `titles must be 1 to ${MAX_TITLES} MyAnimeList ids.` }, 400);
  }
  titles = [...new Set(titles)].sort((a, b) => a - b);
  const id = createHash("sha256").update(titles.join(",")).digest("base64url").slice(0, 12);
  return guarded(async () => {
    await query("INSERT INTO lists (id, titles) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING", [id, titles]);
    return json({ id }, 201);
  });
}

export async function GET(req) {
  const id = new URL(req.url, "http://localhost").searchParams.get("id") ?? "";
  if (!/^[\w-]{12}$/.test(id)) return json({ error: "Invalid list id." }, 400);
  return guarded(async () => {
    const [row] = await query("SELECT titles FROM lists WHERE id = $1", [id]);
    if (!row) return json({ error: "That list doesn't exist." }, 404);
    return json({ titles: row.titles }, 200, { "Cache-Control": "public, max-age=3600" });
  });
}

/** For tests: close the pool so the process can exit. */
export const close = () => pool?.end();
