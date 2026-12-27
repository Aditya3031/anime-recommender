// Needs TEST_DATABASE_URL pointing at a throwaway Postgres; skipped without it.
import assert from "node:assert/strict";
import { after, test } from "node:test";

const url = process.env.TEST_DATABASE_URL;
delete process.env.DATABASE_URL_POOLED;
process.env.DATABASE_URL = url ?? "";
const { GET, POST, close } = await import("../api/lists.js");
after(() => close());

let ip = 0;
const post = (body, from = `test-${ip++}`) =>
  POST(new Request("http://x/api/lists", {
    method: "POST",
    headers: { "x-forwarded-for": from },
    body: typeof body === "string" ? body : JSON.stringify(body),
  }));
const get = (id) => GET(new Request(`http://x/api/lists?id=${encodeURIComponent(id)}`));

test("rejects bad input", async () => {
  for (const body of ["nope", "null", {}, { titles: [] }, { titles: ["1"] }, { titles: [1.5] }, { titles: [-1] }, { titles: Array(101).fill(1) }]) {
    assert.equal((await post(body)).status, 400, JSON.stringify(body));
  }
  assert.equal((await get("' OR 1=1 --")).status, 400);
});

test("503 without a database", { skip: Boolean(url) }, async () => {
  assert.equal((await post({ titles: [1] })).status, 503);
});

test("saves, reads back, and reuses the id for the same picks", { skip: !url }, async () => {
  const [a, b] = await Promise.all([post({ titles: [1535, 16498, 1535] }), post({ titles: [16498, 1535] })]);
  assert.equal(a.status, 201);
  const { id } = await a.json();
  assert.equal((await b.json()).id, id);
  assert.deepEqual((await (await get(id)).json()).titles, [1535, 16498]);
  assert.equal((await get("AAAAAAAAAAAA")).status, 404);
});

test("limits repeated saves from one client", { skip: !url }, async () => {
  const codes = [];
  for (let i = 0; i < 21; i++) codes.push((await post({ titles: [i + 1] }, "flood")).status);
  assert.equal(codes.at(-1), 429);
  assert.ok(codes.slice(0, 20).every((c) => c === 201));
});
