// tests/js/progress-core.test.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const P = require(path.join(__dirname, "../../docs/assets/javascripts/progress-core.js"));

const CUR = {
  modules: [
    { id: "K00", status: "published", prereqs: [], objectives: ["a", "b"] },
    { id: "K01", status: "published", prereqs: ["K00"], objectives: ["a", "b", "c"] },
    { id: "K02", status: "published", prereqs: ["K01"], objectives: ["a", "b"] },
    { id: "K03", status: "planned", prereqs: ["K02"], objectives: ["a", "b"] },
  ],
};

test("parse tolerates missing, corrupt and foreign data", () => {
  assert.deepEqual(P.parse(null), P.empty());
  assert.deepEqual(P.parse("{not json"), P.empty());
  assert.deepEqual(P.parse('{"v":2,"done":{"K00":"2026-01-01"}}'), P.empty());
  const p = P.parse('{"v":1,"done":{"K00":"2026-01-01","bogus":"x","K01":5},"objectives":{"K01":[1,0,"y"],"zz":[true]}}');
  assert.deepEqual(p.done, { K00: "2026-01-01" });
  assert.deepEqual(p.objectives, { K01: [true, false, true] });
});

test("states: ready, early, done, planned", () => {
  let p = P.empty();
  assert.equal(P.moduleState(CUR, p, "K00"), "ready");
  assert.equal(P.moduleState(CUR, p, "K01"), "early");
  assert.equal(P.moduleState(CUR, p, "K03"), "planned");
  p = P.setDone(p, "K00", true, "2026-10-10");
  assert.equal(P.moduleState(CUR, p, "K00"), "done");
  assert.equal(P.moduleState(CUR, p, "K01"), "ready");
  assert.throws(() => P.moduleState(CUR, p, "K99"));
});

test("nextModule prefers the first ready module, even after an early completion", () => {
  let p = P.setDone(P.empty(), "K02", true, "2026-10-10");   // done early
  assert.equal(P.nextModule(CUR, p).id, "K00");
  p = P.setDone(p, "K00", true, "2026-10-10");
  assert.equal(P.nextModule(CUR, p).id, "K01");
  p = P.setDone(p, "K01", true, "2026-10-10");
  assert.equal(P.nextModule(CUR, p), null);                  // K03 is only planned
});

test("percent counts published modules only and ignores stale ids", () => {
  let p = P.parse('{"v":1,"done":{"K00":"2026-01-01","K42":"2026-01-01"},"objectives":{}}');
  assert.equal(P.percent(CUR, p), 33);                       // 1 of 3 published
  p = P.setDone(p, "K03", true, "2026-10-10");               // planned: not counted
  assert.equal(P.percent(CUR, p), 33);
  assert.equal(P.percent({ modules: [] }, p), 0);
});

test("toggleObjective and setDone are pure", () => {
  const a = P.empty();
  const b = P.toggleObjective(a, "K01", 1, 3);
  assert.deepEqual(a, P.empty());
  assert.deepEqual(b.objectives.K01, [false, true, false]);
  assert.deepEqual(P.toggleObjective(b, "K01", 1, 3).objectives.K01, [false, false, false]);
  const c = P.setDone(b, "K01", true, "2026-10-10");
  assert.equal(c.done.K01, "2026-10-10");
  assert.equal(P.setDone(c, "K01", false, "2026-10-11").done.K01, undefined);
});

test("merge keeps the earliest completion date and ORs objectives", () => {
  const a = { v: 1, done: { K00: "2026-03-01" }, objectives: { K01: [true, false, false] } };
  const b = { v: 1, done: { K00: "2026-02-01", K01: "2026-04-01" }, objectives: { K01: [false, false, true] } };
  const m = P.merge(a, b);
  assert.deepEqual(m.done, { K00: "2026-02-01", K01: "2026-04-01" });
  assert.deepEqual(m.objectives.K01, [true, false, true]);
});

test("the real curriculum starts at K00", () => {
  const real = require(path.join(__dirname, "../../docs/assets/data/curriculum.json"));
  const ids = real.modules.map((m) => m.id);
  assert.equal(ids[0], "K00");
  const anyPublished = real.modules.some((m) => m.status === "published");
  if (anyPublished) assert.equal(P.nextModule(real, P.empty()).id, "K00");
});
