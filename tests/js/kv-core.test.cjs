// tests/js/kv-core.test.cjs — pins the numbers the Level 0 widgets print (K01, K04)
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const C = require(path.join(__dirname, "../../docs/assets/javascripts/kv-core.js"));

test("K01: naive rows from a 1-token prompt are n(n+1)/2", () => {
  const want = { 8: 36, 32: 528, 128: 8256, 256: 32896 };
  for (const [n, rows] of Object.entries(want)) {
    const r = C.naiveVsCached(1, +n);
    assert.equal(r.naiveRows, rows);
    assert.equal(r.cachedRows, +n);
    assert.equal(r.keyReads, rows);              // the cache does not cut attention reads
  }
  assert.equal(C.naiveVsCached(1, 8).naiveScores, 120);   // tetrahedral: 8*9*10/6
});

test("K01: page table and check-yourself counts", () => {
  assert.deepEqual([C.naiveVsCached(4, 6).naiveRows, C.naiveVsCached(4, 6).cachedRows], [39, 9]);
  assert.deepEqual([C.naiveVsCached(1000, 1000).naiveRows, C.naiveVsCached(1000, 1000).cachedRows], [1499500, 1999]);
  assert.deepEqual([C.naiveVsCached(10, 5).naiveRows, C.naiveVsCached(10, 5).cachedRows], [60, 14]);
});

test("K04 roofline presets", () => {
  let r = C.roofline(1000, 500, 10);
  assert.equal(r.ridge, 2000);
  assert.equal(r.attainable, 5);
  assert.equal(r.bound, "memory");
  assert.equal(C.roofline(1000, 500, 100).attainable, 50);
  assert.equal(C.roofline(1000, 500, 500).attainable, 250);
  r = C.roofline(100, 500, 10, 4.5);
  assert.equal(r.ridge, 200);
  assert.equal(r.attainable, 5);
  assert.equal(r.pctPeak, 5);
  assert.ok(Math.abs(r.achievedPctPeak - 4.5) < 1e-9);
  assert.ok(Math.abs(r.achievedPctRoof - 90) < 1e-9);
  assert.equal(C.roofline(100, 500, 20).attainable, 10);
  assert.equal(C.roofline(100, 500, 200).bound, "balanced");
  assert.equal(C.roofline(100, 500, 500).attainable, 100);
  assert.equal(C.roofline(100, 500, 500).bound, "compute");
  r = C.roofline(989, 3350, 1.1);
  assert.equal(Math.round(r.ridge), 295);
  assert.equal(r.attainable.toFixed(3), "3.685");
  assert.equal(r.bound, "memory");
});

test("K04 latency budget: TTFT = queue + prefill, E2E = TTFT + (N - 1) TPOT", () => {
  assert.equal(C.latencyBudget(0, 500, 25, 200).ttft, 500);
  assert.equal(C.latencyBudget(0, 500, 25, 200).e2e, 5475);
  assert.equal(C.latencyBudget(0, 500, 25, 100).e2e, 2975);
  assert.equal(C.latencyBudget(0, 500, 25, 100).tps, 40);
  assert.equal(C.latencyBudget(0, 0, 30, 101).e2e, 3000);   // 30 ms/token: 100 more tokens = 3 s
  assert.equal(C.latencyBudget(200, 300, 20, 1).ttft, 500);  // queue counted once, inside TTFT
  assert.equal(C.latencyBudget(200, 300, 20, 1).e2e, 500);   // one token: no decode gaps
  assert.equal(C.latencyBudget(200, 300, 20, 11).e2e, 700);
  assert.ok(Number.isNaN(C.latencyBudget(0, 0, 25, 1).overallTps));   // e2e 0: shown as "–"
});

test("memory tiers are listed fastest first", () => {
  assert.equal(C.TIERS.length, 6);
  assert.equal(C.TIERS[2].name.startsWith("HBM"), true);
});
