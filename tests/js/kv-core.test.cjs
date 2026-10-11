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

// ---- K05-K10 (Task 8c). Python mirror: tests/test_kv_track_numbers.py test_k05_* .. test_k10_*
const GQA_Q = [[1, 0], [0, 1], [1, 1], [-1, 0.5]];
const GQA_K = [
  [[1, 0], [0, 1], [0.5, 0.5]],
  [[0, 1], [1, 0], [-1, 1]],
  [[1, 1], [1, -1], [0, 1]],
  [[-1, 0], [0, -1], [1, 0]],
];

test("K05 gqa-diversity: four heads sharing one K give four different rows", () => {
  const rows = C.gqaRows(GQA_Q, GQA_K, 4);            // MQA: g = H_q = 4
  assert.deepEqual(rows.map((r) => r.kv), [0, 0, 0, 0]);
  for (const r of rows) assert.ok(Math.abs(r.row.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const key = rows.map((r) => r.row.map((v) => v.toFixed(3)).join(","));
  assert.equal(new Set(key).size, 4);
  assert.deepEqual(rows[0].row.map((v) => +v.toFixed(3)), [0.456, 0.225, 0.32]);
  assert.deepEqual(rows[2].row.map((v) => +v.toFixed(3)), [0.333, 0.333, 0.333]);
  assert.deepEqual(C.gqaRows(GQA_Q, GQA_K, 2).map((r) => r.kv), [0, 0, 1, 1]);
  assert.deepEqual(C.gqaRows(GQA_Q, GQA_K, 1).map((r) => r.kv), [0, 1, 2, 3]);
  assert.throws(() => C.gqaRows(GQA_Q, GQA_K, 3));
});

test("K05 sharing ratio r on the toy 7B at 100K: 26.2 / 13.1 / 6.55 / 3.28 / 0.82 GB", () => {
  const gb = [1, 2, 4, 8, 32].map((r) => +(C.kvBytes(32, 32 / r, 64, 2, 100000) / 1e9).toFixed(2));
  assert.deepEqual(gb, [26.21, 13.11, 6.55, 3.28, 0.82]);
});

test("K09 allocator preset: B = 16, 18 tokens -> 2 blocks, 32 slots, 14 empty", () => {
  assert.deepEqual(C.pagedSlots(18, 16), { blocks: 2, slots: 32, waste: 14 });
  assert.equal(C.pagedSlots(17, 16).waste, 15);
  assert.equal(C.pagedSlots(32, 16).waste, 0);
});

test("K10 prefix preset: 3 users x (100 shared + 50 own) -> 450 vs 250 slots", () => {
  const r = C.prefixShare(100, 3, 50, 10);
  assert.equal(r.slotsNo, 450);
  assert.equal(r.slotsShare, 250);
  assert.equal(r.slotsNo - r.slotsShare, 200);
  assert.deepEqual([3, 2, 1, 0].map((k) => C.prefixShare(100, 3, 50, 10, k).heldNow), [25, 20, 15, 0]);
  // the page's 50-user case is unchanged: 6,900 vs 775 blocks of 16
  const big = C.prefixShare(2000, 50, 200, 16);
  assert.deepEqual([big.blocksNo, big.blocksShare], [6900, 775]);
});

// ---- K15 (Task 9). Python mirror: tests/test_tiers.py runs these functions against tiers.py.
const byId = (id) => C.TIER_MODELS.find((m) => m.id === id);

test("K15 crossover bandwidth on an H100: 38.7 / 8.1 / 2.3 / 0.94 GB/s", () => {
  const x = (id) => C.tierChoice(byId(id).bpt, byId(id).active, 989, 1, 1).crossoverGbs;
  assert.equal(x("llama2-7b").toFixed(1), "38.7");
  assert.equal(x("llama3-8b").toFixed(1), "8.1");
  assert.equal(x("llama3-70b").toFixed(1), "2.3");
  assert.equal(x("deepseek-v3").toFixed(2), "0.94");
  assert.equal(x("toy7b").toFixed(2), "4.63");
});

test("K15 toy 100K over PCIe Gen5: 6.55 GB, 102 ms to load, 1.42 s to recompute", () => {
  const r = C.tierChoice(65536, 7e9, 989, 100000, 64);
  assert.equal(r.kvBytes, 6553600000);
  assert.equal(Math.round(r.loadS * 1000), 102);
  assert.equal(r.loadS.toFixed(4), "0.1024");
  assert.equal(r.recomputeS.toFixed(2), "1.42");
  assert.equal(r.winner, "load");
  assert.equal(C.tierChoice(65536, 7e9, 989, 100000, 2).winner, "recompute");   // G4
  assert.equal(C.tierChoice(65536, 7e9, 989, 100000, 7).winner, "load");        // G3
});

test("K15 KVPR split, Llama-3-8B, 32K tokens over PCIe: 3,682 recomputed (11.2 %)", () => {
  const m = byId("llama3-8b"), r = C.tierChoice(m.bpt, m.active, 989, 32768, 64);
  const k = C.kvprSplit(r.recPerTok, r.loadPerTok, 32768);
  assert.equal(k.r, 3682);
  assert.equal((100 * k.frac).toFixed(1), "11.2");
  assert.equal((k.timeS * 1e3).toFixed(1), "59.6");
  assert.equal((k.loadOnlyS * 1e3).toFixed(1), "67.1");
  assert.ok(k.timeS <= k.loadOnlyS && k.timeS <= k.recomputeOnlyS);
});

test("K15 tier list: K04's six rows unchanged, G1-G4 marked, networked storage added", () => {
  assert.equal(C.TIERS.length, 6);
  assert.equal(C.TIERS_G.length, 7);
  assert.deepEqual(C.TIERS_G.filter((t) => t.g).map((t) => t.g), ["G1", "G2", "G3", "G4"]);
  assert.equal(C.TIERS.some((t) => "g" in t), false);
  assert.deepEqual(C.TIER_GBS.map((t) => t.gbs), [3350, 64, 7, 2]);
});

test("Foundations: attendRow matches the worked example and the attention lab", () => {
  const K = [[2, 0, 0, 0], [2, 2, 0, 0], [0, 2, 2, 0]];
  const r3 = (xs) => xs.map((x) => Math.round(x * 1000) / 1000);
  let r = C.attendRow([0, 2, 0, 2], K, { scale: true, visible: 2 });
  assert.deepEqual(r.scores, [0, 2, -Infinity]);
  assert.deepEqual(r3(r.weights), [0.119, 0.881, 0]);
  r = C.attendRow([2, 2, 0, 0], K, { scale: true });
  assert.deepEqual(r3(r.weights), [0.107, 0.787, 0.107]);
  r = C.attendRow([2, 0, 0, 0], K, { scale: true });                 // no mask: "Time" reads ahead
  assert.deepEqual(r3(r.weights), [0.468, 0.468, 0.063]);
  assert.deepEqual(r3(C.softmax([2, 10, 3])), [0, 0.999, 0.001]);    // why divide by sqrt(d_k)
  assert.deepEqual(r3(C.softmax([2 / 8, 10 / 8, 3 / 8])), [0.206, 0.56, 0.234]);
  // temperature 2 halves every score; a huge temperature flattens toward uniform
  r = C.attendRow([2, 2, 0, 0], K, { scale: true, temp: 2 });
  assert.deepEqual(r.scores, [1, 2, 1]);
  const flat = C.attendRow([2, 2, 0, 0], K, { scale: true, temp: 1e6 }).weights;
  flat.forEach((w) => assert.ok(Math.abs(w - 1 / 3) < 1e-5));
  assert.throws(() => C.attendRow([1], [[1]], { temp: 0 }));
});
