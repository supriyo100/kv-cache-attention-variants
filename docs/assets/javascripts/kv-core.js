/* Pure maths behind the Level 0 widgets (K01 naive-vs-cached, K04 roofline-play and
   latency-budget, the memory-hierarchy figure). No DOM.
   Browser: window.IEKv. Node: require() (tests/js/kv-core.test.cjs).
   Python mirror: tests/test_kv_track_numbers.py (K01, K04 sections); keep them in sync. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.IEKv = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // K01. Prompt of P tokens, N generated tokens; step i (0-based) holds P + i tokens.
  // naiveRows: K/V rows computed when every step re-feeds the whole sequence.
  // cachedRows: prefill P rows, then one row per fed token (the last token is never fed).
  // keyReads: keys the newest query reads, summed over steps. The cache does not change this.
  // naiveScores: causal query-key pairs computed when every step re-runs all queries.
  function naiveVsCached(P, N) {
    let naiveScores = 0;
    for (let i = 0; i < N; i++) { const m = P + i; naiveScores += (m * (m + 1)) / 2; }
    const naiveRows = N * P + (N * (N - 1)) / 2;
    return { naiveRows, cachedRows: P + N - 1, keyReads: naiveRows, naiveScores };
  }

  // K04. peak in TFLOP/s, bandwidth in GB/s, intensity in FLOP per byte, achieved in TFLOP/s (optional).
  function roofline(peakTflops, bwGBs, intensity, achievedTflops) {
    const ridge = (peakTflops * 1000) / bwGBs;                     // FLOP per byte
    const memRoof = (intensity * bwGBs) / 1000;                    // TFLOP/s the bus allows
    const attainable = Math.min(peakTflops, memRoof);
    const bound = intensity < ridge ? "memory" : intensity > ridge ? "compute" : "balanced";
    const out = { ridge, attainable, pctPeak: (100 * attainable) / peakTflops, bound };
    if (achievedTflops !== undefined && achievedTflops !== null && achievedTflops > 0) {
      out.achievedPctPeak = (100 * achievedTflops) / peakTflops;
      out.achievedPctRoof = (100 * achievedTflops) / attainable;
    }
    return out;
  }

  // K04. TTFT runs from arrival to the first token: queue + prefill (the first token comes from
  // the prefill's logits). E2E = TTFT + (N - 1) * TPOT. TPS is one stream's rate, 1000 / TPOT.
  // overallTps is N / E2E, NaN when E2E is 0 (shown as "–").
  function latencyBudget(queueMs, prefillMs, tpotMs, nOut) {
    const ttft = queueMs + prefillMs;
    const e2e = ttft + Math.max(0, nOut - 1) * tpotMs;
    return { ttft, e2e, tps: 1000 / tpotMs, overallTps: e2e > 0 ? (1000 * nOut) / e2e : NaN };
  }

  // K04 figure, reusable (K15): order-of-magnitude, typical datacenter-GPU values, fastest first.
  // "link" tiers are buses rather than storage.
  const TIERS = [
    { name: "Registers + SRAM", where: "on each SM", cap: "~10s of MB in total", bw: "~10s of TB/s" },
    { name: "L2 cache", where: "on chip", cap: "~10s of MB", bw: "~10 TB/s" },
    { name: "HBM (the GPU's VRAM)", where: "next to the chip", cap: "~10s to 100s of GB", bw: "a few TB/s" },
    { name: "PCIe / NVLink", where: "GPU to host or GPU", cap: "a link, not storage", bw: "~10s to 100s of GB/s", link: true },
    { name: "Host DRAM", where: "CPU memory", cap: "~100s of GB to TBs", bw: "~100 GB/s" },
    { name: "NVMe SSD", where: "local disk", cap: "~TBs", bw: "a few GB/s" },
  ];

  return { naiveVsCached, roofline, latencyBudget, TIERS };
});
