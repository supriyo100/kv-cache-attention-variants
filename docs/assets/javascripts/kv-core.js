/* Pure maths behind the Level 0 widgets (K01 naive-vs-cached, K04 roofline-play and
   latency-budget, the memory-hierarchy figure) and the K05-K10 additions (gqa-diversity, the
   allocator and prefix presets). No DOM.
   Browser: window.IEKv. Node: require() (tests/js/kv-core.test.cjs).
   K15 adds the G1-G4 tier list and the recompute-or-load maths (tierChoice, kvprSplit).
   Python mirror: tests/test_kv_track_numbers.py (K01, K04, K05, K09, K10 sections) and
   tests/test_tiers.py (K15, run against src/inference_lab/tiers.py); keep them in sync. */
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

  // K15: the same ladder with Kiely's storage levels (Inference Engineering §5.3.2) marked and the
  // fourth level, networked storage, added. K04 keeps rendering TIERS unchanged.
  const G_LEVEL = { "HBM (the GPU's VRAM)": "G1", "Host DRAM": "G2", "NVMe SSD": "G3" };
  const TIERS_G = TIERS.map((t) => Object.assign({}, t, G_LEVEL[t.name] ? { g: G_LEVEL[t.name] } : {})).concat([
    { name: "Networked storage", where: "another machine", cap: "~10s of TB", bw: "~GB/s", g: "G4" },
  ]);

  // K15. Models for the tier widget: KV bytes per token (BF16/FP16) and active parameters.
  // Same values as src/inference_lab/kv_math.py (tests/test_tiers.py checks them).
  const TIER_MODELS = [
    { id: "toy7b", name: "Toy 7B (GQA, 65,536 B/token)", bpt: 65536, active: 7e9 },
    { id: "llama2-7b", name: "Llama-2-7B (MHA)", bpt: 524288, active: 6.7e9 },
    { id: "llama3-8b", name: "Llama-3-8B (GQA)", bpt: 131072, active: 8e9 },
    { id: "llama3-70b", name: "Llama-3-70B (GQA)", bpt: 327680, active: 70.6e9 },
    { id: "deepseek-v3", name: "DeepSeek-V3 (MLA, 37B active)", bpt: 70272, active: 37e9 },
  ];
  // K15. Bandwidths to the GPU, GB/s: the representative figures of tiers.TIERS.
  const TIER_GBS = [
    { g: "G1", name: "GPU HBM (H100)", gbs: 3350 },
    { g: "G2", name: "CPU DRAM over PCIe Gen5 x16", gbs: 64 },
    { g: "G3", name: "Local NVMe SSD", gbs: 7 },
    { g: "G4", name: "Networked storage", gbs: 2 },
  ];

  // K15. Bring back the KV of `tokens` cached tokens: load it over a gbs GB/s link, or recompute it
  // at peak (2 * active FLOPs per token, linear layers only). Mirrors tiers.load_s_per_token,
  // recompute_s_per_token and crossover_gbs.
  function tierChoice(bpt, active, peakTflops, tokens, gbs) {
    const recPerTok = (2 * active) / (peakTflops * 1e12);          // s per token
    const loadPerTok = bpt / (gbs * 1e9);
    const crossoverGbs = bpt / recPerTok / 1e9;
    const loadS = tokens * loadPerTok, recomputeS = tokens * recPerTok;
    return { kvBytes: bpt * tokens, loadS, recomputeS, crossoverGbs, recPerTok, loadPerTok,
      winner: gbs > crossoverGbs ? "load" : "recompute" };
  }

  // K15. KVPR (simplified): recompute the first r tokens while the other T - r stream in, with r
  // chosen so both finish together: r = T b / (a + b). Mirrors tiers.kvpr_split and pipeline_s.
  function kvprSplit(recPerTok, loadPerTok, tokens) {
    const r = Math.round((tokens * loadPerTok) / (recPerTok + loadPerTok));
    const pipe = (k) => Math.max(k * recPerTok, (tokens - k) * loadPerTok);
    return { r, frac: r / tokens, timeS: pipe(r), loadOnlyS: pipe(0), recomputeOnlyS: pipe(tokens) };
  }

  // K05. softmax of a list of numbers (max-subtracted, so large scores don't overflow).
  function softmax(xs) {
    const m = Math.max(...xs), e = xs.map((x) => Math.exp(x - m)), z = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / z);
  }

  // K05. Grouped-query attention rows. Q: H_q query vectors (one per head, d numbers each).
  // kvHeads: key matrices, one per KV head, each T rows of d numbers. Query head i reads KV head
  // floor(i / g). Returns, per query head, the KV head it read and softmax(q K^T / sqrt(d)).
  function gqaRows(Q, kvHeads, g) {
    if (!(g >= 1) || Q.length % g) throw new Error("group size must divide the number of query heads");
    if (kvHeads.length < Q.length / g) throw new Error("need H_q / g key heads");
    return Q.map((q, i) => {
      const kv = Math.floor(i / g), K = kvHeads[kv], sc = 1 / Math.sqrt(q.length);
      return { kv, row: softmax(K.map((k) => sc * k.reduce((a, kj, j) => a + kj * q[j], 0))) };
    });
  }

  // Foundations page. One query row of scaled dot-product attention. keys: T vectors of d numbers.
  // opts.scale divides by sqrt(d), opts.temp divides again (default 1), opts.visible keeps only the
  // first `visible` keys (a causal mask). Masked keys get score -Infinity and weight 0.
  // Python mirror: src/inference_lab/transformer_basics.py attend (tests/test_transformer_basics.py).
  function attendRow(q, keys, opts) {
    const o = opts || {}, temp = o.temp === undefined ? 1 : o.temp;
    if (!(temp > 0)) throw new Error("temperature must be positive");
    const vis = o.visible === undefined ? keys.length : o.visible;
    const sc = (o.scale ? 1 / Math.sqrt(q.length) : 1) / temp;
    const scores = keys.map((k, j) => (j < vis ? sc * k.reduce((a, kj, i) => a + kj * q[i], 0) : -Infinity));
    return { scores, weights: softmax(scores) };
  }

  // K03/K05. KV bytes = 2 * L * H_kv * d_h * s * tokens.
  function kvBytes(L, Hkv, dh, s, tokens) { return 2 * L * Hkv * dh * s * tokens; }

  // K09. One sequence of T tokens in blocks of B: blocks held, slots reserved, empty slots in the
  // last block (internal fragmentation, always < B).
  function pagedSlots(T, B) {
    const blocks = Math.ceil(T / B);
    return { blocks, slots: blocks * B, waste: blocks * B - T };
  }

  // K10. u users send the same s-token prefix plus q tokens of their own, blocks of B.
  // Only full prefix blocks can be shared; the prefix's partial tail is private (K10 hash rule).
  // running: users still decoding (default all); a shared block's refcount equals running.
  function prefixShare(s, u, q, B, running) {
    const r = running === undefined ? u : running;
    const full = Math.floor(s / B);
    const perUserNo = Math.ceil((s + q) / B);
    const privPerUser = Math.ceil((s - full * B + q) / B);
    const blocksNo = u * perUserNo, blocksShare = full + u * privPerUser;
    return {
      full, perUserNo, privPerUser, blocksNo, blocksShare,
      slotsNo: blocksNo * B, slotsShare: blocksShare * B,
      savedBlocks: blocksNo - blocksShare, refcount: r,
      heldNow: r > 0 ? full + r * privPerUser : 0,     // blocks still pinned by running users
    };
  }

  return { naiveVsCached, roofline, latencyBudget, TIERS, TIERS_G, TIER_MODELS, TIER_GBS, tierChoice, kvprSplit,
    softmax, gqaRows, attendRow, kvBytes, pagedSlots, prefixShare };
});
