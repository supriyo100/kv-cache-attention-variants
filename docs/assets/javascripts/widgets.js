/* Interactive widgets for the Inference Engineering site. No dependencies.
   Mount points: <div data-widget="NAME"></div>. Formulas mirror src/inference_lab
   (kv_math.py, paged.py, prefix.py, specdec.py); keep them in sync. */
(function () {
  "use strict";

  const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";
  const KV = (typeof window !== "undefined" && window.IEKv) || null;  // kv-core.js (pure maths, tested)

  // ---------------------------------------------------------------- helpers
  function el(tag, attrs, children) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") n.textContent = v;
      else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    (children || []).forEach((c) => n.appendChild(typeof c === "string" ? document.createTextNode(c) : c));
    return n;
  }
  function svg(tag, attrs) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    return n;
  }
  function bytes(n) {
    const u = ["B", "KiB", "MiB", "GiB", "TiB"];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return (n >= 100 ? n.toFixed(0) : n >= 10 ? n.toFixed(1) : n.toFixed(2)) + " " + u[i];
  }
  function fmt(n, d) { return Number(n).toLocaleString(undefined, { maximumFractionDigits: d === undefined ? 0 : d }); }
  function field(label, input) { return el("label", {}, [label, input]); }
  function num(value, min, max, step) {
    return el("input", { type: "number", value: value, min: min, max: max, step: step || 1, inputmode: "numeric" });
  }
  function select(options, value) {
    const s = el("select");
    options.forEach(([v, t]) => { const o = el("option", { value: v, text: t }); if (v === value) o.selected = true; s.appendChild(o); });
    return s;
  }
  // "W^UK_i^T", "10000^(-2(i-1)/d)", "d_h" -> HTML with <sup>/<sub>; input is our own static text
  function supify(t) {
    return t.replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/\^\(((?:[^()]|\([^()]*\))*)\)/g, "<sup>$1</sup>")
      .replace(/\^([A-Z⊤]+)/g, "<sup>$1</sup>")
      .replace(/_([a-z])(?![a-z])/g, "<sub>$1</sub>");
  }
  function frame(title, intro) {
    const w = el("div", { class: "ie-widget" });
    w.appendChild(el("h4", { text: title }));
    if (intro) w.appendChild(el("p", { html: supify(intro), style: "margin:0 0 .7rem;color:var(--ie-ink-2)" }));
    return w;
  }
  function stat(label) { const b = el("b", { text: "–" }); return [el("div", {}, [b, label]), b]; }

  // ---------------------------------------------------------------- data (kv_math.py)
  const DTYPE = { fp32: 4, bf16: 2, fp16: 2, fp8: 1, int8: 1, int4: 0.5 };
  const MODELS = {
    "Llama-3-8B": { L: 32, Hq: 32, Hkv: 8, dh: 128, P: 8.0e9, A: 8.0e9, att: "gqa" },
    "Llama-3-70B": { L: 80, Hq: 64, Hkv: 8, dh: 128, P: 70.6e9, A: 70.6e9, att: "gqa" },
    "Llama-2-7B": { L: 32, Hq: 32, Hkv: 32, dh: 128, P: 6.7e9, A: 6.7e9, att: "mha" },
    "DeepSeek-V3": { L: 61, Hq: 128, Hkv: 128, dh: 128, P: 671e9, A: 37e9, att: "mla", dc: 512, dr: 64 },
    // K03 worked example (tests/test_kv_track_numbers.py): 65,536 B/token, 100K tokens = 6.55 GB = 6.10 GiB
    "Toy 7B: L32, H_kv 8, d_h 64, FP16, 100K, A100 40GB": { L: 32, Hq: 32, Hkv: 8, dh: 64, P: 7e9, A: 7e9, att: "gqa",
      ctx: 100000, batch: 1, dtype: "bf16", gpu: "A100 40GB SXM" },
  };
  const GPUS = {
    "H100 SXM": { hbm: 80, bw: 3.35, tf: 989 },
    "H200 SXM": { hbm: 141, bw: 4.8, tf: 989 },
    "A100 80GB SXM": { hbm: 80, bw: 2.039, tf: 312 },
    "A100 40GB SXM": { hbm: 40, bw: 1.555, tf: 312 },
    "B200": { hbm: 180, bw: 8.0, tf: 2250 },
  };
  function kvPerToken(c, dtype) {
    const s = DTYPE[dtype];
    if (c.att === "mla") return c.L * (c.dc + c.dr) * s;
    const h = c.att === "mha" ? c.Hq : c.att === "mqa" ? 1 : c.Hkv;
    return c.L * 2 * h * c.dh * s;
  }

  // ---------------------------------------------------------------- KV calculator
  function kvcalc(root) {
    const w = frame("KV cache calculator",
      "Bytes per token = L × 2 × H_kv × d_h × s (MLA: L × (d_c + d_R) × s). Pick a preset or edit any field.");
    const preset = select(Object.keys(MODELS).map((k) => [k, k]).concat([["custom", "Custom"]]), "Llama-3-8B");
    const att = select([["mha", "MHA"], ["gqa", "GQA"], ["mqa", "MQA"], ["mla", "MLA"]], "gqa");
    const L = num(32, 1, 256), Hq = num(32, 1, 256), Hkv = num(8, 1, 256), dh = num(128, 16, 512, 8);
    const dc = num(512, 64, 4096, 64), dr = num(64, 0, 256, 16);
    const ctx = num(32768, 1, 2097152, 1024), batch = num(8, 1, 4096);
    const dtype = select([["bf16", "BF16 / FP16"], ["fp8", "FP8"], ["int8", "INT8"], ["int4", "INT4"], ["fp32", "FP32"]], "bf16");
    const wdtype = select([["bf16", "BF16"], ["fp8", "FP8"], ["int4", "INT4"]], "bf16");
    const gpu = select(Object.keys(GPUS).map((k) => [k, k]), "H100 SXM");
    const ngpu = num(1, 1, 64);
    const P = num(8, 0.1, 2000, 0.1), A = num(8, 0.1, 2000, 0.1);
    const mlaRow = el("div", { class: "row" }, [field("Latent width d_c", dc), field("RoPE key width d_R", dr)]);
    w.appendChild(el("div", { class: "row" }, [field("Model", preset), field("Attention", att), field("Layers L", L),
      field("Query heads H_q", Hq), field("KV heads H_kv", Hkv), field("Head dim d_h", dh)]));
    w.appendChild(mlaRow);
    w.appendChild(el("div", { class: "row", style: "margin-top:.6rem" }, [field("Context tokens T", ctx), field("Batch (sequences)", batch),
      field("KV dtype", dtype), field("Weight dtype", wdtype), field("Total params (B)", P), field("Active params (B)", A),
      field("GPU", gpu), field("GPUs", ngpu)]));
    const [s1, o1] = stat("KV per token"), [s2, o2] = stat("KV per sequence"), [s3, o3] = stat("KV for the batch");
    const [s4, o4] = stat("Weights"), [s5, o5] = stat("Share of HBM used"), [s6, o6] = stat("Max sequences at T");
    const [s7, o7] = stat("Decode step ≥ (bandwidth bound)"), [s8, o8] = stat("Decode tokens/s ≤");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3, s4, s5, s6, s7, s8]));
    const bar = el("div", { class: "bar", role: "img" });
    w.appendChild(bar);
    w.appendChild(el("div", { class: "legend", html:
      '<span><i style="background:var(--ie-compute)"></i>weights</span><span><i style="background:var(--ie-memory)"></i>KV cache</span>' +
      '<span><i style="background:var(--ie-waste)"></i>over capacity</span><span><i></i>free</span>' }));
    const note = el("p", { class: "log" });
    w.appendChild(note);

    function load(name) {
      const m = MODELS[name]; if (!m) return;
      att.value = m.att; L.value = m.L; Hq.value = m.Hq; Hkv.value = m.Hkv; dh.value = m.dh;
      P.value = m.P / 1e9; A.value = m.A / 1e9; if (m.dc) { dc.value = m.dc; dr.value = m.dr; }
      if (m.ctx) ctx.value = m.ctx;
      if (m.batch) batch.value = m.batch;
      if (m.dtype) dtype.value = m.dtype;
      if (m.gpu) gpu.value = m.gpu;
    }
    function update() {
      const c = { L: +L.value, Hq: +Hq.value, Hkv: +Hkv.value, dh: +dh.value, att: att.value, dc: +dc.value, dr: +dr.value };
      mlaRow.style.display = c.att === "mla" ? "" : "none";
      const g = GPUS[gpu.value], n = +ngpu.value;
      const per = kvPerToken(c, dtype.value);
      const seq = per * +ctx.value, tot = seq * +batch.value;
      const wts = +P.value * 1e9 * DTYPE[wdtype.value];
      const hbm = g.hbm * 1e9 * n;
      const usable = hbm * 0.9 - wts;
      o1.textContent = bytes(per); o2.textContent = bytes(seq); o3.textContent = bytes(tot); o4.textContent = bytes(wts);
      o5.textContent = fmt(100 * (wts + tot) / hbm, 1) + " %";
      o6.textContent = usable > 0 ? fmt(Math.floor(usable / seq)) : "0 (weights do not fit)";
      // Decode step reads active weights once + every sequence's KV once (bandwidth-bound regime)
      const stepBytes = +A.value * 1e9 * DTYPE[wdtype.value] + tot;
      const t = stepBytes / (g.bw * 1e12 * n);
      o7.textContent = fmt(t * 1e3, 2) + " ms"; o8.textContent = fmt(+batch.value / t);
      const fw = Math.min(100, 100 * wts / hbm), fk = Math.min(100 - fw, 100 * tot / hbm);
      const over = (wts + tot) > hbm * 0.9;
      bar.innerHTML = "";
      bar.appendChild(el("span", { style: `width:${fw}%;background:var(--ie-compute)` }));
      bar.appendChild(el("span", { style: `width:${fk}%;background:var(${over ? "--ie-waste" : "--ie-memory"})` }));
      bar.setAttribute("aria-label", `weights ${fw.toFixed(0)}%, KV ${fk.toFixed(0)}% of HBM`);
      note.textContent = over
        ? "Does not fit: weights + KV exceed 90% of HBM (10% is held back for activations and workspace). Reduce batch or context, quantize KV, or add GPUs."
        : `Assumes ${n} × ${gpu.value}, 10% of HBM reserved for activations. The decode bound counts only HBM reads of weights and KV; real kernels add overhead.`;
    }
    preset.addEventListener("change", () => { load(preset.value); update(); });
    w.querySelectorAll("input,select").forEach((i) => { if (i !== preset) i.addEventListener("input", () => { preset.value = "custom"; update(); }); });
    load("Llama-3-8B"); update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Paged allocator (paged.py)
  function allocator(root) {
    const w = frame("Paged KV allocator",
      "64 physical blocks. Admit requests, run decode steps, finish requests, and watch block tables grow. The filled part of a block is used token slots; the empty part of a last block is internal fragmentation.");
    const bsSel = select([["4", "4 tokens"], ["8", "8 tokens"], ["16", "16 tokens"]], "8");
    const controls = el("div", { class: "controls" });
    const grid = el("div", { class: "grid", role: "img", "aria-label": "Physical KV block pool" });
    const log = el("p", { class: "log", "aria-live": "polite" });
    const tables = el("table", { class: "tbl" });
    const [s1, o1] = stat("Blocks in use"), [s2, o2] = stat("Live tokens"), [s3, o3] = stat("Internal waste (slots)"), [s4, o4] = stat("Slot utilization");
    const NB = 64;
    const hues = ["--ie-memory", "--ie-compute", "--ie-shared", "--ie-link"];
    let B, free, seqs, nextId;
    function reset() {
      B = +bsSel.value; free = []; for (let i = NB - 1; i >= 0; i--) free.push(i);
      // shuffle so the pool looks like a long-running server: free blocks are scattered
      for (let i = free.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [free[i], free[j]] = [free[j], free[i]]; }
      seqs = []; nextId = 0; log.textContent = "Pool empty. Admit a request."; draw();
    }
    function admit(fixed) {
      const prompt = typeof fixed === "number" ? fixed : 3 + Math.floor(Math.random() * (B * 3));
      const need = Math.ceil(prompt / B);
      if (need > free.length) { log.textContent = `Cannot admit: needs ${need} blocks, ${free.length} free. A scheduler would queue it.`; return; }
      const id = String.fromCharCode(65 + (nextId++ % 26));
      const s = { id, tokens: prompt, table: [], color: hues[seqs.length % hues.length] };
      for (let i = 0; i < need; i++) s.table.push(free.pop());
      seqs.push(s);
      log.textContent = `Admitted ${id}: ${prompt}-token prompt → ${need} blocks [${s.table.join(", ")}]. Physical blocks need not be adjacent.`;
      draw();
    }
    function step() {
      if (!seqs.length) { log.textContent = "Nothing is running."; return; }
      const msgs = [];
      for (const s of [...seqs]) {
        if (s.tokens % B === 0) {
          if (!free.length) {
            const v = seqs.pop(); v.table.forEach((b) => free.push(b));
            msgs.push(`out of blocks: preempted ${v.id} (freed ${v.table.length}); it would be recomputed later`);
            if (v === s) continue;
          }
          const b = free.pop(); s.table.push(b); msgs.push(`${s.id} filled its last block → new block ${b}`);
        }
        s.tokens++;
      }
      log.textContent = "Decode step: every running request +1 token. " + (msgs.join("; ") || "No new blocks needed.");
      draw();
    }
    function finish() {
      if (!seqs.length) { log.textContent = "Nothing to finish."; return; }
      const s = seqs.shift(); s.table.forEach((b) => free.push(b));
      log.textContent = `${s.id} finished: ${s.table.length} blocks returned to the free list.`;
      draw();
    }
    let timer = null;
    function auto() {
      if (timer) { clearInterval(timer); timer = null; autoBtn.textContent = "Auto-run"; return; }
      autoBtn.textContent = "Stop";
      timer = setInterval(() => { const r = Math.random(); if (r < 0.12) admit(); else if (r < 0.18) finish(); else step(); }, REDUCED ? 900 : 350);
    }
    const autoBtn = el("button", { text: "Auto-run", onclick: auto });
    controls.append(field("Block size", bsSel), el("button", { class: "primary", text: "Admit request", onclick: () => admit() }),
      el("button", { text: "Decode step", onclick: step }), el("button", { text: "Finish oldest", onclick: finish }), autoBtn,
      el("button", { text: "Reset", onclick: () => { if (timer) auto(); reset(); } }),
      // K09 hand example (kv-core.js pagedSlots, pinned in tests/js/kv-core.test.cjs): 2 blocks, 32 slots, 14 empty
      el("button", { text: "Example: B = 16, one 18-token request", onclick: () => {
        if (timer) auto(); bsSel.value = "16"; reset(); admit(18);
        const p = needCore().pagedSlots(18, 16);
        log.textContent = `One 18-token request in blocks of 16: ${p.blocks} blocks, ${p.slots} slots, ${p.waste} empty in its last block. ` +
          "That is internal fragmentation, always fewer than B slots per sequence. No other request can use those slots; any free block anywhere can serve the next one, so there is no external fragmentation.";
      } }));
    bsSel.addEventListener("change", reset);
    function draw() {
      const owner = {};
      seqs.forEach((s) => s.table.forEach((b, i) => {
        const used = i < s.table.length - 1 ? B : s.tokens - (s.table.length - 1) * B;
        owner[b] = { s, i, used };
      }));
      grid.innerHTML = "";
      for (let b = 0; b < NB; b++) {
        const c = el("div", { class: "cell", title: owner[b] ? `block ${b}: ${owner[b].s.id} logical ${owner[b].i}, ${owner[b].used}/${B} slots` : `block ${b}: free` });
        if (owner[b]) {
          const o = owner[b];
          c.appendChild(el("div", { class: "fill", style: `height:${100 * o.used / B}%;background:var(${o.s.color})` }));
          c.style.borderColor = `var(${o.s.color})`;
          if (o.used < B) c.style.background = "var(--ie-waste-bg)";
          c.appendChild(el("span", { text: o.s.id + o.i }));
        }
        grid.appendChild(c);
      }
      const used = NB - free.length, live = seqs.reduce((a, s) => a + s.tokens, 0);
      o1.textContent = `${used} / ${NB}`; o2.textContent = fmt(live); o3.textContent = fmt(used * B - live);
      o4.textContent = used ? fmt(100 * live / (used * B), 1) + " %" : "–";
      tables.innerHTML = "<tr><th>Request</th><th>Tokens</th><th>Block table (logical → physical)</th></tr>" +
        seqs.map((s) => `<tr><td>${s.id}</td><td>${s.tokens}</td><td>${s.table.map((b, i) => `${i}→${b}`).join("  ")}</td></tr>`).join("");
    }
    w.append(controls, grid, el("div", { class: "legend", html:
      '<span><i style="background:var(--ie-memory)"></i>used slots (color = request)</span><span><i style="background:var(--ie-waste-bg)"></i>last block, partly empty</span><span><i></i>free block</span>' }),
      el("div", { class: "out" }, [s1, s2, s3, s4]), log, tables);
    reset();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Prefix sharing (prefix.py)
  function prefixsim(root) {
    const w = frame("Prefix sharing and reference counts",
      "Users send the same system prompt plus their own question. Only full blocks of the shared prefix can be shared (the hash of a block covers its whole prefix); the partial tail is private. Press “Finish one user” to watch the refcount fall.");
    // presets: [system prompt, users, own tokens, block size]. Maths: kv-core.js prefixShare (tests/js/kv-core.test.cjs).
    const PRESETS = { small: [100, 3, 50, "10"], big: [2000, 50, 200, "16"], play: [200, 4, 40, "16"] };
    const preset = select([["small", "3 users, 100 shared + 50 own (blocks of 10, a teaching size)"], ["big", "50 users, 2,000 shared + 200 own"],
      ["play", "4 users, 200 + 40"], ["custom", "Custom"]], "small");
    const S = num(100, 1, 4000), U = num(3, 1, 64), Q = num(50, 1, 2000), Bs = select([["10", "10 (teaching size)"], ["16", "16"], ["32", "32"]], "10");
    const share = el("input", { type: "checkbox", checked: "" });
    w.appendChild(el("div", { class: "row" }, [field("Preset", preset), field("System prompt tokens", S), field("Users", U), field("Tokens per question", Q),
      field("Block size", Bs), el("label", { style: "flex-direction:row;align-items:center;gap:.4rem" }, [share, "Share prefix blocks"])]));
    const finishBtn = el("button", { type: "button", text: "Finish one user" });
    const againBtn = el("button", { type: "button", text: "Restart all users" });
    w.appendChild(el("div", { class: "controls" }, [finishBtn, againBtn]));
    const [s1, o1] = stat("Blocks (slots) without sharing"), [s2, o2] = stat("Blocks (slots) with sharing"), [s3, o3] = stat("Saved"), [s4, o4] = stat("Refcount of a shared block");
    const grid = el("div", { class: "grid" });
    const log = el("p", { class: "log", "aria-live": "polite" });
    w.append(el("div", { class: "out" }, [s1, s2, s3, s4]), grid, el("div", { class: "legend", html:
      '<span><i style="background:var(--ie-shared)"></i>shared prefix block (refcount = users still running)</span><span><i style="background:var(--ie-memory)"></i>private block</span><span><i style="background:var(--ie-waste-bg)"></i>duplicated prefix (no sharing)</span><span><i></i>freed</span>' }), log);
    let running = 3, trail = [3];
    const C = needCore();
    function calc(r) { return C.prefixShare(+S.value, +U.value, +Q.value, +Bs.value, r); }
    function restart() { running = Math.max(1, Math.round(+U.value) || 1); trail = [running]; update(); }
    function update() {
      const B = +Bs.value, u = +U.value, on = share.checked, r = calc(running);
      o1.textContent = `${fmt(r.blocksNo)} (${fmt(r.slotsNo)})`; o2.textContent = `${fmt(r.blocksShare)} (${fmt(r.slotsShare)})`;
      o3.textContent = `${fmt(r.blocksNo - r.blocksShare)} blocks, ${fmt(r.slotsNo - r.slotsShare)} slots (${fmt(100 * (r.blocksNo - r.blocksShare) / r.blocksNo, 1)} %)`;
      o4.textContent = on ? trail.join(" → ") : "1 (no sharing)";
      finishBtn.disabled = running === 0; finishBtn.setAttribute("aria-disabled", String(running === 0));
      grid.innerHTML = "";
      const cap = 192; let drawn = 0;
      const add = (bg, label, title) => {
        if (drawn++ >= cap) return;
        const c = el("div", { class: "cell", title });
        if (bg) c.appendChild(el("div", { class: "fill", style: `height:100%;background:${bg}` }));
        c.appendChild(el("span", { text: label })); grid.appendChild(c);
      };
      const done = u - running;   // users 1..done have finished
      if (on) {
        for (let i = 0; i < r.full; i++) add(running ? "var(--ie-shared)" : "", running ? "×" + running : "0", running ? `shared prefix block ${i}, refcount ${running}` : `prefix block ${i}: refcount 0, freed (or kept cached for the next user)`);
        for (let k = 0; k < u; k++) for (let i = 0; i < r.privPerUser; i++) add(k < done ? "" : "var(--ie-memory)", "U" + (k + 1), k < done ? `user ${k + 1} finished: block freed` : `user ${k + 1} private block`);
      } else {
        for (let k = 0; k < u; k++) for (let i = 0; i < r.perUserNo; i++) add(k < done ? "" : i < r.full ? "var(--ie-waste-bg)" : "var(--ie-memory)", "U" + (k + 1), k < done ? `user ${k + 1} finished: block freed` : i < r.full ? `user ${k + 1}: duplicate of prefix block ${i}` : `user ${k + 1} private block`);
      }
      const held = on ? r.heldNow : running * r.perUserNo;
      log.textContent = (drawn > cap ? `Showing the first ${cap} blocks. ` : "") +
        (running < u ? `${u - running} of ${u} users finished; ${fmt(held)} blocks (${fmt(held * B)} slots) still held. ` : "") +
        (on ? (running === 0
          ? "Refcount 0: the shared blocks are no longer pinned. The engine frees them, or keeps them in the prefix cache so the next user with the same prompt still hits."
          : `Each finished user drops every shared block's refcount by 1 and frees its own private blocks; a shared block is released only at 0.`)
            : `Without sharing, the same ${r.full} prefix blocks are stored ${u} times. This is duplication, not fragmentation: every slot is used, just redundantly.`) +
        (r.full * B < +S.value ? ` The last ${+S.value - r.full * B} prefix tokens do not fill a block, so each user keeps them privately.` : "");
    }
    function load(k) { const v = PRESETS[k]; if (!v) return; [S.value, U.value, Q.value, Bs.value] = v; }
    preset.addEventListener("change", () => { load(preset.value); restart(); });
    [S, U, Q].forEach((i) => i.addEventListener("input", () => { preset.value = "custom"; restart(); }));
    Bs.addEventListener("change", () => { preset.value = "custom"; restart(); });
    share.addEventListener("change", update);
    finishBtn.addEventListener("click", () => { if (running > 0) { running--; trail.push(running); update(); } });
    againBtn.addEventListener("click", restart);
    restart();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Static vs continuous batching
  function batching(root) {
    const w = frame("Static vs continuous batching",
      "Six batch slots, sixteen requests with random output lengths. Static batching waits for the longest request in a batch; continuous batching refills a slot the iteration after it frees.");
    const mode = select([["static", "Static"], ["continuous", "Continuous"]], "continuous");
    const seedBtn = el("button", { text: "New requests" });
    const cv = el("canvas", { width: 960, height: 220, role: "img", "aria-label": "Slot occupancy over iterations" });
    const [s1, o1] = stat("Iterations to finish all"), [s2, o2] = stat("Slot utilization"), [s3, o3] = stat("Mean wait before start (iterations)");
    w.append(el("div", { class: "controls" }, [field("Policy", mode), seedBtn]), cv, el("div", { class: "out" }, [s1, s2, s3]),
      el("div", { class: "legend", html: '<span><i style="background:var(--ie-memory)"></i>decoding</span><span><i style="background:var(--ie-compute)"></i>prefill (first iteration)</span><span><i style="background:var(--ie-waste-bg)"></i>idle slot</span>' }));
    let lens = [];
    function newReqs() { lens = Array.from({ length: 16 }, () => 2 + Math.floor(Math.random() * 22)); run(); }
    function schedule() {
      const slots = 6, rows = Array.from({ length: slots }, () => []);
      const start = [];
      if (mode.value === "static") {
        let t = 0;
        for (let b = 0; b < lens.length; b += slots) {
          const batch = lens.slice(b, b + slots), span = Math.max(...batch);
          for (let s = 0; s < slots; s++) {
            const L = batch[s];
            for (let k = 0; k < span; k++) rows[s][t + k] = L !== undefined && k < L ? (k === 0 ? "p" : "d") : "i";
            if (L !== undefined) start.push(t);
          }
          t += span;
        }
        return { rows, T: t, start };
      }
      const busyUntil = new Array(slots).fill(0); let next = 0, T = 0;
      while (next < lens.length) {
        let s = 0; for (let i = 1; i < slots; i++) if (busyUntil[i] < busyUntil[s]) s = i;
        const t0 = busyUntil[s];
        for (let k = 0; k < lens[next]; k++) rows[s][t0 + k] = k === 0 ? "p" : "d";
        start.push(t0); busyUntil[s] = t0 + lens[next]; next++;
      }
      T = Math.max(...busyUntil);
      for (let s = 0; s < slots; s++) for (let t = 0; t < T; t++) if (!rows[s][t]) rows[s][t] = "i";
      return { rows, T, start };
    }
    function run() {
      const { rows, T, start } = schedule();
      const ctx = cv.getContext("2d"), css = getComputedStyle(document.body);
      const col = (v) => css.getPropertyValue(v).trim() || "#888";
      const W = cv.width, H = cv.height, pad = 6, rh = (H - 2 * pad) / rows.length, cw = (W - 2 * pad) / Math.max(T, 1);
      ctx.clearRect(0, 0, W, H);
      let busy = 0, total = 0;
      rows.forEach((r, s) => r.forEach((c, t) => {
        total++; if (c !== "i") busy++;
        ctx.fillStyle = c === "p" ? col("--ie-compute") : c === "d" ? col("--ie-memory") : col("--ie-waste-bg");
        ctx.fillRect(pad + t * cw, pad + s * rh + 2, Math.max(1, cw - 1), rh - 4);
      }));
      o1.textContent = String(T); o2.textContent = fmt(100 * busy / total, 1) + " %";
      o3.textContent = fmt(start.reduce((a, b) => a + b, 0) / start.length, 1);
    }
    mode.addEventListener("change", run); seedBtn.addEventListener("click", newReqs);
    newReqs();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Speculative decoding (specdec.py)
  function specdec(root) {
    const w = frame("Speculative decoding payoff",
      "E[tokens per target pass] = (1 − α^(γ+1)) / (1 − α); speedup = E / (γ·c + 1), where c is the draft's cost relative to one target pass.");
    const a = el("input", { type: "range", min: 0.3, max: 0.98, step: 0.01, value: 0.8 });
    const c = el("input", { type: "range", min: 0.01, max: 0.5, step: 0.01, value: 0.05 });
    const av = el("span"), cvv = el("span");
    w.appendChild(el("div", { class: "row" }, [field(el("span", {}, ["Acceptance rate α = ", av]), a), field(el("span", {}, ["Draft cost c = ", cvv]), c)]));
    const tbl = el("table", { class: "tbl" });
    const [s1, o1] = stat("Best γ"), [s2, o2] = stat("Speedup at best γ");
    w.append(el("div", { class: "out" }, [s1, s2]), tbl);
    function E(al, g) { return al >= 1 ? g + 1 : (1 - Math.pow(al, g + 1)) / (1 - al); }
    function update() {
      const al = +a.value, cc = +c.value; av.textContent = al.toFixed(2); cvv.textContent = cc.toFixed(2);
      let best = [1, 0];
      let rows = "<tr><th>γ (draft length)</th><th>E[tokens / pass]</th><th>Speedup</th></tr>";
      for (let g = 1; g <= 12; g++) {
        const e = E(al, g), sp = e / (g * cc + 1);
        if (sp > best[1]) best = [g, sp];
        if (g <= 8 || g % 2 === 0) rows += `<tr><td>${g}</td><td>${e.toFixed(2)}</td><td>${sp.toFixed(2)}×</td></tr>`;
      }
      tbl.innerHTML = rows; o1.textContent = String(best[0]); o2.textContent = best[1].toFixed(2) + "×";
    }
    a.addEventListener("input", update); c.addEventListener("input", update); update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Hero memory map
  function memmap(root) {
    const W = 530, H = 250, bw = 36, bh = 26, gap = 6;
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" });
    const lx = 20, ly = 34, cols = 12, px = 20, py = 140;
    // physical pool: 12 x 3, some owned by other requests, request A lands on scattered free ones
    const other = new Set([0, 1, 4, 5, 9, 13, 14, 17, 20, 22, 25, 26, 30, 33, 34]);
    const sharedSet = new Set([2, 15]);
    const targets = [7, 19, 3, 28, 11, 23];
    const pending = [];
    const t1 = svg("text", { x: lx, y: ly - 12, class: "lab" }); t1.textContent = "Request A, logical blocks (contiguous)";
    const t2 = svg("text", { x: px, y: py - 12, class: "lab" }); t2.textContent = "GPU KV pool, physical blocks (scattered)";
    s.append(t1, t2);
    const wires = svg("g");  // appended after the blocks so wires stay visible
    for (let i = 0; i < 36; i++) {
      const x = px + (i % cols) * (bw + gap), y = py + Math.floor(i / cols) * (bh + gap);
      const cls = other.has(i) ? "other" : sharedSet.has(i) ? "shared" : "free";
      const r = svg("rect", { x, y, width: bw, height: bh, class: `blk ${cls}`, "data-p": i });
      s.appendChild(r);
      const tt = svg("text", { x: x + bw / 2, y: y + bh / 2 + 3.5, class: "blk-t" }); tt.textContent = String(i);
      s.appendChild(tt);
    }
    targets.forEach((p, i) => {
      const x = lx + i * (bw + gap + 22), y = ly;
      const r = svg("rect", { x, y, width: bw + 22, height: bh, class: "blk mine" });
      const t = svg("text", { x: x + (bw + 22) / 2, y: y + bh / 2 + 3.5, class: "blk-t" }); t.textContent = `A${i}`;
      s.append(r, t);
      const tx = px + (p % cols) * (bw + gap) + bw / 2, ty = py + Math.floor(p / cols) * (bh + gap);
      const path = svg("path", { d: `M${x + (bw + 22) / 2},${y + bh} C${x + (bw + 22) / 2},${y + bh + 40} ${tx},${ty - 40} ${tx},${ty}`, class: "wire" });
      wires.appendChild(path);
      pending.push([path, i]);
      const tgt = () => s.querySelector(`rect[data-p="${p}"]`);
      if (REDUCED) tgt().setAttribute("class", "blk mine");
      else setTimeout(() => tgt().setAttribute("class", "blk mine"), 800 + i * 180);
    });
    s.appendChild(wires);
    const tbl = svg("text", { x: lx, y: H - 6, class: "tbl-t" });
    tbl.textContent = "block table A: 0→7  1→19  2→3  3→28  4→11  5→23";
    s.appendChild(tbl);
    root.innerHTML = ""; root.appendChild(s);
    if (!REDUCED) {  // lengths are only measurable once the SVG is in the document
      pending.forEach(([path, i]) => {
        const len = Math.ceil(path.getTotalLength()) + 2;
        path.style.strokeDasharray = len; path.style.strokeDashoffset = len;
        path.getBoundingClientRect();  // commit the start state before transitioning
        path.style.transition = `stroke-dashoffset 600ms ease ${250 + i * 180}ms`;
        path.style.strokeDashoffset = 0;
      });
    }
  }

  // ---------------------------------------------------------------- MLA shape calculator (tests/test_mla_by_hand.py)
  function mlacalc(root) {
    const w = frame("MLA compression calculator",
      "Low-rank key-value joint compression: c = W^DKV h is cached; W^UK and W^UV rebuild (or absorb) K and V. Pick a preset or edit any field.");
    const PRESETS = {
      "toy-4-2": { d: 4, nh: 1, dh: 2, dc: 2, dr: 0, L: 1 },
      "toy-8-3": { d: 8, nh: 1, dh: 4, dc: 3, dr: 0, L: 1 },
      "deepseek-v2": { d: 5120, nh: 128, dh: 128, dc: 512, dr: 64, L: 60 },
    };
    const preset = select([["toy-4-2", "Toy: 4 → 2"], ["toy-8-3", "Toy: 8 → 3"], ["deepseek-v2", "DeepSeek-V2"], ["custom", "Custom"]], "deepseek-v2");
    const d = num(5120, 1, 65536), nh = num(128, 1, 512), dh = num(128, 1, 1024), dc = num(512, 1, 65536), dr = num(64, 0, 1024), L = num(60, 1, 256);
    w.appendChild(el("div", { class: "row" }, [field("Preset", preset), field("Hidden size d", d), field("Heads n_h", nh),
      field("Head dim d_h", dh), field("Latent d_c", dc), field("RoPE key d_h^R", dr), field("Layers l", L)]));
    const [s1, o1] = stat("W^DKV shape (d_c × d)"), [s2, o2] = stat("W^UK, W^UV shape (n_h·d_h × d_c)");
    const [s3, o3] = stat("Cached / token / layer (d_c + d_h^R)"), [s4, o4] = stat("MHA would cache (2·n_h·d_h)");
    const [s5, o5] = stat("Compression vs MHA"), [s6, o6] = stat("Equal to GQA with n_g ="), [s7, o7] = stat("KV per token, all layers (BF16)");
    const [s8, o8] = stat("Separate K and V latents would cache");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3, s4, s5, s6, s7, s8]));
    const note = el("p", { class: "log" });
    w.appendChild(note);
    function update() {
      const c = { d: +d.value, nh: +nh.value, dh: +dh.value, dc: +dc.value, dr: +dr.value, L: +L.value };
      const cached = c.dc + c.dr, mha = 2 * c.nh * c.dh;
      o1.textContent = `${fmt(c.dc)} × ${fmt(c.d)}`;
      o2.textContent = `${fmt(c.nh * c.dh)} × ${fmt(c.dc)}`;
      o3.textContent = fmt(cached);
      o4.textContent = fmt(mha);
      o5.textContent = fmt(mha / cached, 2) + "× (" + fmt(100 * (1 - cached / mha), 1) + " % fewer)";
      o6.textContent = fmt(cached / (2 * c.dh), 2);
      o7.textContent = bytes(cached * c.L * 2);
      o8.textContent = fmt(2 * c.dc + c.dr);
      note.textContent = c.dc >= c.nh * c.dh
        ? "d_c is not smaller than n_h·d_h: nothing is compressed."
        : `Rank of the K/V map ≤ ${fmt(c.dc)}: the ${fmt(mha)} K/V numbers of a token live in a ${fmt(c.dc)}-dimensional subspace.`;
    }
    preset.addEventListener("change", () => {
      const v = PRESETS[preset.value]; if (!v) return;
      d.value = v.d; nh.value = v.nh; dh.value = v.dh; dc.value = v.dc; dr.value = v.dr; L.value = v.L; update();
    });
    [d, nh, dh, dc, dr, L].forEach((n) => n.addEventListener("input", () => { preset.value = "custom"; update(); }));
    update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- MLA explorer pieces (tests/test_mla_widgets.py)
  const V2 = { d: 5120, nh: 128, dh: 128, dc: 512, dr: 64, L: 60 };
  const RIDGE = 989 / 3.35;  // H100 SXM: BF16 dense TFLOP/s over HBM TB/s, about 295 FLOP per byte
  // Work per cached past token, per layer, per decode step, BF16. path: mha | explicit | absorbed.
  function mlaCost(path, rope) {
    const { nh, dh, dc, dr } = V2, r = rope === "decoupled" ? dr : 0;
    if (path === "mha") return { bytes: 2 * nh * dh * 2, flops: 4 * nh * dh };
    if (path === "explicit") return { bytes: (dc + r) * 2, flops: 4 * nh * dh * dc + 4 * nh * dh + 2 * nh * r };
    return { bytes: (dc + r) * 2, flops: 2 * nh * (dc + r) + 2 * nh * dc };
  }
  function seg(name, options, onpick) {  // a row of mutually exclusive buttons
    const g = el("div", { class: "seg", role: "group", "aria-label": name });
    const btns = options.map(([v, t]) => {
      const b = el("button", { type: "button", "data-v": v, "aria-pressed": "false", text: t, onclick: () => onpick(v) });
      g.appendChild(b);
      return b;
    });
    return {
      g,
      set(v) { btns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === v))); },
      disable(on) { btns.forEach((b) => { b.disabled = on; }); },
    };
  }
  // "W^{UK}_{i}" -> W with a raised UK and a lowered i
  function mathText(t, spec) {
    const re = /([\^_])\{([^}]*)\}|([^\^_]+)/g;
    let m, shift = 0;
    while ((m = re.exec(spec))) {
      const ts = svg("tspan");
      if (m[3]) { ts.textContent = m[3]; if (shift) ts.setAttribute("dy", -shift); shift = 0; }
      else {
        const dy = m[1] === "^" ? -5 : 4;
        ts.textContent = m[2]; ts.setAttribute("class", "sm"); ts.setAttribute("dy", dy - shift); shift = dy;
      }
      t.appendChild(ts);
    }
    return t;
  }

  let mtUid = 0;
  function mlatape(root) {
    const uid = "mt" + ++mtUid;
    const STEPS = [
      { t: "MHA caches every head", eq: "Eqs. 1–8",
        x: "Each token's hidden state is projected to a key and a value for all 128 heads, and both are cached: 32,768 numbers per token per layer. Decode reads every one of them again at every step." },
      { t: "Compress the token", eq: "Eq. 9",
        x: "W^DKV squeezes the 5,120-number hidden state into a 512-number latent c^KV. This is the low-rank step: every key and value must now be built from these 512 numbers." },
      { t: "Cache only the latent", eq: "Eq. 9",
        x: "Only c^KV is cached: 512 numbers per token per layer, one vector shared by keys, values and all 128 heads. Add tokens to the cache tape below and compare with step 1." },
      { t: "Rebuild K and V", eq: "Eqs. 10–11",
        x: "W^UK and W^UV rebuild each head's key and value from every cached latent. It is correct, but at decode it repeats a 128 × 512 matrix product per head for every past token, every step." },
      { t: "Absorb the up-projections", eq: "§2.1.2, App. C",
        x: "Fold W^UK into the query: q̃ = W^UK_i^⊤ q scores the cached latents directly. W^UV is applied once, to the attended latent, and folds into W^O. Keys and values are never rebuilt." },
      { t: "RoPE breaks absorption", eq: "RoFormer Eq. 16",
        x: "RoPE rotates keys by position. On the content key, R(n − m) sits between W^UQ and W^UK and changes with every pair of positions, so there is no fixed matrix to fold. Try the decoupled key." },
      { t: "Decoupled RoPE key", eq: "Eqs. 14–19",
        x: "A separate 64-number key k^R carries RoPE and is shared by all heads. Each head adds q^R · k^R to its latent score and divides by √(128 + 64). The cache is 512 + 64 = 576 numbers per token per layer." },
    ];
    const DEFAULTS = [null, null, null, ["explicit", "none"], ["absorbed", "none"], ["absorbed", "content"], ["absorbed", "decoupled"]];
    let step = 0, path = "explicit", rope = "none", tokens = 12;

    const w = frame("MLA, one token at a time",
      "Step through how a token is written to the cache and how decode reads it back. Square area is proportional to how many numbers a tensor holds, within each lane.");
    w.classList.add("mt");
    const prev = el("button", { type: "button", text: "◀ Back", onclick: () => go(step - 1) });
    const next = el("button", { type: "button", class: "primary", text: "Next ▶", onclick: () => go(step + 1) });
    const steps = el("ol", { class: "mt-steps" });
    const stepBtns = STEPS.map((s, i) => {
      const b = el("button", { type: "button", text: s.t, onclick: () => go(i) });
      steps.appendChild(el("li", {}, [b]));
      return b;
    });
    const pathSeg = seg("Decode path", [["explicit", "Rebuild K and V"], ["absorbed", "Absorb"]], (v) => { path = v; render(); });
    const ropeSeg = seg("Position encoding", [["none", "No RoPE"], ["content", "RoPE on the content key"], ["decoupled", "Decoupled RoPE key"]], (v) => { rope = v; render(); });
    w.appendChild(steps);
    w.appendChild(el("div", { class: "mt-controls" }, [
      el("div", { class: "mt-nav" }, [prev, next]),
      el("div", { class: "mt-opt" }, [el("span", { text: "Decode path" }), pathSeg.g]),
      el("div", { class: "mt-opt" }, [el("span", { text: "Position encoding" }), ropeSeg.g]),
    ]));

    const s = svg("svg", { viewBox: "0 0 1000 480", class: "mt-svg", role: "img" });
    const defs = svg("defs");
    const mk = svg("marker", { id: uid + "-ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" });
    mk.appendChild(svg("path", { d: "M0,0 L10,5 L0,10 z", class: "mt-ah" }));
    defs.appendChild(mk);
    const stage = el("div", { class: "mt-stage", tabindex: "0", "aria-label": "MLA diagram. Left and right arrow keys change the step." }, [s]);
    w.appendChild(stage);
    const cap = el("p", { class: "mt-cap", "aria-live": "polite" });
    w.appendChild(cap);

    // cache tape
    const BUDGET = 16 * 2 * V2.nh * V2.dh;  // room for 16 MHA tokens, per layer
    const tape = svg("svg", { viewBox: "0 0 1000 62", class: "mt-tape", "aria-hidden": "true" });
    const tapeOut = el("p", { class: "mt-tapeout" });
    const zoom = el("span", { class: "mt-zoom" });
    w.appendChild(el("div", { class: "mt-sec" }, [
      el("h5", { text: "Cache tape: a fixed budget of 524,288 numbers per layer, room for 16 MHA tokens" }),
      el("div", { class: "controls" }, [
        el("button", { type: "button", text: "Add 1 token", onclick: () => addTokens(1) }),
        el("button", { type: "button", text: "Add 16", onclick: () => addTokens(16) }),
        el("button", { type: "button", text: "Add 256", onclick: () => addTokens(256) }),
        el("button", { type: "button", text: "Reset", onclick: () => { tokens = 12; render(); } }),
        zoom,
      ]),
      tape, tapeOut,
    ]));
    function addTokens(n) { tokens = Math.min(4096, tokens + n); render(); }

    // meters
    const ROWS = [["mha", "MHA"], ["explicit", "MLA, rebuild K and V"], ["absorbed", "MLA, absorbed"]];
    const meterBody = el("tbody");
    w.appendChild(el("div", { class: "mt-sec" }, [
      el("h5", { text: "Work per cached past token, per layer, per decode step (BF16)" }),
      el("div", { class: "mt-tblwrap" }, [el("table", { class: "tbl mt-meter" }, [
        el("thead", {}, [el("tr", {}, [el("th", { text: "" }), el("th", { text: "Bytes read from HBM" }),
          el("th", { text: "FLOPs" }), el("th", { text: "FLOP per byte (H100 ridge ≈ 295)" })])]),
        meterBody])]),
      el("p", { class: "log", text: "Below the ridge, decode waits on memory. Absorption lifts MLA to about 242 FLOP per byte, close to the ridge; rebuilding K and V at every step overshoots into compute-bound work." }),
    ]));
    root.appendChild(w);

    // ---- scene helpers: every part carries a key so new parts can fade in
    let parts = [], seen = new Set();
    function add(key, node) { node.dataset.k = key; parts.push(node); return node; }
    function text(key, x, y, spec, cls, anchor) {
      return add(key, mathText(svg("text", { x, y, class: cls || "lab", "text-anchor": anchor || "start" }), spec));
    }
    function tensor(key, x, cy, n, k, cls, name, sub, deck) {
      const a = k * Math.sqrt(n), g = svg("g", { class: "tn " + cls });
      if (deck) for (const o of [8, 4]) g.appendChild(svg("rect", { x: x + o, y: cy - a / 2 - o, width: a, height: a, rx: 2, class: "ghost" }));
      g.appendChild(svg("rect", { x, y: cy - a / 2, width: a, height: a, rx: 2 }));
      add(key, g);
      if (name) text(key + "n", x + a / 2, cy + a / 2 + 15, name, "lab", "middle");
      if (sub) text(key + "s", x + a / 2, cy + a / 2 + 28, sub, "num", "middle");
      return { x, r: x + a, a, cy, cx: x + a / 2, top: cy - a / 2 - (deck ? 8 : 0), bot: cy + a / 2 };
    }
    function funnel(key, x1, a1, cy1, x2, a2, cy2, name, cls, ly) {
      add(key, svg("polygon", { class: "fn " + (cls || ""),
        points: `${x1},${cy1 - a1 / 2} ${x2},${cy2 - a2 / 2} ${x2},${cy2 + a2 / 2} ${x1},${cy1 + a1 / 2}` }));
      if (name) text(key + "n", (x1 + x2) / 2, ly || Math.min(cy1 - a1 / 2, cy2 - a2 / 2) - 7, name, "lab fnl", "middle");
    }
    function arrow(key, x1, y1, x2, y2, cls) {
      return add(key, svg("line", { x1, y1, x2, y2, class: "ar " + (cls || ""), "marker-end": `url(#${uid}-ah)` }));
    }
    function box(key, x, cy, wd, spec, cls) {
      add(key, svg("rect", { x, y: cy - 19, width: wd, height: 38, rx: 4, class: "bx " + (cls || "") }));
      text(key + "t", x + wd / 2, cy + 4, spec, "lab", "middle");
      return { x, r: x + wd, cx: x + wd / 2, top: cy - 19, bot: cy + 19 };
    }

    function scene() {
      const mla = step > 0, decode = step >= 3, rp = decode ? rope : "none";
      const broken = decode && path === "absorbed" && rp === "content";
      text("lw", 20, 24, "Write: a new token arrives", "lane");
      text("lr", 20, 240, "Read: one decode step, head i of 128", "lane");
      add("div", svg("line", { x1: 20, x2: 980, y1: 218, y2: 218, class: "div" }));

      // write lane (square side = 0.9 √n)
      const CY = 112, K1 = 0.9;
      const h = tensor("h", 40, CY, V2.d, K1, "t-comp", "h_{t}", "5,120");
      let cached = 2 * V2.nh * V2.dh, tail = 0;
      if (!mla) {
        funnel("wkv", h.r + 6, h.a, CY, 214, 115.2, CY, "W^{K}, W^{V}");
        const k = tensor("k", 216, CY, 16384, K1, "t-cache", "k_{t}, 128 heads", "16,384");
        const v = tensor("v", k.r + 16, CY, 16384, K1, "t-cache", "v_{t}, 128 heads", "16,384");
        arrow("aw", v.r + 8, CY, 768, CY);
      } else {
        funnel("wdkv", h.r + 6, h.a * 0.7, CY - 8, 214, 20.4, CY - 8, "W^{DKV}, 512 × 5,120");
        const c = tensor("c", 216, CY - 8, V2.dc, K1, "t-cache", "c^{KV}_{t}", "512");
        cached = V2.dc;
        if (step >= 2) arrow("aw", c.r + 8, CY - 8, 768, CY - 8);
        else text("nc", c.r + 16, CY - 4, "computed, not cached yet", "num");
        if (rp === "decoupled") {
          funnel("wkr", h.r + 6, 18, CY + 22, 300, 7.2, 178, "W^{KR}", "", 168);
          add("rot", svg("circle", { cx: 318, cy: 178, r: 11, class: "rot" }));
          text("rott", 318, 182, "R", "lab", "middle");
          tensor("kr", 336, 178, V2.dr, K1, "t-rope", "", "");
          text("krn", 352, 182, "k^{R}_{t}, 64, shared by all heads", "lab");
          arrow("awr", 600, 178, 768, 178);
          tail = V2.dr;
        }
      }
      // cache slot
      add("slot", svg("rect", { x: 772, y: 46, width: 208, height: 140, rx: 6, class: "slot" }));
      text("slott", 786, 68, "Cache, per token per layer", "lab");
      const big = add("slotn", svg("text", { x: 786, y: 112, class: "big" }));
      big.textContent = (cached + tail).toLocaleString();
      text("slots", 786, 132, mla ? (tail ? "512 latent + 64 RoPE key" : "512 latent") : "keys + values, all heads", "num");
      add("slotb0", svg("rect", { x: 786, y: 148, width: 180, height: 12, class: "slotbar" }));
      add("slotb1", svg("rect", { x: 786, y: 148, width: Math.max(2, (180 * cached) / 32768), height: 12, class: "slotfill" }));
      if (tail) add("slotb2", svg("rect", { x: 786 + Math.max(2, (180 * cached) / 32768), y: 148, width: 2, height: 12, class: "slotrope" }));
      text("slotm", 786, 176, "bar: share of MHA's 32,768", "num");

      // read lane (square side = 1.8 √n)
      const R1 = 330, R2 = 420, K2 = 1.8;
      if (!decode && mla) {
        text("wait", 500, 350, "Steps 4 to 7 show how decode reads the latent back.", "num", "middle");
        return;
      }
      const q = tensor("q", 40, R1, V2.dh, K2, "t-comp", "q_{t,i}", "128");
      let B, C;
      if (!mla) {
        B = box("B", 180, R1, 170, "score: q · k_{j,i}");
        C = box("C", 395, R1, 185, "softmax, Σ p_{j} v_{j,i}");
        arrow("aq", q.r + 6, R1, B.x - 4, R1);
        const kd = tensor("kd", 220, R2, V2.dh, K2, "t-cache", "k_{j,i}, every past j", "", true);
        const vd = tensor("vd", 455, R2, V2.dh, K2, "t-cache", "v_{j,i}, every past j", "", true);
        arrow("ak", kd.cx, kd.top - 2, kd.cx, B.bot + 4);
        arrow("av", vd.cx, vd.top - 2, vd.cx, C.bot + 4);
      } else {
        const absorbed = path === "absorbed";
        const sc = absorbed ? "q̃ · c_{j}" : "q · k_{j,i}";
        B = box("B", 180, R1, 170, sc + (rp === "decoupled" ? " + q^{R} · k^{R}_{j}" : ""), broken ? "bad" : "");
        C = box("C", 395, R1, 185, absorbed ? "softmax, Σ p_{j} c_{j}" : "softmax, Σ p_{j} v_{j,i}");
        const cd = tensor("cd", 286, R2, V2.dc, K2, "t-cache", "c^{KV}_{j}, every past j", "", true);
        if (absorbed) {
          funnel("wuk", q.r + 4, q.a, R1, 106, 40.7, R1, "W^{UK}_{i}^{⊤}", broken ? "bad" : "", R1 - 34);
          const qt = tensor("qt", 108, R1, V2.dc, K2, broken ? "t-waste" : "t-comp", "q̃_{t,i}", "512");
          arrow("aq", qt.r + 4, R1, B.x - 4, R1);
          arrow("ac1", cd.cx - 10, cd.top - 2, B.cx + 40, B.bot + 4);
          arrow("ac2", cd.cx + 14, cd.top - 2, C.cx - 20, C.bot + 4);
          if (broken) {
            add("x1", svg("path", { d: `M${q.r + 10},${R1 - 22} l${44},${44} M${q.r + 54},${R1 - 22} l${-44},${44}`, class: "xmark" }));
            text("brk", 300, R1 - 48, "R(n − m) sits between W^{UQ} and W^{UK} and changes with every n − m: there is no fixed matrix to fold.", "lab badt");
          }
        } else {
          arrow("aq", q.r + 6, R1, B.x - 4, R1);
          funnel("wuk", cd.x - 2, cd.a, R2, 214, 20.4, R2, "W^{UK}_{i}", "", R2 - 34);
          const kd = tensor("kd", 192, R2, V2.dh, K2, "t-waste", "k_{j,i}", "rebuilt", true);
          funnel("wuv", cd.r + 10, cd.a, R2, 440, 20.4, R2, "W^{UV}_{i}", "", R2 - 34);
          const vd = tensor("vd", 442, R2, V2.dh, K2, "t-waste", "v_{j,i}", "rebuilt", true);
          arrow("ak", kd.cx, kd.top - 2, kd.cx, B.bot + 4);
          arrow("av", vd.cx, vd.top - 2, vd.cx, C.bot + 4);
          text("rb", 560, R2 + 4, "rebuilt for every past token, every step", "lab badt");
          if (rp === "content") {
            add("rotk", svg("circle", { cx: kd.cx + 22, cy: kd.top - 4, r: 9, class: "rot" }));
            text("rotkt", kd.cx + 22, kd.top - 0.5, "R", "num", "middle");
            text("rotkn", 560, R2 + 22, "RoPE on rebuilt keys works, but only by rebuilding them", "num");
          }
        }
        if (rp === "decoupled") {
          tensor("qr", 116, R1 - 62, V2.dr, K2, "t-rope", "", "");
          text("qrn", 110, R1 - 58, "q^{R}_{t,i}, 64", "lab", "end");
          arrow("aqr", 136, R1 - 62, B.x + 40, B.top - 3);
          const kr = tensor("kr2", absorbed ? 340 : 120, R2, V2.dr, K2, "t-rope", "", "", true);
          text("kr2n", kr.r + 12, R2 + 4, "k^{R}_{j}, 64", "lab");
          arrow("akr", kr.cx, kr.top - 2, absorbed ? B.r - 14 : B.x + 14, B.bot + 4);
          text("scale", B.cx, B.top - 8, "÷ √(128 + 64)", "num", "middle");
        }
        if (absorbed) {
          const cb = tensor("cb", 600, R1, V2.dc, K2, broken ? "t-waste" : "t-comp", "c̄_{t,i}", "512");
          arrow("ab", C.r + 4, R1, cb.x - 4, R1);
          funnel("wuv", cb.r + 4, cb.a, R1, 700, 20.4, R1, "W^{UV}_{i}", "", R1 - 34);
          const o = tensor("o", 702, R1, V2.dh, K2, broken ? "t-waste" : "t-comp", "o_{t,i}", "128");
          const wo = box("WO", 780, R1, 110, "W^{O} → u_{t}");
          arrow("ao", o.r + 4, R1, wo.x - 4, R1);
          text("fold", 700, R1 + 72, "W^{UV}_{i} folds into W^{O}", "num", "middle");
          return;
        }
      }
      const o = tensor("o", 610, R1, V2.dh, K2, "t-comp", "o_{t,i}", "128");
      arrow("ab", C.r + 4, R1, o.x - 4, R1);
      const wo = box("WO", 700, R1, 110, "W^{O} → u_{t}");
      arrow("ao", o.r + 4, R1, wo.x - 4, R1);
    }

    function drawTape() {
      const per = step === 0 ? 2 * V2.nh * V2.dh : V2.dc + (step >= 3 && rope === "decoupled" ? V2.dr : 0);
      const fit = Math.floor(BUDGET / per), shown = Math.min(tokens, fit), X0 = 20, WD = 960;
      tape.replaceChildren(svg("rect", { x: X0, y: 6, width: WD, height: 30, class: "tp-bg" }));
      const tw = (WD * per) / BUDGET;
      for (let i = 0; i < shown; i++) {
        tape.appendChild(svg("rect", { x: X0 + i * tw, y: 6, width: Math.max(tw - (tw > 4 ? 1.5 : 0), 0.6), height: 30, class: "tp-t" + (i % 2 ? " alt" : "") }));
      }
      if (tokens > fit) tape.appendChild(svg("rect", { x: X0 + WD - 70, y: 6, width: 70, height: 30, class: "tp-over" }));
      const used = svg("text", { x: X0, y: 54, class: "num" });
      used.textContent = `${fmt(shown * per)} of ${fmt(BUDGET)} numbers used`;
      const cap2 = svg("text", { x: X0 + WD, y: 54, class: "num", "text-anchor": "end" });
      cap2.textContent = `holds ${fmt(fit)} tokens of this kind`;
      tape.append(used, cap2);
      const mha = tokens * 2 * V2.nh * V2.dh;
      tapeOut.textContent = `${fmt(tokens)} tokens: ${fmt(tokens * per)} numbers per layer` +
        (step === 0 ? "" : ` (MHA would need ${fmt(mha)}, ${fmt(mha / (tokens * per), 1)}× more)`) +
        (tokens > fit ? `. ${fmt(tokens - fit)} tokens do not fit in this budget.` : ".");
      tapeOut.classList.toggle("over", tokens > fit);
      zoom.innerHTML = step === 0 ? "One token: <i class='z-c' style='width:9rem'></i> 32,768"
        : `One token: <i class='z-c' style='width:${(9 * V2.dc) / 576}rem'></i>` + (per > V2.dc ? "<i class='z-r'></i> 512 + 64" : " 512");
    }

    function drawMeters() {
      meterBody.replaceChildren();
      const active = step === 0 ? "mha" : step >= 3 ? path : null;
      const lb = (v, lo, hi) => Math.max(2, Math.min(100, (100 * (Math.log10(v) - lo)) / (hi - lo)));
      ROWS.forEach(([p, name]) => {
        const tr = el("tr", { class: p === active ? "on" : "" });
        tr.appendChild(el("th", { text: name }));
        if (p === "absorbed" && rope === "content" && step >= 3) {
          tr.appendChild(el("td", { colspan: "3", class: "badt", text: "Not possible: RoPE on the content key leaves no fixed matrix to fold." }));
        } else {
          const c = mlaCost(p, step >= 3 ? rope : "none"), ai = c.flops / c.bytes;
          const cell = (v, pct, extra) => el("td", {}, [el("b", { text: v }), el("span", { class: "mbar" }, [el("i", { style: `width:${pct}%` })].concat(extra || []))]);
          tr.appendChild(cell(fmt(c.bytes), lb(c.bytes, 2, 5)));
          tr.appendChild(cell(fmt(c.flops), lb(c.flops, 4, 8)));
          tr.appendChild(cell(fmt(ai, ai < 10 ? 1 : 0), lb(ai, -0.3, 4.7),
            [el("u", { style: `left:${lb(RIDGE, -0.3, 4.7)}%`, title: "H100 ridge point" })]));
        }
        meterBody.appendChild(tr);
      });
    }

    function render() {
      parts = [];
      scene();
      s.replaceChildren(defs, ...parts);
      const now = new Set();
      parts.forEach((p) => { const k = p.dataset.k; now.add(k); if (!seen.has(k) && seen.size && !REDUCED) p.classList.add("enter"); });
      seen = now;
      const st = STEPS[step];
      cap.replaceChildren(el("b", { text: `Step ${step + 1} of 7. ${st.t}` }), el("span", { class: "eq", text: ` (${st.eq}) ` }), el("span", { html: supify(st.x) }));
      s.setAttribute("aria-label", `Step ${step + 1}: ${st.t}. ${st.x}`);
      stepBtns.forEach((b, i) => b.setAttribute("aria-current", i === step ? "step" : "false"));
      prev.disabled = step === 0; next.disabled = step === STEPS.length - 1;
      pathSeg.set(step >= 3 ? path : ""); pathSeg.disable(step < 3);
      ropeSeg.set(step >= 3 ? rope : "none"); ropeSeg.disable(step < 3);
      drawTape(); drawMeters();
    }
    function go(i) {
      if (i < 0 || i >= STEPS.length) return;
      step = i;
      if (DEFAULTS[i]) [path, rope] = DEFAULTS[i];
      render();
    }
    stage.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { go(step + 1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { go(step - 1); e.preventDefault(); }
    });
    render();
  }

  // ---------------------------------------------------------------- MLA cache race
  function mlarace(root) {
    const w = frame("Cache race: what fits on one GPU",
      "KV cache for DeepSeek-V2-shaped layers (60 layers, 128 heads of 128, BF16) against one 80 GB H100. Weights are not counted.");
    const CTX = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072], BAT = [1, 2, 4, 8, 16, 32, 64];
    const ctx = el("input", { type: "range", min: 0, max: CTX.length - 1, step: 1, value: 4 });
    const bat = el("input", { type: "range", min: 0, max: BAT.length - 1, step: 1, value: 0 });
    const ctxOut = el("output"), batOut = el("output");
    w.appendChild(el("div", { class: "row" }, [
      el("label", {}, [el("span", {}, ["Context length ", ctxOut]), ctx]),
      el("label", {}, [el("span", {}, ["Concurrent sequences ", batOut]), bat]),
    ]));
    const L = V2.L, ROWS = [
      ["MHA, 128 KV heads", 2 * 128 * 128 * L * 2], ["GQA, 8 KV heads", 2 * 8 * 128 * L * 2],
      ["MQA, 1 KV head", 2 * 128 * L * 2], ["MLA, 512 + 64", (V2.dc + V2.dr) * L * 2],
    ];
    const HBM = 80e9, AX = 120e9, X0 = 190, XW = 760, RH = 46;
    const s = svg("svg", { viewBox: `0 0 1000 ${ROWS.length * RH + 46}`, class: "mr-svg", role: "img" });
    w.appendChild(el("div", { class: "mt-stage" }, [s]));
    const [f1, o1] = stat("Most tokens in 80 GB, MHA"), [f2, o2] = stat("GQA-8"), [f3, o3] = stat("MQA"), [f4, o4] = stat("MLA");
    w.appendChild(el("div", { class: "out" }, [f1, f2, f3, f4]));
    w.appendChild(el("p", { class: "log", text: "MQA caches less than MLA, but loses quality (DeepSeek-V2, App. D.1); MLA matches or beats MHA at a fraction of its cache (App. D.2)." }));
    const gb = (n) => (n >= 1e9 ? fmt(n / 1e9, n >= 1e10 ? 0 : 1) + " GB" : fmt(n / 1e6, n >= 1e7 ? 0 : 1) + " MB");
    const x = (v) => X0 + (XW * Math.min(v, AX)) / AX;
    function update() {
      const T = CTX[+ctx.value], B = BAT[+bat.value];
      ctxOut.textContent = T >= 1024 ? fmt(T / 1024) + "K tokens" : fmt(T);
      batOut.textContent = String(B);
      s.replaceChildren();
      for (let g = 0; g <= AX; g += 20e9) {
        s.appendChild(svg("line", { x1: x(g), x2: x(g), y1: 14, y2: ROWS.length * RH + 14, class: "grid" }));
        const t = svg("text", { x: x(g), y: ROWS.length * RH + 32, class: "num", "text-anchor": "middle" }); t.textContent = g / 1e9 + " GB";
        s.appendChild(t);
      }
      ROWS.forEach(([name, per], i) => {
        const y = 18 + i * RH, tot = per * T * B;
        const t = svg("text", { x: X0 - 12, y: y + 19, class: "lab", "text-anchor": "end" }); t.textContent = name;
        s.appendChild(t);
        s.appendChild(svg("rect", { x: X0, y, width: x(Math.min(tot, HBM)) - X0, height: 28, class: i === 3 ? "mr-mla" : "mr-ok" }));
        if (tot > HBM) s.appendChild(svg("rect", { x: x(HBM), y, width: x(tot) - x(HBM), height: 28, class: "mr-over" }));
        const lab = svg("text", { x: tot > AX ? X0 + XW - 8 : x(tot) + 8, y: y + 19, class: "lab mr-v" + (tot > AX ? " in" : ""), "text-anchor": tot > AX ? "end" : "start" });
        lab.textContent = gb(tot) + (tot > HBM ? `, ${fmt(tot / HBM, 1)}× one GPU` : "");
        s.appendChild(lab);
      });
      s.appendChild(svg("line", { x1: x(HBM), x2: x(HBM), y1: 6, y2: ROWS.length * RH + 18, class: "mr-hbm" }));
      const ht = svg("text", { x: x(HBM) + 6, y: 12, class: "num" }); ht.textContent = "80 GB HBM";
      s.appendChild(ht);
      s.setAttribute("aria-label", ROWS.map(([n, p]) => `${n}: ${gb(p * T * B)}`).join("; "));
      [o1, o2, o3, o4].forEach((o, i) => { o.textContent = fmt(Math.floor(HBM / ROWS[i][1])); });
    }
    ctx.addEventListener("input", update); bat.addEventListener("input", update);
    update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- 4 -> 2 toy (tests/test_mla_by_hand.py)
  function mlatoy(root) {
    const w = frame("Low-rank by hand: 4 numbers in, 2 cached",
      "Edit h. W^D (2 × 4) and W^U (4 × 2) are the hand-picked matrices from the figure above; c is what would be cached.");
    const WD = [[1, 0, 1, 1], [0, 1, 1, -1]], WU = [[1, 0], [0, 1], [1, 1], [0, -1]];
    const NULLS = [[1, 1, -1, 0], [1, -1, 0, -1]];
    const hs = [1, 2, 3, 4].map((v) => num(v, -99, 99, 0.5));
    w.appendChild(el("div", { class: "row" }, hs.map((n, i) => field(`h${"₁₂₃₄"[i]}`, n))));
    const nudge = (v) => () => { hs.forEach((n, i) => { n.value = +n.value + v[i]; }); update(); };
    w.appendChild(el("div", { class: "controls" }, [
      el("button", { type: "button", text: "Add [1, 1, −1, 0]", onclick: nudge(NULLS[0]) }),
      el("button", { type: "button", text: "Add [1, −1, 0, −1]", onclick: nudge(NULLS[1]) }),
      el("button", { type: "button", text: "Reset to [1, 2, 3, 4]", onclick: () => { hs.forEach((n, i) => { n.value = i + 1; }); update(); } }),
    ]));
    const s = svg("svg", { viewBox: "0 0 1000 230", class: "mt-svg toy", role: "img" });
    w.appendChild(el("div", { class: "mt-stage" }, [s]));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    let lastC = null, lastH = null;
    const r1 = (v) => Math.round(v * 100) / 100;
    function bars(x, vals, cls, name, scale) {
      const Z = 112, bw = 40, gap = 14;
      const t = mathText(svg("text", { x: x + (vals.length * (bw + gap) - gap) / 2, y: 218, class: "lab", "text-anchor": "middle" }), name);
      s.appendChild(t);
      s.appendChild(svg("line", { x1: x - 6, x2: x + vals.length * (bw + gap) - gap + 6, y1: Z, y2: Z, class: "div" }));
      vals.forEach((v, i) => {
        const hgt = Math.min(86, Math.abs(v) * scale), bx = x + i * (bw + gap);
        s.appendChild(svg("rect", { x: bx, y: v >= 0 ? Z - hgt : Z, width: bw, height: Math.max(hgt, 1), class: cls }));
        const tv = svg("text", { x: bx + bw / 2, y: v >= 0 ? Z - hgt - 6 : Z + hgt + 15, class: "num", "text-anchor": "middle" });
        tv.textContent = fmt(r1(v), 2);
        s.appendChild(tv);
      });
      return x + vals.length * (bw + gap) - gap;
    }
    function update() {
      const h = hs.map((n) => +n.value || 0);
      const c = WD.map((row) => row.reduce((a, wv, j) => a + wv * h[j], 0));
      const hh = WU.map((row) => row[0] * c[0] + row[1] * c[1]);
      const scale = 86 / Math.max(4, ...h.map(Math.abs), ...c.map(Math.abs), ...hh.map(Math.abs));
      s.replaceChildren(defsFor(s));
      const e1 = bars(30, h, "tb-h", "h, 4 numbers", scale);
      arrowTxt(e1 + 14, 400, "W^{D}");
      const e2 = bars(414, c, "tb-c", "c = W^{D}h, cached", scale);
      arrowTxt(e2 + 14, 640, "W^{U}");
      bars(654, hh, "tb-r", "ĥ = W^{U}c", scale);
      const same = lastC && c.every((v, i) => Math.abs(v - lastC[i]) < 1e-9) && h.some((v, i) => v !== lastH[i]);
      note.innerHTML = supify(same
        ? "h changed but c did not: that direction is invisible to W^D, so the cache cannot tell these two inputs apart. This is the information low rank throws away."
        : `c = [${c.map((v) => fmt(r1(v), 2)).join(", ")}], ĥ = [${hh.map((v) => fmt(r1(v), 2)).join(", ")}]. ĥ lies in a 2-dimensional subspace, so in general it cannot equal h.`);
      lastC = c; lastH = h;
      s.setAttribute("aria-label", note.textContent);
    }
    let auid = "toy" + ++mtUid;
    function defsFor() {
      const d = svg("defs"), m = svg("marker", { id: auid, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" });
      m.appendChild(svg("path", { d: "M0,0 L10,5 L0,10 z", class: "mt-ah" })); d.appendChild(m);
      return d;
    }
    function arrowTxt(x1, x2, spec) {
      s.appendChild(svg("line", { x1, y1: 112, x2: x2 - 4, y2: 112, class: "ar", "marker-end": `url(#${auid})` }));
      s.appendChild(mathText(svg("text", { x: (x1 + x2) / 2, y: 102, class: "lab", "text-anchor": "middle" }), spec));
    }
    hs.forEach((n) => n.addEventListener("input", update));
    update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- RoPE dial (RoFormer Eqs. 15, 16, 34; tests/test_mla_widgets.py)
  const ROPE_Q = [1, 0.2, 0.7, 0.5, 0.4, 0.9, 0.3, 1], ROPE_K = [0.9, 0.4, 0.6, 0.6, 0.5, 0.8, 0.2, 1];
  // Eq. 34: R x = x * cos(m theta) + [-x2, x1, -x4, x3, ...] * sin(m theta), pairs (x1, x2), (x3, x4), ...
  function ropeRotate(x, m, base) {
    const d = x.length, out = new Array(d);
    for (let i = 0; i < d / 2; i++) {
      const a = m * Math.pow(base || 10000, (-2 * i) / d), c = Math.cos(a), s = Math.sin(a);
      out[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
      out[2 * i + 1] = x[2 * i + 1] * c + x[2 * i] * s;
    }
    return out;
  }
  // Sec. 3.4.3 bound on |q.k| up to a constant: mean over j of |sum_{k<j} e^{i r theta_k}|
  function ropeDecay(r, d) {
    let re = 0, im = 0, acc = 0;
    for (let k = 0; k < d / 2; k++) {
      const a = r * Math.pow(10000, (-2 * k) / d);
      re += Math.cos(a); im += Math.sin(a); acc += Math.hypot(re, im);
    }
    return acc / (d / 2);
  }
  function ropedial(root) {
    const w = frame("RoPE dial: rotate q by its position, k by its position",
      "A d = 8 query and key, split into 4 pairs. Pair i turns by position × θᵢ, with θᵢ = 10000^(−2(i−1)/d): pair 1 fast, pair 4 barely. Query q in teal, key k in amber. Drag the positions and watch the score.");
    const m = el("input", { type: "range", min: 0, max: 64, step: 1, value: 3 });
    const n = el("input", { type: "range", min: 0, max: 64, step: 1, value: 7 });
    const mo = el("output"), no = el("output");
    w.appendChild(el("div", { class: "row" }, [
      el("label", {}, [el("span", {}, ["Query position m ", mo]), m]),
      el("label", {}, [el("span", {}, ["Key position n ", no]), n]),
    ]));
    const shift = (dlt) => () => {
      const a = +m.value + dlt, b = +n.value + dlt;
      if (Math.min(a, b) < 0 || Math.max(a, b) > 64) return;
      m.value = a; n.value = b; update();
    };
    w.appendChild(el("div", { class: "controls" }, [
      el("button", { type: "button", text: "Shift both by −5", onclick: shift(-5) }),
      el("button", { type: "button", text: "Shift both by +5", onclick: shift(5) }),
    ]));
    const s = svg("svg", { viewBox: "0 0 1000 250", class: "mt-svg rope", role: "img" });
    w.appendChild(el("div", { class: "mt-stage" }, [s]));
    const [f1, o1] = stat("Score qₘ · kₙ"), [f2, o2] = stat("Offset n − m"), [f3, o3] = stat("Without RoPE, q · k");
    w.appendChild(el("div", { class: "out" }, [f1, f2, f3]));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    w.appendChild(el("h5", { text: "Long-term decay (Sec. 3.4.3): the bound on |q · k| shrinks as tokens get further apart, d = 128", style: "margin-top:1rem" }));
    const dc = svg("svg", { viewBox: "0 0 1000 170", class: "mt-svg rope", role: "img",
      "aria-label": "Relative upper bound of the RoPE attention score against relative distance, falling from 32.5 at distance 0." });
    w.appendChild(el("div", { class: "mt-stage" }, [dc]));
    const RMAX = 256, X0 = 60, XW = 900, Y0 = 140, YH = 120;
    const curve = []; for (let r = 0; r <= RMAX; r++) curve.push(ropeDecay(r, 128));
    const top = curve[0];
    const xr = (r) => X0 + (XW * r) / RMAX, yv = (v) => Y0 - (YH * v) / top;
    let last = null;
    const dot = (a, b) => a.reduce((acc, v, i) => acc + v * b[i], 0);
    function update() {
      const M = +m.value, N = +n.value, q = ropeRotate(ROPE_Q, M), k = ropeRotate(ROPE_K, N);
      mo.textContent = String(M); no.textContent = String(N);
      const sc = dot(q, k);
      o1.textContent = fmt(sc, 4); o2.textContent = String(N - M); o3.textContent = fmt(dot(ROPE_Q, ROPE_K), 4);
      s.replaceChildren();
      for (let i = 0; i < 4; i++) {
        const cx = 125 + i * 250, cy = 112, R = 78, th = Math.pow(10000, (-2 * i) / 8);
        s.appendChild(svg("circle", { cx, cy, r: R, class: "dial" }));
        s.appendChild(svg("line", { x1: cx - R, x2: cx + R, y1: cy, y2: cy, class: "div" }));
        s.appendChild(svg("line", { x1: cx, x2: cx, y1: cy - R, y2: cy + R, class: "div" }));
        const vec = (x, y, cls) => {
          const L = Math.hypot(x, y) || 1, sc2 = (R - 6) / 1.4;
          s.appendChild(svg("line", { x1: cx, y1: cy, x2: cx + x * sc2, y2: cy - y * sc2, class: cls }));
          s.appendChild(svg("circle", { cx: cx + x * sc2, cy: cy - y * sc2, r: 4.5, class: cls + "d" }));
          return L;
        };
        vec(q[2 * i], q[2 * i + 1], "vq"); vec(k[2 * i], k[2 * i + 1], "vk");
        const t = mathText(svg("text", { x: cx, y: 18, class: "lab", "text-anchor": "middle" }), `pair ${i + 1}: θ_{${i + 1}} = ${th >= 0.01 ? fmt(th, 2) : fmt(th, 3)}`);
        s.appendChild(t);
        const part = q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1];
        const t2 = svg("text", { x: cx, y: 214, class: "num", "text-anchor": "middle" });
        t2.textContent = `turn between: ${fmt(((((N - M) * th) * 180) / Math.PI) % 360, 0)}°`;
        const t3 = svg("text", { x: cx, y: 232, class: "num", "text-anchor": "middle" });
        t3.textContent = `adds ${fmt(part, 3)} to the score`;
        s.append(t2, t3);
      }
      s.setAttribute("aria-label", `Query at ${M}, key at ${N}; score ${fmt(sc, 4)}.`);
      const key = N - M;
      note.textContent = last && last.off === key && last.m !== M
        ? `Both positions moved, the offset stayed ${key}, and the score is still ${fmt(sc, 4)}: only n − m reaches the dot product (Eq. 16).`
        : `Each pair turns by its own angle; the dot product sees only the angle between q and k in each pair, which is (n − m)·θᵢ. Try “Shift both”.`;
      last = { off: key, m: M };
      // decay chart with the current distance marked
      dc.replaceChildren();
      dc.appendChild(svg("line", { x1: X0, x2: X0 + XW, y1: Y0, y2: Y0, class: "div" }));
      dc.appendChild(svg("polyline", { points: curve.map((v, r) => `${xr(r).toFixed(1)},${yv(v).toFixed(1)}`).join(" "), class: "decay" }));
      for (const r of [0, 64, 128, 192, 256]) {
        const t = svg("text", { x: xr(r), y: Y0 + 18, class: "num", "text-anchor": "middle" }); t.textContent = String(r); dc.appendChild(t);
      }
      const yl = svg("text", { x: X0 - 8, y: yv(top) + 4, class: "num", "text-anchor": "end" }); yl.textContent = fmt(top, 1); dc.appendChild(yl);
      const xl = svg("text", { x: X0 + XW, y: Y0 - 8, class: "num", "text-anchor": "end" }); xl.textContent = "relative distance |n − m|"; dc.appendChild(xl);
      const r0 = Math.abs(key);
      dc.appendChild(svg("line", { x1: xr(r0), x2: xr(r0), y1: Y0, y2: yv(curve[r0]), class: "mark" }));
      dc.appendChild(svg("circle", { cx: xr(r0), cy: yv(curve[r0]), r: 5, class: "markd" }));
      const ml = svg("text", { x: xr(r0) + 8, y: yv(curve[r0]) - 8, class: "num" }); ml.textContent = `|n − m| = ${r0}: ${fmt(curve[r0], 1)}`; dc.appendChild(ml);
    }
    m.addEventListener("input", update); n.addEventListener("input", update);
    update();
    root.appendChild(w);
  }

  // ---------------------------------------------------------------- Level 0 widgets (kv-core.js, tests/js/kv-core.test.cjs)
  function needCore() { if (!KV) throw new Error("kv-core.js is not loaded"); return KV; }
  function hbar(label, value, max, color) {  // one labelled horizontal bar, width proportional to value
    const pct = max > 0 ? Math.max(0.4, (100 * value) / max) : 0;
    return el("div", { class: "lv-bar" }, [
      el("span", { class: "lv-lab", text: label }),
      el("span", { class: "lv-track" }, [el("span", { style: `width:${pct}%;background:var(${color})` })]),
      el("b", { text: fmt(value) }),
    ]);
  }

  // K01: naive vs cached work, in rows and reads (no timings: those are measured in sessions/01)
  function naivecached(root) {
    const C = needCore();
    const w = frame("Naive vs cached decode: count the work",
      "Work units, not seconds. One row is the key and value of one position in one layer. Drag the number of generated tokens.");
    const N = el("input", { type: "range", min: 8, max: 256, step: 1, value: 32 });
    const No = el("output"), P = num(1, 1, 4096);
    w.appendChild(el("div", { class: "row" }, [el("label", {}, [el("span", {}, ["Generated tokens N = ", No]), N]), field("Prompt tokens P", P)]));
    const [s1, o1] = stat("K/V rows, no cache"), [s2, o2] = stat("K/V rows, with cache"), [s3, o3] = stat("Rows saved");
    const [s4, o4] = stat("Keys read by the newest query (both)"), [s5, o5] = stat("Causal scores, no cache");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3, s4, s5]));
    const bars = el("div", { class: "lv-bars" });
    w.appendChild(bars);
    const tbl = el("table", { class: "tbl" });
    w.appendChild(el("div", { class: "lv-tblwrap" }, [tbl]));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    const POINTS = [8, 32, 128, 256];
    function update() {
      const n = +N.value, p = Math.max(1, Math.round(+P.value) || 1), r = C.naiveVsCached(p, n);
      No.textContent = String(n);
      o1.textContent = fmt(r.naiveRows); o2.textContent = fmt(r.cachedRows);
      o3.textContent = fmt(r.naiveRows / r.cachedRows, 1) + "× fewer";
      o4.textContent = fmt(r.keyReads); o5.textContent = fmt(r.naiveScores);
      bars.replaceChildren(
        hbar("rows, no cache", r.naiveRows, r.naiveRows, "--ie-waste"),
        hbar("rows, cache", r.cachedRows, r.naiveRows, "--ie-memory"),
        hbar("keys read, cache", r.keyReads, r.naiveRows, "--ie-compute"));
      tbl.innerHTML = "<tr><th>N (P = 1)</th><th>Rows, no cache: N(N+1)/2</th><th>Rows, cache: N</th><th>Keys read, cache</th></tr>" +
        POINTS.map((k) => {
          const q = C.naiveVsCached(1, k), on = p === 1 && k === n ? ' style="font-weight:700"' : "";
          return `<tr${on}><td>${k}</td><td>${fmt(q.naiveRows)}</td><td>${fmt(q.cachedRows)}</td><td>${fmt(q.keyReads)}</td></tr>`;
        }).join("");
      note.textContent = `The cache cuts K/V rows from ${fmt(r.naiveRows)} to ${fmt(r.cachedRows)}, but the newest query still reads every past key: ${fmt(r.keyReads)} reads either way. Attention stays quadratic in total; the cache only stops the recomputation.`;
    }
    N.addEventListener("input", update); P.addEventListener("input", update);
    update();
    root.appendChild(w);
  }

  // K04: roofline playground. Log-log plot of attainable TFLOP/s against intensity.
  function rooflineplay(root) {
    const C = needCore();
    const w = frame("Roofline playground",
      "Attainable = min(peak, intensity × bandwidth). Ridge = peak ÷ bandwidth. Add an achieved figure to see the difference between % of peak and % of the roof.");
    const PRESETS = {
      big: { peak: 1000, bw: 500, ai: 10, ach: "" },
      small: { peak: 100, bw: 500, ai: 10, ach: 4.5 },
      h100: { peak: 989, bw: 3350, ai: 1.1, ach: "" },
    };
    const preset = select([["big", "1000 TFLOPS / 500 GB/s"], ["small", "100 TFLOPS / 500 GB/s, achieved 4.5"],
      ["h100", "H100 SXM BF16, Llama-3-8B decode B = 1"], ["custom", "Custom"]], "small");
    const peak = num(100, 0.1, 100000, 0.1), bw = num(500, 1, 100000), ai = num(10, 0.01, 100000, 0.01);
    const ach = el("input", { type: "number", min: 0, step: 0.1, value: 4.5, inputmode: "decimal", placeholder: "optional" });
    w.appendChild(el("div", { class: "row" }, [field("Preset", preset), field("Peak TFLOPS", peak), field("Bandwidth GB/s", bw),
      field("Intensity (FLOP per byte)", ai), field("Achieved TFLOPS", ach)]));
    const [s1, o1] = stat("Ridge (FLOP per byte)"), [s2, o2] = stat("Attainable TFLOPS"), [s3, o3] = stat("% of peak");
    const [s4, o4] = stat("Bound"), [s5, o5] = stat("Achieved, % of peak"), [s6, o6] = stat("Achieved, % of roof");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3, s4, s5, s6]));
    const s = svg("svg", { viewBox: "0 0 640 260", role: "img" });
    w.appendChild(el("div", { class: "ie-fig lv-plot" }, [s]));
    w.appendChild(el("div", { class: "legend", html:
      '<span><i style="background:var(--ie-memory)"></i>where the roof puts you (memory-bound)</span><span><i style="background:var(--ie-compute)"></i>same, compute-bound</span><span><i style="background:var(--ie-waste)"></i>what you achieved</span>' }));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    const X0 = 64, X1 = 624, Y0 = 220, Y1 = 22, XMIN = -1, XMAX = 4;
    function update() {
      const pk = +peak.value, b = +bw.value, I = +ai.value, a = ach.value === "" ? undefined : +ach.value;
      if (!(pk > 0 && b > 0 && I > 0)) return;
      const r = C.roofline(pk, b, I, a);
      o1.textContent = fmt(r.ridge, 1); o2.textContent = fmt(r.attainable, 3); o3.textContent = fmt(r.pctPeak, 2) + " %";
      o4.textContent = r.bound === "balanced" ? "balanced (at the ridge)" : r.bound + "-bound";
      o5.textContent = r.achievedPctPeak === undefined ? "–" : fmt(r.achievedPctPeak, 2) + " %";
      o6.textContent = r.achievedPctRoof === undefined ? "–" : fmt(r.achievedPctRoof, 1) + " %";
      // y axis: decades from the bandwidth roof at intensity 0.1 up to the peak
      const YMIN = Math.floor(Math.log10((0.1 * b) / 1000)), YMAX = Math.ceil(Math.log10(pk) + 0.01);
      const X = (v) => X0 + ((Math.log10(v) - XMIN) / (XMAX - XMIN)) * (X1 - X0);
      const Y = (v) => Y0 - ((Math.log10(v) - YMIN) / (YMAX - YMIN)) * (Y0 - Y1);
      s.replaceChildren();
      const t = (x, y, str, cls, anchor) => { const n = svg("text", { x, y, class: cls || "t-sm", "text-anchor": anchor || "middle" }); n.textContent = str; s.appendChild(n); };
      for (let e = XMIN; e <= XMAX; e++) { s.appendChild(svg("line", { x1: X(10 ** e), x2: X(10 ** e), y1: Y0, y2: Y1, class: "rule" })); t(X(10 ** e), Y0 + 16, fmt(10 ** e, 1)); }
      for (let e = YMIN; e <= YMAX; e++) { s.appendChild(svg("line", { x1: X0, x2: X1, y1: Y(10 ** e), y2: Y(10 ** e), class: "rule" })); t(X0 - 6, Y(10 ** e) + 4, fmt(10 ** e, 3), "t-sm", "end"); }
      t((X0 + X1) / 2, Y0 + 34, "intensity, FLOP per byte (log)");
      t(X0 - 6, Y1 - 8, "TFLOPS (log)", "t-sm", "start");
      const xr = Math.min(10 ** XMAX, Math.max(10 ** XMIN, r.ridge));
      const pts = [[10 ** XMIN, Math.max(10 ** YMIN, (10 ** XMIN * b) / 1000)], [xr, Math.min(pk, (xr * b) / 1000)], [10 ** XMAX, pk]];
      s.appendChild(svg("polyline", { points: pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" "), class: "ln", style: "stroke-width:2.2" }));
      if (r.ridge >= 10 ** XMIN && r.ridge <= 10 ** XMAX) {
        s.appendChild(svg("line", { x1: X(r.ridge), x2: X(r.ridge), y1: Y0, y2: Y(pk), class: "ln-d" }));
        t(X(r.ridge), Y(pk) - 6, "ridge " + fmt(r.ridge, 1));
      }
      if (I >= 10 ** XMIN && I <= 10 ** XMAX) {
        s.appendChild(svg("circle", { cx: X(I), cy: Y(r.attainable), r: 6, class: r.bound === "compute" ? "f-compute" : "f-memory" }));
        if (a > 0 && a <= 10 ** YMAX) s.appendChild(svg("circle", { cx: X(I), cy: Y(Math.max(a, 10 ** YMIN)), r: 4.5, class: "f-waste" }));
      }
      s.setAttribute("aria-label", `Roofline: ridge ${fmt(r.ridge, 1)} FLOP per byte; at intensity ${fmt(I, 2)} the roof allows ${fmt(r.attainable, 3)} TFLOPS.`);
      note.textContent = (r.bound === "memory"
        ? `Below the ridge: the bus caps you at ${fmt(r.attainable, 3)} TFLOPS. More peak TFLOPS changes nothing here; more bandwidth or more FLOPs per byte does.`
        : `At or above the ridge: the tensor cores are the limit. Fewer FLOPs or a faster chip helps; more bandwidth does not.`) +
        (r.achievedPctRoof === undefined ? "" : ` Achieved ${fmt(a, 2)} TFLOPS is ${fmt(r.achievedPctPeak, 2)} % of peak and ${fmt(r.achievedPctRoof, 1)} % of what the roof allows at this intensity.`);
    }
    function load(k) { const v = PRESETS[k]; if (!v) return; peak.value = v.peak; bw.value = v.bw; ai.value = v.ai; ach.value = v.ach; }
    preset.addEventListener("change", () => { load(preset.value); update(); });
    [peak, bw, ai, ach].forEach((n) => n.addEventListener("input", () => { preset.value = "custom"; update(); }));
    load("small"); update();
    root.appendChild(w);
  }

  // K04: latency budget. TTFT = queue + prefill (arrival to first token); E2E = TTFT + (N - 1) TPOT.
  function latency(root) {
    const C = needCore();
    const w = frame("Latency budget",
      "TTFT = queue + prefill (the first token comes from the prefill). E2E = TTFT + (N − 1) × TPOT. Tokens per second for one stream = 1000 ÷ TPOT (in ms).");
    const PRESETS = { a: [0, 500, 25, 200], b: [0, 500, 25, 100], c: [0, 0, 30, 101], d: [3000, 1000, 20, 200] };
    const preset = select([["a", "Prefill 500 ms, TPOT 25 ms, 200 tokens"], ["b", "Same, 100 tokens"],
      ["c", "30 ms per token, 100 more tokens"], ["d", "TTFT 4 s (3 s queue), TPOT 20 ms"], ["custom", "Custom"]], "a");
    const q = num(0, 0, 600000), pre = num(500, 0, 600000), tpot = num(25, 0.1, 10000, 0.1), n = num(200, 1, 100000);
    w.appendChild(el("div", { class: "row" }, [field("Preset", preset), field("Queue (ms)", q), field("Prefill (ms)", pre),
      field("TPOT (ms)", tpot), field("Output tokens N", n)]));
    const [s0, o0] = stat("TTFT = queue + prefill"), [s1, o1] = stat("E2E latency");
    const [s2, o2] = stat("Decode tokens/s, one stream"), [s3, o3] = stat("Tokens/s including TTFT");
    w.appendChild(el("div", { class: "out" }, [s0, s1, s2, s3]));
    const bar = el("div", { class: "bar", role: "img" });
    w.appendChild(bar);
    w.appendChild(el("div", { class: "legend", html:
      '<span><i style="background:var(--ie-shared)"></i>queue</span><span><i style="background:var(--ie-compute)"></i>prefill (gives the first token)</span><span><i style="background:var(--ie-memory)"></i>(N − 1) × TPOT (decode)</span>' }));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    function update() {
      const Q = Math.max(0, +q.value), F = Math.max(0, +pre.value), P = +tpot.value, N = Math.max(1, Math.round(+n.value));
      if (!(P > 0)) return;
      const r = C.latencyBudget(Q, F, P, N), dec = (N - 1) * P, tot = r.e2e || 1;
      o0.textContent = fmt(r.ttft, 1) + " ms"; o1.textContent = fmt(r.e2e, 1) + " ms"; o2.textContent = fmt(r.tps, 1);
      o3.textContent = Number.isFinite(r.overallTps) ? fmt(r.overallTps, 1) : "–";
      bar.replaceChildren(
        el("span", { style: `width:${(100 * Q) / tot}%;background:var(--ie-shared)` }),
        el("span", { style: `width:${(100 * F) / tot}%;background:var(--ie-compute)` }),
        el("span", { style: `width:${(100 * dec) / tot}%;background:var(--ie-memory)` }));
      bar.setAttribute("aria-label", `queue ${fmt(Q)} ms, prefill ${fmt(F)} ms, decode ${fmt(dec)} ms`);
      note.textContent = `TTFT ${fmt(r.ttft, 1)} + ${fmt(N - 1)} × ${fmt(P, 1)} = ${fmt(r.e2e, 1)} ms. ` +
        (dec >= r.ttft ? "Decode dominates: cut TPOT, which means fewer bytes read per step." : "TTFT dominates: look at the queue, the prompt length and prefix reuse.");
    }
    function load(k) { const v = PRESETS[k]; if (!v) return; [q.value, pre.value, tpot.value, n.value] = v; }
    preset.addEventListener("change", () => { load(preset.value); update(); });
    [q, pre, tpot, n].forEach((x) => x.addEventListener("input", () => { preset.value = "custom"; update(); }));
    update();
    root.appendChild(w);
  }

  // K04, reusable in K15: the memory hierarchy, fastest and smallest at the top. Renders an inline SVG
  // that follows the --ie-* tokens (light and dark). Mount with <div data-widget="memhier"></div>,
  // inside <figure class="ie-fig"> with your own figcaption. Tier data: IEKv.TIERS in kv-core.js.
  // K15 mounts it with data-tiers="g": the same ladder plus networked storage, with G1-G4 marked.
  function memhier(root) {
    const C = needCore(), G = root.dataset.tiers === "g", T = G ? C.TIERS_G : C.TIERS, RH = 46, GAP = 8, TOP = 30;
    const H = TOP + T.length * (RH + GAP) + 8, STEP = Math.min(56, 300 / (T.length - 1));
    const s = svg("svg", { viewBox: `0 0 640 ${H}`, role: "img",
      "aria-label": "Memory hierarchy, fastest first: " + T.map((t) => `${t.g ? t.g + " " : ""}${t.name}, ${t.cap}, ${t.bw}`).join("; ") + ". Typical orders of magnitude." });
    const t = (x, y, str, cls, anchor) => { const n = svg("text", { x, y, class: cls || "t-sm", "text-anchor": anchor || "middle" }); n.textContent = str; s.appendChild(n); };
    t(320, 16, "Typical orders of magnitude, datacenter GPU server. Check your own datasheet.");
    T.forEach((tier, i) => {
      const wd = 300 + i * STEP, x = 340 - wd / 2, y = TOP + i * (RH + GAP);
      const cls = i < 2 ? "compute" : i === 2 ? "memory" : tier.link ? "shared" : "box";
      const r = svg("rect", { x, y, width: wd, height: RH, rx: 5, class: cls });
      if (tier.link) r.setAttribute("stroke-dasharray", "5 4");
      s.appendChild(r);
      t(340, y + 19, tier.name + " · " + tier.where, "t-b");
      t(340, y + 36, tier.cap + " · " + tier.bw);
      if (tier.g) t(x + wd - 10, y + 28, tier.g, "t-b", "end");
    });
    t(8, TOP + 14, "faster", "t-sm", "start"); t(8, H - 10, "bigger", "t-sm", "start");
    s.appendChild(svg("line", { x1: 22, x2: 22, y1: TOP + 22, y2: H - 24, class: "ln" }));
    root.appendChild(el("div", { class: "ie-fig" }, [s]));
  }

  // K05: GQA keeps query diversity. 4 query heads, d = 2, 3 cached keys. Group size g decides which
  // KV head each query reads (head i -> floor(i / g)). Maths: kv-core.js gqaRows (tests/js/kv-core.test.cjs).
  function gqadiversity(root) {
    const C = needCore();
    const w = frame("Shared keys, different questions",
      "Four query heads, two numbers each, and three cached tokens. With MQA all four heads read the same keys K₀, yet each head's softmax row differs, because its query differs. Edit any number.");
    const HQ = 4, T = 3, D = 2;
    const Q0 = [[1, 0], [0, 1], [1, 1], [-1, 0.5]];
    const KX = [[[1, 0], [0, 1], [0.5, 0.5]], [[0, 1], [1, 0], [-1, 1]], [[1, 1], [1, -1], [0, 1]], [[-1, 0], [0, -1], [1, 0]]];
    const qIn = Q0.map((q) => q.map((v) => el("input", { type: "number", value: v, step: 0.5, min: -9, max: 9, inputmode: "decimal", "aria-label": "query value" })));
    const kIn = KX[0].map((k) => k.map((v) => el("input", { type: "number", value: v, step: 0.5, min: -9, max: 9, inputmode: "decimal", "aria-label": "shared key value" })));
    const gSel = select([["1", "g = 1 (MHA: 4 KV heads)"], ["2", "g = 2 (GQA: 2 KV heads)"], ["4", "g = 4 (MQA: 1 KV head)"]], "4");
    const mqa = el("input", { type: "checkbox", checked: "" });
    const vecRow = (label, ins) => el("div", { class: "gd-vec" }, [el("span", { text: label }), ...ins]);
    w.appendChild(el("div", { class: "row" }, [field("Group size g (query heads per KV head)", gSel),
      el("label", { style: "flex-direction:row;align-items:center;gap:.4rem" }, [mqa, "MQA (all heads share one K/V head)"])]));
    w.appendChild(el("div", { class: "gd-grid" }, [
      el("div", {}, [el("b", { text: "Queries (one per head)" }), ...qIn.map((ins, i) => vecRow(`q${"₀₁₂₃"[i]}`, ins))]),
      el("div", {}, [el("b", { text: "Shared keys K₀ (one per token)" }), ...kIn.map((ins, j) => vecRow(`k${"₀₁₂"[j]}`, ins)),
        el("p", { class: "gd-note", text: "With g = 1 or 2, the other KV heads use fixed keys K₁–K₃ (hover a row to see them)." })]),
    ]));
    const [s1, o1] = stat("KV heads cached"), [s2, o2] = stat("Cache vs MHA"), [s3, o3] = stat("Distinct attention rows");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3]));
    const tbl = el("table", { class: "tbl gd-tbl" });
    w.appendChild(el("div", { class: "lv-tblwrap" }, [tbl]));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    const v = (n) => { const x = +n.value; return Number.isFinite(x) ? x : 0; };
    let lastG = 2;   // the non-MQA group size to restore when MQA is unticked
    function update() {
      const g = mqa.checked ? HQ : +gSel.value;
      gSel.value = String(g); gSel.disabled = mqa.checked;
      const Q = qIn.map((ins) => ins.map(v)), K0 = kIn.map((ins) => ins.map(v));
      const rows = C.gqaRows(Q, [K0, KX[1], KX[2], KX[3]], g);
      const distinct = new Set(rows.map((r) => r.row.map((x) => x.toFixed(3)).join(","))).size;
      o1.textContent = `${HQ / g} of ${HQ}`; o2.textContent = `1/${g}`; o3.textContent = `${distinct} of ${HQ}`;
      tbl.innerHTML = `<tr><th>Head → K/V</th>${Array.from({ length: T }, (_, j) => `<th>token ${j}</th>`).join("")}</tr>` +
        rows.map((r, i) => {
          const keys = (r.kv === 0 ? K0 : KX[r.kv]).map((k) => `[${k.join(", ")}]`).join(" ");
          return `<tr title="K${r.kv} = ${keys}"><td style="white-space:nowrap">q${i} → ${r.kv}</td>` +
            r.row.map((x) => `<td><span class="gd-cell"><span style="width:${(100 * x).toFixed(1)}%"></span></span>${x.toFixed(3)}</td>`).join("") + "</tr>";
        }).join("");
      note.textContent = g === HQ
        ? `MQA: all ${HQ} heads read K₀, and ${distinct} of the rows still differ. Query diversity survives. What is lost is key/value diversity: no head can have keys of its own, which is why GQA is not lossless.`
        : `g = ${g}: ${HQ / g} KV heads, each read by ${g} query heads. The cache holds 1/${g} of MHA's keys and values; every head keeps its own query.`;
      tbl.setAttribute("aria-label", "Attention weights per head: " + rows.map((r, i) => `head ${i}: ${r.row.map((x) => x.toFixed(2)).join(", ")}`).join("; "));
    }
    [...qIn.flat(), ...kIn.flat()].forEach((n) => n.addEventListener("input", update));
    gSel.addEventListener("change", () => { if (+gSel.value < HQ) lastG = +gSel.value; update(); });
    mqa.addEventListener("change", () => { if (!mqa.checked) gSel.value = String(lastG); update(); });
    update();
    root.appendChild(w);
  }

  // K15: recompute or load? The KV of a cached prefix sits in a slower tier. Bring it back over the
  // tier's link, or recompute it at the H100's BF16 peak. Maths: kv-core.js tierChoice and kvprSplit
  // (tests/js/kv-core.test.cjs; tests/test_tiers.py checks them against src/inference_lab/tiers.py).
  function tierchoice(root) {
    const C = needCore(), PEAK = 989;
    const w = frame("Recompute or load?",
      "The KV of a cached prefix sits in a slower tier. Load it back over the tier's link, or recompute it from the tokens on an H100 (989 TFLOP/s BF16 peak, linear layers only). Pick a model, a context length and a tier.");
    const model = select(C.TIER_MODELS.map((m) => [m.id, m.name]), "toy7b");
    const tokens = num(100000, 1, 10000000);
    const tier = select(C.TIER_GBS.map((t) => [t.g, `${t.g} · ${t.name} (${fmt(t.gbs)} GB/s)`]).concat([["custom", "Custom bandwidth"]]), "G2");
    const gbs = num(64, 0.01, 100000, 0.01);
    w.appendChild(el("div", { class: "row" }, [field("Model", model), field("Context tokens", tokens), field("Tier", tier), field("Link GB/s", gbs)]));
    const [s1, o1] = stat("KV to bring back"), [s2, o2] = stat("Load time"), [s3, o3] = stat("Recompute time");
    const [s4, o4] = stat("Winner"), [s5, o5] = stat("Crossover bandwidth"), [s6, o6] = stat("KVPR: recompute share");
    w.appendChild(el("div", { class: "out" }, [s1, s2, s3, s4, s5, s6]));
    const bars = el("div", { class: "lv-bars" });
    w.appendChild(bars);
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    const ms = (x) => (x >= 1 ? fmt(x, 2) + " s" : fmt(x * 1e3, 1) + " ms");
    function update() {
      const m = C.TIER_MODELS.find((x) => x.id === model.value), T = Math.max(1, Math.round(+tokens.value) || 1), B = +gbs.value;
      if (!(B > 0)) {                       // no stale numbers: clear everything and say why
        [o1, o2, o3, o4, o5, o6].forEach((o) => { o.textContent = "–"; });
        bars.replaceChildren();
        note.textContent = "Enter a link bandwidth above 0 GB/s.";
        return;
      }
      const r = C.tierChoice(m.bpt, m.active, PEAK, T, B), k = C.kvprSplit(r.recPerTok, r.loadPerTok, T);
      o1.textContent = fmt(r.kvBytes / 1e9, 2) + " GB"; o2.textContent = ms(r.loadS); o3.textContent = ms(r.recomputeS);
      o4.textContent = r.winner === "load" ? "load it" : "recompute it";
      o5.textContent = fmt(r.crossoverGbs, 2) + " GB/s";
      o6.textContent = `${fmt(100 * k.frac, 1)} % → ${ms(k.timeS)}`;
      const top = Math.max(r.loadS, r.recomputeS);
      bars.replaceChildren(
        hbar("load (ms)", r.loadS * 1e3, top * 1e3, "--ie-memory"),
        hbar("recompute (ms)", r.recomputeS * 1e3, top * 1e3, "--ie-compute"),
        hbar("KVPR overlap (ms)", k.timeS * 1e3, top * 1e3, "--ie-shared"));
      note.textContent = `${fmt(T)} tokens × ${fmt(m.bpt)} B = ${fmt(r.kvBytes / 1e9, 2)} GB. Loading at ${fmt(B, 2)} GB/s takes ${ms(r.loadS)}; recomputing ` +
        `${fmt(T)} × 2 × ${fmt(m.active / 1e9, 1)}B FLOPs at 989 TFLOP/s takes ${ms(r.recomputeS)}. ` +
        (r.winner === "load" ? `Any link faster than ${fmt(r.crossoverGbs, 2)} GB/s beats recomputing, so load.` : `The link is below the ${fmt(r.crossoverGbs, 2)} GB/s crossover, so recompute (or split the work, KVPR).`) +
        " Real prefill runs below peak, so real recompute is slower and loading wins more often than this.";
    }
    tier.addEventListener("change", () => { const t = C.TIER_GBS.find((x) => x.g === tier.value); if (t) gbs.value = t.gbs; update(); });
    gbs.addEventListener("input", () => { tier.value = "custom"; update(); });
    model.addEventListener("change", update); tokens.addEventListener("input", update);
    update();
    root.appendChild(w);
  }

  // Foundations page: one query against four cached keys in 2-D. Turn the query, stretch it, change
  // the temperature, mask the future. Maths: kv-core.js attendRow (tests/js/kv-core.test.cjs).
  function attnlab(root) {
    const C = needCore();
    const w = frame("Attention lab: one query, four keys",
      "Each token's key is an arrow (amber). The asking token's query is the teal arrow. The score is the dot product q · k: large when the arrows point the same way and are long. Softmax turns the scores into weights that sum to 1.");
    const TOK = ["The", "cat", "sat", "down"], KEYS = [[1.6, 0.2], [0.3, 1.7], [-1.2, 1.0], [1.1, -1.1]];
    const ang = el("input", { type: "range", min: 0, max: 359, step: 1, value: 60, "aria-label": "Query direction in degrees" });
    const len = el("input", { type: "range", min: 0, max: 4, step: 0.1, value: 1.5, "aria-label": "Query length" });
    const tmp = el("input", { type: "range", min: 0.25, max: 4, step: 0.25, value: 1, "aria-label": "Temperature" });
    const who = select(TOK.map((t, i) => [String(i), `${i} · "${t}"`]), "3");
    const causal = el("input", { type: "checkbox", checked: "" }), scale = el("input", { type: "checkbox", checked: "" });
    const ao = el("output"), lo = el("output"), to = el("output");
    w.appendChild(el("div", { class: "row" }, [
      el("label", {}, [el("span", {}, ["Query direction ", ao]), ang]),
      el("label", {}, [el("span", {}, ["Query length ", lo]), len]),
      el("label", {}, [el("span", {}, ["Temperature τ ", to]), tmp]),
      field("Asking token (position)", who),
    ]));
    w.appendChild(el("div", { class: "row", style: "margin-top:.5rem" }, [
      el("label", { style: "flex-direction:row;align-items:center;gap:.4rem" }, [causal, "Causal mask (hide later tokens)"]),
      el("label", { style: "flex-direction:row;align-items:center;gap:.4rem" }, [scale, "Divide by √d_k (d_k = 2)"]),
    ]));
    const s = svg("svg", { viewBox: "0 0 300 300", class: "al-svg", role: "img" });
    const tbl = el("table", { class: "tbl gd-tbl" });
    w.appendChild(el("div", { class: "al-grid" }, [s, el("div", { class: "lv-tblwrap" }, [tbl])]));
    const [f1, o1] = stat("Most attended token"), [f2, o2] = stat("Its weight"), [f3, o3] = stat("Effective tokens read (1 / Σw²)");
    w.appendChild(el("div", { class: "out" }, [f1, f2, f3]));
    const note = el("p", { class: "log", "aria-live": "polite" });
    w.appendChild(note);
    const U = 34, O = 150, P = (x, y) => [O + U * x, O - U * y];   // |q| ≤ 4 stays inside the 300 × 300 plane
    function arrow(x, y, cls, label, ghost) {
      const [x2, y2] = P(x, y), g = svg("g", { class: cls + (ghost ? " al-ghost" : "") });
      g.appendChild(svg("line", { x1: O, y1: O, x2, y2 }));
      const a = Math.atan2(y2 - O, x2 - O), h = 9;
      g.appendChild(svg("polygon", { points: [[x2, y2], [x2 - h * Math.cos(a - 0.4), y2 - h * Math.sin(a - 0.4)],
        [x2 - h * Math.cos(a + 0.4), y2 - h * Math.sin(a + 0.4)]].map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ") }));
      if (label) {
        const t = svg("text", { x: (x2 + 12 * Math.cos(a)).toFixed(1), y: (y2 + 12 * Math.sin(a) + 4).toFixed(1), "text-anchor": "middle" });
        t.textContent = label; g.appendChild(t);
      }
      return g;
    }
    function update() {
      const th = (+ang.value * Math.PI) / 180, L = +len.value, T = +tmp.value, i = +who.value;
      ao.textContent = `${ang.value}°`; lo.textContent = L.toFixed(1); to.textContent = T.toFixed(2);
      const q = [L * Math.cos(th), L * Math.sin(th)];
      const vis = causal.checked ? i + 1 : TOK.length;
      const r = C.attendRow(q, KEYS, { scale: scale.checked, temp: T, visible: vis });
      s.replaceChildren();
      s.appendChild(svg("line", { x1: 10, y1: O, x2: 290, y2: O, class: "al-axis" }));
      s.appendChild(svg("line", { x1: O, y1: 10, x2: O, y2: 290, class: "al-axis" }));
      KEYS.forEach((k, j) => s.appendChild(arrow(k[0], k[1], "al-k", `k ${TOK[j]}`, j >= vis)));
      if (L > 0) s.appendChild(arrow(q[0], q[1], "al-q", `q ${TOK[i]}`, false));
      const raw = KEYS.map((k) => k[0] * q[0] + k[1] * q[1]);
      tbl.innerHTML = "<tr><th>Key</th><th>q · k</th><th>Score</th><th>Weight</th></tr>" + KEYS.map((_, j) => {
        const m = j >= vis, wgt = r.weights[j];
        return `<tr${m ? ' class="al-masked"' : ""}><td>${j} · ${TOK[j]}</td><td>${raw[j].toFixed(2)}</td>` +
          `<td>${m ? "−∞ (masked)" : r.scores[j].toFixed(2)}</td>` +
          `<td><span class="gd-cell"><span style="width:${(100 * wgt).toFixed(1)}%"></span></span>${wgt.toFixed(3)}</td></tr>`;
      }).join("");
      let top = 0; r.weights.forEach((x, j) => { if (x > r.weights[top]) top = j; });
      const eff = 1 / r.weights.reduce((a, x) => a + x * x, 0);
      o1.textContent = `${top} · ${TOK[top]}`; o2.textContent = r.weights[top].toFixed(3); o3.textContent = `${eff.toFixed(2)} of ${vis}`;
      note.textContent = vis === 1 ? `"${TOK[i]}" is first, so with the causal mask it can only read itself: weight 1, whatever the query.`
        : L === 0 ? "A zero query scores every key 0, so attention is a plain average of the visible tokens."
        : eff > vis - 0.3 ? "Nearly uniform: the scores are close together. A longer query or a lower temperature would sharpen it."
        : r.weights[top] > 0.95 ? "Nearly one-hot: one key wins. Softmax is saturated here, so in training this row would barely learn."
        : `Mostly "${TOK[top]}", with some weight on the others. That blend of their values is what the token carries forward.`;
      s.setAttribute("aria-label", `Query of ${TOK[i]} at ${ang.value} degrees, length ${L.toFixed(1)}. Weights: ` +
        r.weights.map((x, j) => `${TOK[j]} ${x.toFixed(2)}`).join(", "));
    }
    [ang, len, tmp].forEach((n) => n.addEventListener("input", update));
    [who, causal, scale].forEach((n) => n.addEventListener("change", update));
    update();
    root.appendChild(w);
  }

  const WIDGETS = { kvcalc, allocator, prefix: prefixsim, batching, specdec, memmap, mlacalc, mlatape, mlarace, mlatoy, ropedial,
    "naive-vs-cached": naivecached, "roofline-play": rooflineplay, "latency-budget": latency, memhier,
    "gqa-diversity": gqadiversity, tierchoice, attnlab };
  function mount() {
    document.querySelectorAll("[data-widget]").forEach((n) => {
      if (n.dataset.mounted) return;
      const f = WIDGETS[n.dataset.widget];
      if (!f) return;
      n.dataset.mounted = "1";
      try { f(n); } catch (e) { n.textContent = "This interactive figure failed to load: " + e.message; }
    });
  }
  if (typeof document$ !== "undefined") document$.subscribe(mount);  // no emission on file://
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
