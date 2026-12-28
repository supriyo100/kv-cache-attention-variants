/* Re-lays out one section of an Excalidraw sheet for the page column. No DOM, no Excalidraw.
   Browser: window.XDLayout. Node: require() (tests/js/excalidraw-layout.test.cjs).

   A sheet section is up to 3,000 px wide and the page column is about 750. Scaling it would make
   the text unreadable, so the text keeps its size and the *positions* move:

   1. Split the section into blocks wherever an empty gutter runs through it and no arrow crosses.
      Blocks that are too wide side by side are packed into rows.
   2. Inside a block, every left/right edge is a point on a line. Points keep their order, so what
      was aligned stays aligned and an arrow that touched a box still touches it. Each label asks for
      the width it needs; the solver gives every point the leftmost position that honours all of them.
   3. Labels are wrapped to the width they got, and the same solver runs on the top/bottom edges.
   4. A chain too long for one row is cut where a single arrow crosses, and an elbow arrow joins the rows.

   Bars drawn to scale keep their proportions: a run of evenly spaced tick lines, or a "linear" hint,
   is stretched as one piece. check() reports anything lost, too small, overlapping or detached. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.XDLayout = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const LINE = 1.25, PAD = 9, GUTTER = 8, STACK = 34, TOUCH = 14, MAX_FONT = 18;
  const HEAD = /^\s*(?:(\d+)\s*(?:[.·]\s*|\s)|([①-⑳])\s*)/;
  const DEFAULTS = { width: 720, minFont: 14, goodEnough: 0.55, cap: 450, linear: [], keep: false, cuts: null, parts: null, move: null, linearY: [], split: null, skip: [], arrow: 44 };

  // ---- sections ------------------------------------------------------------------------------
  /** {n, title} from "3  Title", "3. Title", "3 · Title", "③ Title"; n is null when unnumbered. */
  function parseHeading(text) {
    const s = text.replace(/\s+/g, " ").trim(), m = s.match(HEAD);
    if (!m) return { n: null, title: s };
    return { n: m[1] !== undefined ? +m[1] : m[2].codePointAt(0) - 0x245f, title: s.slice(m[0].length) };
  }

  function bbox(e) {
    const p = e.points && e.points.length ? e.points : [[0, 0], [e.width, e.height]];
    const xs = p.map((q) => e.x + q[0]), ys = p.map((q) => e.y + q[1]);
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
  }
  const isText = (e) => e.type === "text", isPath = (e) => e.type === "arrow" || e.type === "line";
  const isBox = (e) => !isText(e) && !isPath(e);
  const cx = (b) => (b[0] + b[2]) / 2, cy = (b) => (b[1] + b[3]) / 2;
  const holds = (o, i, t = 1) => i[0] >= o[0] - t && i[1] >= o[1] - t && i[2] <= o[2] + t && i[3] <= o[3] + t;

  /** The box each label is written in: Excalidraw's own link, else the smallest box around it that
      holds nothing but text (a frame with other boxes inside is not the label's box). */
  function owners(els) {
    const byId = new Map(els.map((e) => [e.id, e])), boxes = els.filter(isBox).map((e) => [e, bbox(e)]);
    const frame = new Set(boxes.filter(([a, A]) => boxes.some(([b, B]) => a !== b && holds(A, B) && !(holds(B, A)))).map(([a]) => a));
    const own = new Map();
    for (const t of els.filter(isText)) {
      const linked = t.containerId && byId.get(t.containerId);
      if (linked) { if (isBox(linked)) own.set(t, linked); continue; }
      const T = bbox(t);
      const fit = boxes.filter(([b, B]) => !frame.has(b) && holds(B, T, 2)).sort((a, b) => (a[1][2] - a[1][0]) * (a[1][3] - a[1][1]) - (b[1][2] - b[1][0]) * (b[1][3] - b[1][1]));
      // several labels in one box are placed on their own, like in a frame
      if (fit.length && !els.some((o) => o !== t && isText(o) && holds(fit[0][1], bbox(o), 2))) own.set(t, fit[0][0]);
    }
    return own;
  }

  // ---- text ----------------------------------------------------------------------------------
  /** Labels whose columns are lined up with typed spaces, in one label or across a stack of them.
      Re-flowing one would scramble the table, so these keep their lines. */
  function typedTables(els) {
    const texts = els.filter(isText), rows = [];
    for (const e of texts) for (const l of e.text.split("\n")) {
      const cols = []; for (const m of l.matchAll(/\S( {2,})(?=\S)/g)) cols.push(m.index + 1 + m[1].length);
      rows.push({ e, cols, group: `${Math.round(e.x / 4)}/${e.fontSize}` });
    }
    const out = new Set();
    for (const a of rows) {
      const mates = (k) => rows.filter((b) => b !== a && b.group === a.group && a.cols.filter((c) => b.cols.includes(c)).length >= k);
      if (a.cols.length && (mates(1).filter((b) => b.e === a.e).length >= 2 || mates(2).length >= 2)) out.add(a.e);
    }
    // a row of the same table that happens to have no wide gap
    const bars = rows.filter((r) => out.has(r.e) && /\S +\| /.test(r.e.text) && !r.e.text.includes("\n"));
    for (const a of rows) if (/\S +\| /.test(a.e.text) && bars.filter((b) => b.group === a.group).length >= 2) out.add(a.e);
    return out;
  }
  /** Words, with long shape expressions like (B,32,1,T)@(B,1,T,128) broken before @ and →. */
  const words = (line) => line.trim().split(/\s+/).flatMap((w) => (w.length > 14 ? w.split(/(?=[@→])|(?<=\)=)/) : [w]));
  function wrap(text, max, width, table = false) {
    const src = text.split("\n").flatMap((l) => {
      if (table || width(l) <= max) return [l];
      const ind = l.match(/^\s*/)[0]; // a note set apart by a wide gap gets its own line
      return l.trim().replace(/ {3,}([·|]) {3,}/g, "   $1 ").split(/ {3,}(?![=≈<>])/).map((p, k) => (k ? ind + "    " : ind) + p);
    }), out = [];
    for (let i = 0; i < src.length; i++) {
      let line = src[i];
      if (width(line) <= max) { out.push(line); continue; }
      // a sentence that was broken by hand flows on, so wrapping leaves no one-word lines
      while (i + 1 < src.length && /^[a-z]\S* \S+ /.test(src[i + 1]) && !/^\S+ [=:]|\S {2,}\S/.test(src[i + 1]) && !table) line += " " + src[++i];
      const indent = line.match(/^\s*/)[0];
      // a typed row breaks between its columns, and the rest hangs under the text it belongs to
      const parts = table ? line.trim().split(/\S +\| /.test(line) ? /(?=\| )/ : /(?<=\S)(?= )/) : null;
      const hang = table ? " ".repeat(Math.max(4, (line.match(/^.{0,24}?\s[:=] +/) || [""])[0].length)) : indent;
      let cur = indent;
      for (const w of parts || words(line)) {
        const glued = !parts && /^[@→]/.test(w) && w.length > 1;
        const next = cur.trim() ? (parts || glued ? cur + w : cur + " " + w) : cur + w.trimStart();
        if (cur.trim() && width(next.trimEnd()) > max) { out.push(cur.trimEnd()); cur = hang + w.trimStart(); } else cur = next;
      }
      out.push(cur);
    }
    return out;
  }
  /** A typed table wider than the column: blank columns shrink first, then the gaps within a line. */
  function tighten(text, fits, alone = true) {
    let lines = text.split("\n");
    const over = () => !fits(lines);
    if (!over()) return text;
    const n = Math.max(...lines.map((l) => l.length)), blank = (i) => lines.every((l) => (l[i] ?? " ") === " ");
    const cut = new Set();
    for (let i = 0, run = 0; i < n; i++) { run = blank(i) ? run + 1 : 0; if (run > 3) cut.add(i); }
    lines = lines.map((l) => [...Array(l.length).keys()].filter((i) => !cut.has(i)).map((i) => l[i]).join(""));
    if (alone && over()) lines = lines.map((l) => l.replace(/(\S) {7,}(?=\S)/g, (m, c, i) => (/\S {2,}\S/.test(l.slice(0, i + 1)) ? c + "    " : m)));
    return over() ? text : lines.join("\n"); // still too wide: it keeps its columns and hangs instead
  }
  const longest = (text, w, table) => Math.max(...text.split("\n").flatMap((l) => (table ? [w(l)] : words(l).map(w))));

  // ---- the solver ----------------------------------------------------------------------------
  /** Leftmost increasing positions for sorted points under constraints [i, j, atLeast]. */
  function place(n, cons) {
    const pos = new Array(n).fill(0), into = Array.from({ length: n }, () => []);
    for (const [i, j, d] of cons) if (j > i) into[j].push([i, d]);
    for (let j = 1; j < n; j++) {
      pos[j] = pos[j - 1];
      for (const [i, d] of into[j]) pos[j] = Math.max(pos[j], pos[i] + d);
    }
    return pos;
  }
  function points(values, tol = 2, exact = []) {
    const s = [...new Set(values)].sort((a, b) => a - b), reps = [], idx = new Map();
    const near = (v) => (exact.some((r) => v >= r[0] - 1 && v <= r[1] + 1) ? 0.5 : tol);
    for (const v of s) { if (!reps.length || v - reps[reps.length - 1] > near(v)) reps.push(v); idx.set(v, reps.length - 1); }
    return { reps, idx };
  }

  /** Runs of 4+ evenly spaced short vertical lines on one row: the ticks of a scale. */
  function tickRuns(els) {
    const v = els.filter((e) => e.type === "line").map(bbox).filter((b) => b[2] - b[0] < 2 && b[3] - b[1] < 40);
    const rows = new Map();
    for (const b of v) { const k = Math.round(b[1] / 4); rows.set(k, [...(rows.get(k) || []), b[0]]); }
    const runs = [];
    for (const xs of rows.values()) {
      xs.sort((a, b) => a - b);
      const step = xs[1] - xs[0];
      if (xs.length >= 4 && xs.every((x, i) => !i || Math.abs(x - xs[i - 1] - step) < 3)) runs.push([xs[0], xs[xs.length - 1]]);
    }
    return runs;
  }

  /** Stretches that must keep their proportions: bars that start on one line, and rows of equal cells. */
  function scaled(els) {
    const bs = els.filter((e) => e.type === "rectangle").map(bbox), runs = [], groups = [];
    const by = (key) => { const m = new Map(); for (const b of bs) { const k = key(b); m.set(k, [...(m.get(k) || []), b]); } return [...m.values()]; };
    for (const g of by((b) => Math.round(b[0] / 2) + "/" + Math.round((b[3] - b[1]) / 3))) {
      const rows = new Set(g.map((b) => Math.round(b[1]))), ws = new Set(g.map((b) => Math.round(b[2] - b[0])));
      const high = g[0][3] - g[0][1];
      if (rows.size < 3 || ws.size < 3 || high > 100) continue;
      let left = g[0][0], all = [...g];
      for (;;) { // a stacked bar: the parts to the left belong to the same scale
        const before = bs.filter((b) => Math.abs(b[2] - left) < 3 && all.some((q) => Math.abs(q[1] - b[1]) < 3 && Math.abs(q[3] - b[3]) < 3));
        if (before.length < 3 || before.some((b) => Math.abs(b[0] - before[0][0]) > 2)) break;
        all.push(...before); left = before[0][0];
      }
      const top = Math.min(...g.map((b) => b[1])), low = Math.max(...g.map((b) => b[3]));
      const marks = els.filter((e) => e.type === "line").map(bbox).filter((b) => b[2] - b[0] < 2 && b[0] > left && b[1] < top + 30 && b[3] > low - 30).map((b) => b[0]);
      groups.push(all); runs.push([left, Math.max(...marks, ...g.map((b) => b[2]))]);
    }
    for (const g of by((b) => Math.round(b[1]) + "/" + Math.round(b[3]))) {
      g.sort((a, b) => a[0] - b[0]);
      for (let i = 0; i < g.length;) {
        let j = i + 1;
        const w = g[i][2] - g[i][0];
        while (j < g.length && Math.abs(g[j][0] - g[j - 1][2]) < 8 && Math.abs(g[j][2] - g[j][0] - w) < 2) j++;
        if (j - i >= 6) { groups.push(g.slice(i, j)); runs.push([g[i][0], g[j - 1][2]]); }
        i = j;
      }
    }
    return { runs, groups };
  }

  /** Lay one block out at most `W` wide. Returns {els, w, h, quality}; quality 1 = no label squeezed. */
  function squeeze(src, own, W, o) {
    const B = new Map(src.map((e) => [e, bbox(e)]));
    const X0 = Math.min(...[...B.values()].map((b) => b[0])), X1 = Math.max(...[...B.values()].map((b) => b[2]));
    const Y0 = Math.min(...[...B.values()].map((b) => b[1]));
    const ratio = Math.min(1, W / Math.max(1, X1 - X0));
    const labels = new Map();
    for (const e of src) if (isText(e)) {
      const table = o.tables.has(e);
      let f = Math.min(Math.max(e.fontSize, o.minFont), Math.max(o.maxFont || MAX_FONT, o.minFont));
      if (table) while (f > o.minFont && o.measure(e.text.split("\n").sort((a, b) => b.length - a.length)[0], f, e.fontFamily) > W - 40) f--;
      const w = (s) => o.measure(s, f, e.fontFamily);
      labels.set(e, { f, table, w, box: own.get(e), text: table ? tighten(e.text, (ls) => Math.max(...ls.map(w)) <= W - 2 * PAD) : e.text });
    }
    // one typed row per box: the rows are one table, so they share a font size and lose the same blanks
    const tables = new Map();
    for (const [e, l] of labels) if (l.table && !e.text.includes("\n")) { const key = `${Math.round(e.x / 4)}/${e.fontSize}`; tables.set(key, [...(tables.get(key) || []), e]); }
    for (const rows of tables.values()) {
      const f = Math.min(...rows.map((e) => labels.get(e).f)), w = (s) => o.measure(s, f, rows[0].fontFamily);
      const lines = tighten(rows.map((e) => e.text).join("\n"), (ls) => Math.max(...ls.map(w)) <= W - 2 * PAD, false).split("\n");
      rows.forEach((e, i) => Object.assign(labels.get(e), { f, w, text: lines[i] }));
    }
    const ticks = src.filter((e) => e.type === "line").map((e) => B.get(e)).filter((b) => b[2] - b[0] < 2).map((b) => b[0]);
    const centred = new Set(src.filter((e) => isText(e) && !own.get(e) && B.get(e)[2] - B.get(e)[0] < 70 && ticks.some((x) => Math.abs(x - cx(B.get(e))) < 4)));
    // stretches that keep their proportions
    const inBlock = (r) => r[0] < X1 && r[1] > X0;
    const lin = [];
    for (const r of [...o.linear, ...tickRuns(src), ...scaled(src).runs].filter(inBlock).sort((a, b) => a[0] - b[0])) {
      const last = lin[lin.length - 1];
      if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]); else lin.push([...r]);
    }
    const vals = [];
    for (const e of src) {
      const b = B.get(e);
      if (centred.has(e)) vals.push(cx(b));
      else if (isPath(e)) for (const p of e.points) vals.push(e.x + p[0]);
      else vals.push(b[0], b[2]);
    }
    for (const r of lin) vals.push(...r);
    const P = points(vals, 2, lin), n = P.reps.length, at = (v) => P.idx.get(v);
    const linOf = (i) => lin.find((r) => P.reps[i] >= P.reps[at(r[0])] && P.reps[i] <= P.reps[at(r[1])]);

    const need = src.filter((e) => !centred.has(e)).map((e) => {
      const b = B.get(e), d = b[2] - b[0];
      if (isText(e)) {
        if (own.get(e)) return null;
        if (lin.some((r) => b[0] < r[0] - 2 && b[2] > r[0] + 2)) return null; // starts before a scale: it wraps instead of pushing the scale away
        const l = labels.get(e), nat = Math.max(...l.text.split("\n").map(l.w)) + 2;
        const word = (nat < 112 ? nat : Math.min(longest(l.text, l.w, l.table), l.table ? W - 2 * PAD : 1e9) + 2);
        return [at(b[0]), at(b[2]), Math.min(word, W), Math.min(Math.max(word, Math.min(nat, o.cap)), W)];
      }
      if (isPath(e)) {
        const out = [];
        for (let i = 1; i < e.points.length; i++) {
          const a = e.x + e.points[i - 1][0], c = e.x + e.points[i][0], g = Math.abs(a - c);
          out.push([Math.min(at(a), at(c)), Math.max(at(a), at(c)), Math.min(g, e.type === "arrow" ? 0.6 * o.arrow : 4), Math.min(g, e.type === "arrow" ? o.arrow : g * ratio)]);
        }
        return out;
      }
      const ls = src.filter((t) => own.get(t) === e).map((t) => {
        const l = labels.get(t);
        return [Math.min(longest(l.text, l.w, l.table), l.table ? W - 2 * PAD : 1e9), Math.max(...l.text.split("\n").map(l.w))];
      });
      const round = e.type === "ellipse" ? 1.35 : e.type === "diamond" ? 1.8 : 1;
      if (!ls.length) return [at(b[0]), at(b[2]), Math.min(d, 8), d * ratio];
      const word = Math.max(...ls.map((l) => l[0])) * round + 2 * PAD, nat = Math.max(...ls.map((l) => l[1])) * round + 2 * PAD;
      return [at(b[0]), at(b[2]), word, Math.max(word, Math.min(nat, o.cap), Math.min(d * ratio, o.cap))];
    }).filter(Boolean).flatMap((c) => (Array.isArray(c[0]) ? c : [c])).filter((c) => c[1] > c[0]);

    // s: how much of its natural width every label gets. grow: extra room for boxes once all labels fit.
    const boxes = src.filter((e) => isBox(e)).map((e) => [at(B.get(e)[0]), at(B.get(e)[2]), B.get(e)[2] - B.get(e)[0]]);
    function solve(s, grow, rho) {
      const cons = need.map(([i, j, lo, hi]) => [i, j, lo + s * (hi - lo)]);
      for (let i = 1; i < n; i++) cons.push([i - 1, i, Math.min(P.reps[i] - P.reps[i - 1], 12) * Math.max(0.5, s)]);
      if (grow > ratio) for (const [i, j, d] of boxes) cons.push([i, j, d * grow]);
      if (!lin.length) return place(n, cons);
      // inside a linear stretch every point sits at a fixed offset from the stretch's start
      const root = [], off = [];
      for (let i = 0; i < n; i++) { const r = linOf(i); root[i] = r ? at(r[0]) : i; off[i] = r ? (P.reps[i] - r[0]) * rho : 0; }
      const cs = [];
      for (const [i, j, d] of cons) if (root[i] !== root[j]) cs.push([root[i], root[j], d + off[i] - off[j]]);
      for (const r of lin) for (let j = at(r[1]) + 1; j < n; j++) if (root[j] === j) { cs.push([at(r[0]), j, (r[1] - r[0]) * rho + 6]); break; }
      const pos = new Array(n).fill(0), into = Array.from({ length: n }, () => []);
      for (const [i, j, d] of cs) if (j > i) into[j].push([i, d]);
      for (let j = 0; j < n; j++) {
        if (root[j] !== j) { pos[j] = pos[root[j]] + off[j]; continue; }
        if (j) pos[j] = Math.max(...pos.slice(0, j).filter((_, i) => root[i] === i), 0);
        for (const [i, d] of into[j]) pos[j] = Math.max(pos[j], pos[i] + d);
      }
      return pos;
    }
    const wide = (p) => Math.max(...p);
    let best = null, quality = 0;
    for (let s = 1; s >= -1e-9 && !best; s -= 0.05) {
      if (!lin.length) { const p = solve(s, 0, 0); if (wide(p) <= W + 0.5) { best = p; quality = s; } continue; }
      for (let rho = 1; rho >= 0.12; rho -= 0.01) {
        if (rho < 1 && lin.some((r) => (r[1] - r[0]) * rho < Math.min(215, r[1] - r[0]))) break;
        const p = solve(s, 0, rho);
        if (wide(p) <= W + 0.5) { best = p; quality = s * Math.min(1, ...lin.map((r) => ((r[1] - r[0]) * rho) / Math.min(r[1] - r[0], 420))); break; }
      }
    }
    if (!best) best = solve(0, 0, 215 / Math.max(215, ...lin.map((r) => r[1] - r[0])));
    else if (quality > 0.999 && !lin.length) for (let g = 1; g > ratio; g -= 0.03) { const p = solve(1, g, 0); if (wide(p) <= W + 0.5) { best = p; break; } }
    if (o.turn) { // an arrow that met the middle of a box still does
      const solid = new Set(src.filter((e) => !isPath(e)).flatMap((e) => [at(B.get(e)[0]), at(B.get(e)[2])]));
      for (let i = 1; i < n - 1; i++) if (!solid.has(i) && !linOf(i)) {
        const was = best[i];
        best[i] = best[i - 1] + (best[i + 1] - best[i - 1]) * (P.reps[i] - P.reps[i - 1]) / (P.reps[i + 1] - P.reps[i - 1]);
        if (need.some(([a, b, lo]) => (a === i || b === i) && best[b] - best[a] < lo - 0.5)) best[i] = was;
      }
    }
    const mapX = (v) => best[at(v)];

    // a bar drawn to scale can be too short for the value written in it: the value goes beside it
    const beside = (e) => {
      const c = own.get(e), l = labels.get(e);
      return Boolean(c && lin.some((q) => B.get(c)[0] >= q[0] - 2 && B.get(c)[2] <= q[1] + 2) && !e.text.includes("\n") &&
        l.w(e.text) + 8 > mapX(B.get(c)[2]) - mapX(B.get(c)[0]) && l.w(e.text) < 112 &&
        !src.some((x) => isBox(x) && x !== c && Math.abs(B.get(x)[0] - B.get(c)[2]) < 60 && Math.abs(cy(B.get(x)) - cy(B.get(c))) < 10) &&
        !src.some((x) => isText(x) && x !== e && B.get(x)[0] >= B.get(c)[2] - 2 && B.get(x)[0] - B.get(c)[2] < 60 && Math.abs(cy(B.get(x)) - cy(B.get(c))) < 10));
    };
    // wrap to the width each label got, then move the rows apart to fit
    const vy = [];
    for (const e of src) { const b = B.get(e); if (isPath(e)) for (const p of e.points) vy.push(e.y + p[1]); else vy.push(b[1], b[3]); }
    const Q = points(vy, 2, o.linearY), m = Q.reps.length, ay = (v) => Q.idx.get(v), ycons = [];
    const plot = (y0, y1) => o.linearY.some((r) => y0 >= r[0] - 1 && y1 <= r[1] + 1); // both axes of a plot are to scale
    for (let i = 1; i < m; i++) ycons.push([i - 1, i, Math.min(Q.reps[i] - Q.reps[i - 1], plot(Q.reps[i - 1], Q.reps[i]) ? 1e9 : 60)]);
    const wmax = wide(best);
    for (const [e, l] of labels) {
      const b = B.get(e), c = l.box, C = c && B.get(c);
      let room;
      if (c && beside(e)) room = Infinity;
      else if (c) room = (mapX(C[2]) - mapX(C[0])) / (c.type === "ellipse" ? 1.3 : c.type === "diamond" ? 1.7 : 1) - 2 * PAD + 2;
      else if (centred.has(e)) room = Infinity;
      else {
        // a free label may run on to the next thing on its rows, or to the frame it sits in
        const right = src.filter((x) => x !== e && B.get(x)[1] < b[3] - 2 && B.get(x)[3] > b[1] + 2)
          .flatMap((x) => { const q = B.get(x); return isBox(x) && holds(q, b, 2) ? [mapX(q[2])] : q[0] >= b[2] - 2 && x.type !== "arrow" ? [isText(x) && centred.has(x) ? mapX(cx(q)) - labels.get(x).w(x.text) / 2 : mapX(q[0])] : []; });
        room = Math.max(mapX(b[2]) - mapX(b[0]), Math.min(W, ...right) - mapX(b[0]) - 10);
      }
      l.lines = wrap(l.text, room, l.w, l.table);
      if (c && e.textAlign === "center" && !l.table) l.lines = l.lines.map((s) => s.trim());
      l.tw = Math.max(...l.lines.map(l.w)); l.th = l.lines.length * l.f * LINE;
      if (plot(b[1], b[3])) continue;
      if (c) ycons.push([ay(C[1]), ay(C[3]), l.th * (c.type === "ellipse" ? 1.3 : c.type === "diamond" ? 1.6 : 1) + 2 * PAD - 2]);
      else ycons.push([ay(b[1]), ay(b[3]), l.th]);
    }
    const holder = (e) => ![...own.values()].includes(e) && src.some((x) => x !== e && !isPath(x) && holds(B.get(e), B.get(x), 1) && !holds(B.get(x), B.get(e), 1));
    for (const e of src) if (isBox(e) && !holder(e)) { const b = B.get(e); ycons.push([ay(b[1]), ay(b[3]), Math.min(b[3] - b[1], [...labels.values()].some((l) => l.box === e) ? 40 : 1e9)]); }
    const posY = place(m, ycons), mapY = (v) => posY[ay(v)];

    const els = src.map((e) => {
      const b = B.get(e);
      if (isPath(e)) {
        const pts = e.points.map((p) => [mapX(e.x + p[0]), mapY(e.y + p[1])]);
        const [ox, oy] = pts[0], rel = pts.map((p) => [p[0] - ox, p[1] - oy]);
        return { ...e, x: ox, y: oy, points: rel, width: Math.max(...rel.map((p) => p[0])) - Math.min(...rel.map((p) => p[0])), height: Math.max(...rel.map((p) => p[1])) - Math.min(...rel.map((p) => p[1])) };
      }
      if (o.linearY.length && e.type === "ellipse" && e.width < 30 && Math.abs(e.width - e.height) < 1) // a dot stays round
        return { ...e, x: (mapX(b[0]) + mapX(b[2]) - e.width) / 2, y: (mapY(b[1]) + mapY(b[3]) - e.height) / 2 };
      if (isBox(e)) return { ...e, x: mapX(b[0]), y: mapY(b[1]), width: mapX(b[2]) - mapX(b[0]), height: mapY(b[3]) - mapY(b[1]) };
      const l = labels.get(e), c = l.box;
      let x, y;
      if (c) {
        const C = B.get(c), left = mapX(C[0]), right = mapX(C[2]), top = mapY(C[1]), bottom = mapY(C[3]);
        x = e.textAlign === "left" ? left + PAD : e.textAlign === "right" ? right - PAD - l.tw : (left + right - l.tw) / 2;
        y = (top + bottom - l.th) / 2;
        if (beside(e)) x = right + 7;
      } else { x = centred.has(e) ? mapX(cx(b)) - l.tw / 2 : mapX(b[0]); y = mapY(b[1]); }
      const text = l.lines.join("\n");
      return { ...e, x, y, width: l.tw, height: l.th, fontSize: l.f, text, originalText: text, lineHeight: LINE, containerId: null, baseline: l.th - l.f * 0.25 };
    });
    nudge(els, src, own, labels);
    return finish(els, quality, src);
  }
  const segments = (e) => e.points.slice(1).map((p, i) => [e.x + e.points[i][0], e.y + e.points[i][1], e.x + p[0], e.y + p[1]]);
  /** Does a segment pass through the box (shrunk a little)? */
  function through([x1, y1, x2, y2], b, m = 2) {
    let lo = 0, hi = 1;
    for (const [p, d, a, z] of [[x1, x2 - x1, b[0] + m, b[2] - m], [y1, y2 - y1, b[1] + m, b[3] - m]]) {
      if (Math.abs(d) < 1e-6) { if (p < a || p > z) return false; continue; }
      const u = (a - p) / d, v = (z - p) / d; lo = Math.max(lo, Math.min(u, v)); hi = Math.min(hi, Math.max(u, v));
    }
    return lo < hi;
  }
  const struck = (t, els) => els.some((e) => isPath(e) && segments(e).some((s) => through(s, bbox(t))));
  /** Move a loose label the least distance that takes it off a line it was not on in the drawing. */
  function nudge(els, src, own, labels) {
    const x1 = Math.max(...els.map((e) => bbox(e)[2]));
    els.forEach((t, i) => {
      if (!isText(t) || own.get(src[i]) || !struck(t, els)) return;
      const inside = els.filter((e, k) => isBox(e) && holds(bbox(src[k]), bbox(src[i]), 2));
      const free = (c) => c.x >= 0 && c.x + c.width <= Math.max(x1, 720) && !struck(c, els) && inside.every((e) => holds(bbox(e), bbox(c), 0)) &&
        !els.some((e) => e !== t && !isPath(e) && !inside.includes(e) && ((a, b) => a[0] < b[2] + 3 && a[2] > b[0] - 3 && a[1] < b[3] + 1 && a[3] > b[1] - 1)(bbox(c), bbox(e)));
      const tries = [];
      for (let dx = -160; dx <= 160; dx += 8) for (let dy = -24; dy <= 24; dy += 8) tries.push([dx, dy]);
      tries.sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
      const l = labels.get(src[i]);
      for (const part of l.table ? [1] : [1, 0.75, 0.55]) {
        const lines = part === 1 ? l.lines : wrap(src[i].text, l.tw * part, l.w), text = lines.join("\n");
        const shape = { ...t, text, originalText: text, width: Math.max(...lines.map(l.w)), height: lines.length * l.f * LINE };
        const hit = tries.map(([dx, dy]) => ({ ...shape, x: t.x + dx, y: t.y + dy })).find(free);
        if (hit) { Object.assign(t, hit); return; }
      }
    });
  }
  function finish(els, quality, src) {
    const bs = els.map(bbox), x0 = Math.min(...bs.map((b) => b[0])), y0 = Math.min(...bs.map((b) => b[1]));
    return { els: els.map((e) => ({ ...e, x: e.x - x0, y: e.y - y0 })), src, quality,
      w: Math.max(...bs.map((b) => b[2])) - x0, h: Math.max(...bs.map((b) => b[3])) - y0 };
  }

  // ---- blocks --------------------------------------------------------------------------------
  function units(els, own) {
    const map = new Map(), boxes = els.filter(isBox).map((e) => [e, bbox(e)]);
    // things inside a frame travel with the outermost frame
    const outer = (e) => {
      const b = bbox(e);
      const f = boxes.filter(([x, X]) => x !== e && holds(X, b, 2) && !(isBox(e) && holds(b, X))).sort((p, q) => (q[1][2] - q[1][0]) - (p[1][2] - p[1][0]))[0];
      return f ? f[0] : e;
    };
    for (const e of els) {
      if (isPath(e) && e.type === "arrow") continue;
      const k = outer(own.get(e) || e), u = map.get(k) || { els: [], box: [Infinity, Infinity, -Infinity, -Infinity] }, b = bbox(e);
      u.els.push(e);
      u.box = [Math.min(u.box[0], b[0]), Math.min(u.box[1], b[1]), Math.max(u.box[2], b[2]), Math.max(u.box[3], b[3])];
      map.set(k, u);
    }
    return [...map.values()];
  }
  function bands(us, axis) {
    const out = []; let end = -Infinity;
    for (const u of [...us].sort((a, b) => a.box[axis] - b.box[axis])) {
      if (!out.length || u.box[axis] - end >= GUTTER) out.push([]);
      out[out.length - 1].push(u); end = Math.max(end, u.box[axis + 2]);
    }
    return out;
  }
  const span = (us) => [0, 1, 2, 3].map((i) => (i < 2 ? Math.min : Math.max)(...us.map((u) => u.box[i])));
  /** Glue neighbouring bands joined by an arrow. */
  function joinByArrows(bs, arrows, axis) {
    const spans = bs.map(span), glue = new Array(bs.length).fill(false);
    const S = span(bs.flat());
    for (const a of arrows) {
      const b = bbox(a);
      if (cx(b) < S[0] - 60 || cx(b) > S[2] + 60 || cy(b) < S[1] - 60 || cy(b) > S[3] + 60) continue;
      const touch = (v) => { let k = -1, best = Infinity; spans.forEach((s, i) => { const d = v < s[axis] ? s[axis] - v : v > s[axis + 2] ? v - s[axis + 2] : 0; if (d < best) { best = d; k = i; } }); return k; };
      const i = touch(b[axis]), j = touch(b[axis + 2]);
      for (let k = Math.min(i, j) + 1; k <= Math.max(i, j); k++) glue[k] = true;
    }
    const out = [];
    bs.forEach((g, i) => { if (i && glue[i]) out[out.length - 1].push(...g); else out.push([...g]); });
    return out;
  }
  /** A table and the bars beside it: the same rows in both, so they must not be separated. */
  function sameRows(a, b) {
    const ys = (g) => points(g.flatMap((u) => u.els).filter((e) => !isPath(e)).map((e) => cy(bbox(e))), 6).reps;
    const A = ys(a), C = ys(b), hit = (P, Q) => P.filter((y) => Q.some((z) => Math.abs(y - z) < 12)).length;
    return hit(A, C) >= 3 && hit(A, C) >= 0.6 * Math.min(A.length, C.length);
  }
  function rowsOf(us, arrows) {
    const merged = [];
    for (const row of joinByArrows(bands(us, 1), arrows, 1)) {
      const prev = merged[merged.length - 1];
      if (prev && bands(prev, 0).length > 1 && bands(row, 0).length > 1 && bands([...prev, ...row], 0).length > 1) prev.push(...row);
      else merged.push([...row]);
    }
    return merged;
  }
  function elsOf(us, arrows) {
    const s = span(us), mine = arrows.filter((a) => { const b = bbox(a); return cx(b) >= s[0] - 30 && cx(b) <= s[2] + 30 && cy(b) >= s[1] - 30 && cy(b) <= s[3] + 30; });
    return [...us.flatMap((u) => u.els), ...mine];
  }
  function stack(parts, gaps) {
    let y = 0; const els = [], src = [];
    parts.forEach((p, i) => { if (i) y += gaps ? gaps[i] : STACK; els.push(...p.els.map((e) => ({ ...e, y: e.y + y }))); src.push(...p.src); p.top = y; y += p.h; });
    return { els, src, w: Math.max(...parts.map((p) => p.w)), h: y, quality: Math.min(...parts.map((p) => p.quality)) };
  }

  /** Cut a long chain where one arrow crosses, and join the rows with an elbow arrow. */
  function chain(us, arrows, own, W, o) {
    const cols = bands(us, 0);
    if (cols.length < 3) return null;
    const cuts = [];
    for (let i = 1; i < cols.length; i++) {
      const x = (span(cols[i - 1])[2] + span(cols[i])[0]) / 2;
      cuts.push({ i, x, over: arrows.filter((a) => { const b = bbox(a); return b[0] < x && b[2] > x; }) });
    }
    const allowed = o.cuts ? cuts.filter((c) => o.cuts.some((x) => Math.abs(x - c.x) < 40)) : cuts.filter((c) => c.over.length <= 1);
    for (let rows = 2; rows <= Math.min(5, allowed.length + 1); rows++) {
      const parts = [], used = [];
      let from = 0;
      for (let r = 1; r <= rows; r++) {
        const target = Math.round((cols.length * r) / rows);
        const c = r === rows ? { i: cols.length } : allowed.filter((q) => q.i > from).sort((p, q) => Math.abs(p.i - target) - Math.abs(q.i - target))[0];
        if (!c || c.i <= from) return null;
        parts.push(cols.slice(from, c.i).flat()); if (r < rows) used.push(c); from = c.i;
      }
      const drop = new Set(used.flatMap((c) => c.over)), keep = arrows.filter((a) => !drop.has(a));
      const laid = parts.map((p) => squeeze(elsOf(p, keep), own, W, o));
      if (Math.min(...laid.map((l) => l.quality)) < o.goodEnough && rows < Math.min(5, allowed.length + 1)) continue;
      const out = stack(laid, laid.map(() => 46));
      used.forEach((c, k) => {
        const a = c.over[0]; if (!a) return;
        const ends = [a.points[0], a.points[a.points.length - 1]].map((p) => [a.x + p[0], a.y + p[1]]);
        const near = (part, pt) => {
          const c2 = part.src.map((e, i) => [e, part.els[i]]).filter(([e]) => isBox(e) || (isText(e) && !own.get(e)))
            .sort((p, q) => dist(bbox(p[0]), pt) - dist(bbox(q[0]), pt) || area(bbox(p[0])) - area(bbox(q[0])));
          const b = bbox(c2[0][1]); return [b[0], b[1] + part.top, b[2], b[3] + part.top];
        };
        const A = near(laid[k], ends[0]), Z = near(laid[k + 1], ends[1]);
        const mid = laid[k + 1].top - 22;
        const clear = (b, y0, y1) => [0.5, 0.7, 0.85, 0.3, 0.15].map((q) => b[0] + q * (b[2] - b[0])).find((x) => !out.els.some((e) => isText(e) && through([x, y0, x, y1], bbox(e), -4))) ?? cx(b);
        const ax = clear(A, A[3] + 1, mid), zx = clear(Z, mid, Z[1] - 1);
        const blocked = out.els.some((e) => isText(e) && through([ax, A[3] + 1, ax, mid], bbox(e), -4));
        const side = laid[k].w + 14, ay = (A[1] + A[3]) / 2;
        const p = blocked ? [[A[2], ay], [side, ay], [side, mid], [zx, mid], [zx, Z[1]]] : [[ax, A[3]], [ax, mid], [zx, mid], [zx, Z[1]]];
        out.els.push({ ...a, id: a.id + "-elbow", x: p[0][0], y: p[0][1], points: p.map((q) => [q[0] - p[0][0], q[1] - p[0][1]]),
          width: Math.max(...p.map((q) => q[0])) - Math.min(...p.map((q) => q[0])), height: Z[1] - p[0][1], startBinding: null, endBinding: null, roundness: null, elbow: true });
        out.src.push(a);
      });
      return out;
    }
    return null;
  }
  const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);
  const dist = (b, p) => Math.hypot(Math.max(b[0] - p[0], 0, p[0] - b[2]), Math.max(b[1] - p[1], 0, p[1] - b[3]));

  function block(us, arrows, own, W, o) {
    const whole = squeeze(elsOf(us, arrows), own, W, o);
    if (o.keep || (whole.quality >= 0.95 && whole.w <= W + 1 && us.length > 1)) return whole;
    const cols = joinByArrows(bands(us, 0), arrows, 0);
    for (let i = cols.length - 1; i > 0; i--) if (sameRows(cols[i - 1], cols[i])) {
      const both = [...cols[i - 1], ...cols[i]], t = squeeze(elsOf(both, arrows), own, W, o);
      if (t.w <= W + 1 && t.quality >= 0.25) cols.splice(i - 1, 2, both); // too wide together: apart, in the same order
    }
    for (let i = cols.length - 1; i > 0; i--) {
      const s = span(cols[i]), els = cols[i].flatMap((u) => u.els), both = [...cols[i - 1], ...cols[i]];
      const value = els.every(isText) && s[2] - s[0] < 330 && cols[i].length <= 3 && s[0] - span(cols[i - 1])[2] < 40 &&
        cols[i].every((u) => cols[i - 1].some((v) => v.els.some((e) => Math.abs(cy(bbox(e)) - cy(u.box)) < 12)));
      const mark = els.every((e) => !isBox(e)) && els.some((e) => e.type === "line" && Math.abs(e.width) < 2) && scaled(cols[i - 1].flatMap((u) => u.els)).runs.length > 0;
      if ((value || mark) && squeeze(elsOf(both, arrows), own, W, o).w <= W + 1) cols.splice(i - 1, 2, both);
    }
    if (cols.length > 1) {
      // fewest rows in which every label still gets a fair width
      const parts = []; let i = 0;
      while (i < cols.length) {
        let take = 1, done = null;
        for (let k = cols.length - i; k > 1; k--) {
          const t = squeeze(elsOf(cols.slice(i, i + k).flat(), arrows), own, W, o);
          if (t.quality >= 0.8 && t.w <= W + 1) { take = k; done = t; break; }
        }
        parts.push(done || section(cols[i], arrows, own, W, { ...o, cap: 700 }, 1)); i += take;
      }
      return stack(parts);
    }
    if (cols.length === 1 && !(whole.quality < o.goodEnough || whole.w > W + 1 || o.cuts)) {
      const roomy = squeeze(elsOf(us, arrows), own, W, { ...o, cap: 700 });
      return roomy.w <= W + 1 && roomy.quality >= o.goodEnough ? roomy : whole;
    }
    if (whole.quality < o.goodEnough || whole.w > W + 1 || o.cuts) return chain(us, arrows, own, W, o) || whole;
    return whole;
  }
  function section(us, arrows, own, W, o, depth = 0) {
    const rows = o.keep ? [us] : rowsOf(us, arrows);
    if (rows.length === 1) return block(us, arrows, own, W, o);
    const gaps = rows.map((r, i) => (i ? Math.min(Math.max(span(r)[1] - span(rows[i - 1])[3], 10), 40) : 0));
    return stack(rows.map((r) => (depth < 6 && bands(r, 1).length > 1 && r.length < us.length ? section(r, arrows, own, W, o, depth + 1) : block(r, arrows, own, W, o))), gaps);
  }

  // ---- public --------------------------------------------------------------------------------
  /** Shift everything whose centre is in a box: a row of 32 labelled cells becomes two rows of 16. */
  function move(els, moves) {
    for (const m of moves || []) els = els.map((e) => {
      const b = bbox(e), [x, y] = [cx(b), cy(b)];
      return x >= m.box[0] && x < m.box[2] && y >= m.box[1] && y < m.box[3] ? { ...e, x: e.x + (m.by[0] || 0), y: e.y + (m.by[1] || 0) } : e;
    });
    return els;
  }

  /** Cut long straight arrows, like the time axis of a timeline, at the given x: one piece per row. */
  function split(els, cuts) {
    return els.flatMap((e) => {
      const at = cuts && cuts[e.id];
      if (!at) return [e];
      const xs = [e.x, ...at, e.x + e.width];
      return xs.slice(1).map((x, i) => ({ ...e, id: i ? `${e.id}-${i}` : e.id, x: xs[i], width: x - xs[i] - (i < at.length ? 12 : 0), points: [[0, 0], [x - xs[i] - (i < at.length ? 12 : 0), 0]] }));
    });
  }

  /** Swap x and y for everything between two heights: a left-to-right flow becomes top-to-bottom. */
  function turn(els, range) {
    if (!range) return els;
    const pick = els.filter((e) => cy(bbox(e)) >= range[0] && cy(bbox(e)) < range[1]);
    const bs = pick.map(bbox), x0 = Math.min(...bs.map((b) => b[0])), y0 = Math.min(...bs.map((b) => b[1])), y1 = Math.max(...pick.filter((e) => !isPath(e)).map((e) => bbox(e)[3]));
    const x1 = Math.max(...bs.map((b) => b[2])), grow = (x1 - x0) - (y1 - y0);
    return els.map((e) => {
      if (!pick.includes(e)) return cy(bbox(e)) >= range[1] ? { ...e, y: e.y + grow } : e;
      const X = (y) => x0 + (y - y0), Y = (x) => y0 + (x - x0);
      if (isPath(e)) return { ...e, x: X(e.y), y: Y(e.x), points: e.points.map((p) => [p[1], p[0]]), roundness: e.points.length > 2 ? null : e.roundness, width: e.height, height: e.width };
      if (isBox(e)) return { ...e, x: X(e.y), y: Y(e.x), width: e.height, height: e.width };
      // text stays upright, centred on the same spot; a long note gets a narrow column, a label on an arrow moves above it
      const b = bbox(e), free = !e.containerId, on = free && e.width < 90 && els.some((a) => a.type === "arrow" && Math.abs(a.width) < 4 && segments(a).some((q) => through(q, b)));
      const lines = free && e.width > 260 ? wrap(e.text, 190, (l) => (l.length * e.width) / Math.max(...e.text.split("\n").map((q) => q.length))) : null;
      const h = lines ? (e.height / e.text.split("\n").length) * lines.length : e.height, w = lines ? 200 : e.width;
      return { ...e, ...(lines ? { text: lines.join("\n") } : {}), width: w, height: h, x: X(cy(b)) - w / 2, y: Y(cx(b)) - h / 2 - (on ? h / 2 + 4 : 0) };
    });
  }

  /** Parts named by hand, top to bottom: {box: [x0, y0, x1, y1], ...options}. Whatever no box claims goes first. */
  function inParts(els, own, o) {
    const mid = (e) => { const b = bbox(own.get(e) || e); return [cx(b), cy(b)]; };
    const within = (e, b) => { const [x, y] = mid(e); return x >= b[0] && x < b[2] && y >= b[1] && y < b[3]; };
    const sets = [[], ...o.parts.map(() => [])];
    for (const e of els) sets[o.parts.findIndex((p) => within(e, p.box)) + 1].push(e);
    const lay = (set, more) => section(units(set, own), set.filter((e) => e.type === "arrow"), own, o.width, { ...o, ...more });
    return stack(sets.map((s, i) => (s.length ? lay(s, i ? o.parts[i - 1] : {}) : null)).filter(Boolean));
  }

  /** elements of one section (heading removed) -> {elements, width, height, quality, problems} */
  function layoutSection(elements, options) {
    const o = { ...DEFAULTS, ...options, tables: null };
    elements = split(move(elements.filter((e) => !o.skip.includes(e.id)), o.move), o.split);
    const B = elements.map(bbox), w = Math.max(...B.map((b) => b[2])) - Math.min(...B.map((b) => b[0]));
    const named = new Set(owners(elements).values());
    // a divider across the sheet is page furniture, not content
    const rule = (e) => isPath(e) && Math.abs(e.height) < 4 && e.width > 0.6 * w && e.width > o.width && !(e.type === "arrow");
    // so is a plain panel behind the whole section
    const frame = (e) => isBox(e) && !named.has(e) && elements.filter((x) => x !== e && holds(bbox(e), bbox(x), 4)).length >= 0.85 * (elements.length - 1) && elements.length > 6;
    const els = turn(elements.filter((e) => !rule(e) && !frame(e)), o.turn), arrows = els.filter((e) => e.type === "arrow");
    const own0 = owners(els); // after the turn: it makes new objects
    o.tables = typedTables(els);
    const lay = (q) => (q.parts ? inParts(els, own0, q) : section(units(els, own0), arrows, own0, q.width, q));
    let out = lay(o);
    if (out.w > o.width + 24 && !o.maxFont) { const small = lay({ ...o, maxFont: o.minFont }); if (small.w < out.w) out = small; }
    const order = new Map(els.map((e, i) => [e.id, i]));
    out.els.sort((a, b) => (order.get(a.id) ?? 1e9) - (order.get(b.id) ?? 1e9));
    return { elements: out.els, width: out.w, height: out.h, quality: out.quality, problems: check(els, out.els, own0, o) };
  }

  /** Every typed row still starts its own line, and what did not fit hangs below it, indented. */
  function hung(a, b) {
    const out = b.split("\n"); let i = 0;
    for (const row of a.split("\n")) {
      let got = squash(out[i] ?? "");
      for (i++; got !== squash(row) && i < out.length && /^ {4}/.test(out[i]); i++) got += squash(out[i]);
      if (got !== squash(row)) return false;
    }
    return i === out.length;
  }
  const squash = (s) => s.replace(/\s+/g, "");
  /** Everything that would make the redrawn section wrong or unreadable. */
  function check(src, out, own, o) {
    const bad = [], byId = new Map(out.map((e) => [e.id, e])), B = new Map(out.map((e) => [e.id, bbox(e)]));
    const all = [...B.values()], w = Math.max(...all.map((b) => b[2])) - Math.min(...all.map((b) => b[0]));
    if (w > o.width + 40) bad.push(`wide: ${Math.round(w)} px`);
    const say = (e) => JSON.stringify(e.text.replace(/\s+/g, " ").slice(0, 40));
    const texts = src.filter(isText);
    for (const t of texts) {
      const r = byId.get(t.id);
      if (!r || squash(r.text) !== squash(t.text)) { bad.push(`lost: ${say(t)}`); continue; }
      if (r.fontSize < o.minFont) bad.push(`small: ${say(t)} ${r.fontSize}px`);
      const c = own.get(t), b = B.get(t.id);
      if (c && !holds(B.get(c.id), b, 3) && !(Math.abs(b[0] - B.get(c.id)[2] - 7) < 1 && !r.text.includes("\n"))) bad.push(`outside its box: ${say(t)}`);
      if (!c) for (const x of src.filter(isBox)) {
        const X = B.get(x.id), S = bbox(x), T = bbox(t);
        const hit = b[0] < X[2] - 2 && b[2] > X[0] + 2 && b[1] < X[3] - 2 && b[3] > X[1] + 2;
        const was = T[0] < S[2] && T[2] > S[0] && T[1] < S[3] && T[3] > S[1];
        if (hit && (!was || (holds(S, T, 2) && !holds(X, b, 3)))) { bad.push(`crosses a box: ${say(t)}`); break; }
      }
    }
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
      const a = B.get(texts[i].id), b = B.get(texts[j].id);
      if (a && b && Math.min(a[2], b[2]) - Math.max(a[0], b[0]) > 2 && Math.min(a[3], b[3]) - Math.max(a[1], b[1]) > 3) bad.push(`overlap: ${say(texts[i])} / ${say(texts[j])}`);
    }
    const solid = src.filter((e) => !isPath(e));
    for (const a of src.filter((e) => e.type === "arrow")) {
      const r = byId.get(a.id) || byId.get(a.id + "-elbow");
      if (!r) { bad.push(`arrow lost: ${a.id}`); continue; }
      if (r.elbow) continue; // built from the boxes it joins
      for (const k of [0, a.points.length - 1]) {
        const p = [a.x + a.points[k][0], a.y + a.points[k][1]], q = [r.x + r.points[k][0], r.y + r.points[k][1]];
        const was = solid.filter((e) => dist(bbox(e), p) <= TOUCH);
        if (was.length && !was.some((e) => dist(B.get(e.id), q) <= TOUCH + 4)) bad.push(`arrow came loose at ${k ? "its head" : "its tail"}: near ${was.map((e) => e.text || e.type)[0]}`.slice(0, 90));
      }
    }
    // bars and cells drawn to scale keep their proportions
    const at = new Map(src.map((e) => [bbox(e).join(), e]));
    const sets = [...scaled(src).groups.map((g) => g.map((b) => at.get(b.join()))),
      ...o.linear.map(([x0, x1]) => src.filter((e) => e.type === "rectangle" && e.x >= x0 - 2 && e.x + e.width <= x1 + 2))];
    for (const g of sets) {
      const k = g.filter((e) => e.width >= 12).map((e) => byId.get(e.id)?.width / e.width);
      if (k.length > 1 && Math.max(...k) / Math.min(...k) > 1.04) bad.push(`not to scale: ${Math.min(...k).toFixed(2)} to ${Math.max(...k).toFixed(2)}`);
    }
    for (const t of texts) {
      const r = byId.get(t.id);
      if (r && !own.get(t) && !struck(t, src) && struck(r, out)) bad.push(`line through: ${say(t)}`);
      if (r && o.tables.has(t) && !hung(t.text, r.text)) bad.push(`typed columns broken: ${say(t)}`);
    }
    return bad;
  }

  return { parseHeading, bbox, owners, typedTables, wrap, layoutSection, check };
});
