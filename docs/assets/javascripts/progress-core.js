/* Pure progress logic for Part 1 (the KV cache track). No DOM, no storage.
   Browser: window.IEProgress. Node: require() (tests/js/progress-core.test.cjs). */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.IEProgress = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const KEY = "ie-kv-progress-v1";
  const ID = /^K\d\d$/;
  const DATE = /^\d{4}-\d{2}-\d{2}$/;

  function empty() { return { v: 1, done: {}, objectives: {} }; }

  function parse(raw) {
    if (!raw) return empty();
    let d;
    try { d = JSON.parse(raw); } catch (e) { return empty(); }
    if (!d || typeof d !== "object" || d.v !== 1) return empty();
    const out = empty();
    for (const [k, v] of Object.entries(d.done || {}))
      if (ID.test(k) && typeof v === "string" && DATE.test(v)) out.done[k] = v;
    for (const [k, v] of Object.entries(d.objectives || {}))
      if (ID.test(k) && Array.isArray(v)) out.objectives[k] = v.map(Boolean);
    return out;
  }

  const published = (cur) => cur.modules.filter((m) => m.status === "published");

  function moduleState(cur, prog, id) {
    const m = cur.modules.find((x) => x.id === id);
    if (!m) throw new Error("unknown module " + id);
    if (prog.done[id]) return "done";
    if (m.status !== "published") return "planned";
    return m.prereqs.every((p) => prog.done[p]) ? "ready" : "early";
  }

  function nextModule(cur, prog) {
    const pub = published(cur);
    return pub.find((m) => moduleState(cur, prog, m.id) === "ready")
      || pub.find((m) => !prog.done[m.id]) || null;
  }

  function percent(cur, prog) {
    const pub = published(cur);
    if (!pub.length) return 0;
    return Math.round((100 * pub.filter((m) => prog.done[m.id]).length) / pub.length);
  }

  function clone(prog) {
    return { v: 1, done: { ...prog.done },
      objectives: Object.fromEntries(Object.entries(prog.objectives).map(([k, v]) => [k, v.slice()])) };
  }

  function toggleObjective(prog, id, i, n) {
    const p = clone(prog);
    const row = Array.from({ length: n }, (_, j) => Boolean((p.objectives[id] || [])[j]));
    row[i] = !row[i];
    p.objectives[id] = row;
    return p;
  }

  function setDone(prog, id, done, date) {
    const p = clone(prog);
    if (done) p.done[id] = date; else delete p.done[id];
    return p;
  }

  function merge(a, b) {
    const p = clone(a);
    for (const [k, d] of Object.entries(b.done)) if (!p.done[k] || d < p.done[k]) p.done[k] = d;
    for (const [k, row] of Object.entries(b.objectives)) {
      const mine = p.objectives[k] || [];
      p.objectives[k] = Array.from({ length: Math.max(mine.length, row.length) }, (_, j) => Boolean(mine[j] || row[j]));
    }
    return p;
  }

  return { KEY, empty, parse, moduleState, nextModule, percent, toggleObjective, setDone, merge };
});
