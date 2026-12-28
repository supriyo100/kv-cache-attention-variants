"use strict";
/* tools/excalidraw_export/layout.cjs: re-laying a drawing section for the page column. */
const test = require("node:test"), assert = require("node:assert/strict");
const L = require("../../tools/excalidraw_export/layout.cjs");

const measure = (s, size) => s.length * size * 0.6;
let k = 0;
const box = (x, y, w, h, more = {}) => ({ id: `b${k++}`, type: "rectangle", x, y, width: w, height: h, ...more });
const text = (x, y, t, more = {}) => {
  const lines = t.split("\n"), fontSize = more.fontSize || 14;
  return { id: `t${k++}`, type: "text", x, y, text: t, fontSize, fontFamily: 3, textAlign: "center",
    width: Math.max(...lines.map((l) => measure(l, fontSize))), height: lines.length * fontSize * 1.25, ...more };
};
const inBox = (b, t) => { const e = text(0, 0, t, { containerId: b.id }); e.x = b.x + (b.width - e.width) / 2; e.y = b.y + (b.height - e.height) / 2; return e; };
const arrow = (x, y, dx, dy = 0) => ({ id: `a${k++}`, type: "arrow", x, y, width: Math.abs(dx), height: Math.abs(dy), points: [[0, 0], [dx, dy]] });
const lay = (els, o = {}) => L.layoutSection(els, { measure, ...o });
const get = (r, e) => r.elements.find((x) => x.id === e.id);

test("headings in all three styles the sheets use", () => {
  assert.deepEqual(L.parseHeading("3 · Full dataflow"), { n: 3, title: "Full dataflow" });
  assert.deepEqual(L.parseHeading("1  Head wiring"), { n: 1, title: "Head wiring" });
  assert.deepEqual(L.parseHeading("③ Pages"), { n: 3, title: "Pages" });
  assert.deepEqual(L.parseHeading("Take-aways"), { n: null, title: "Take-aways" });
});

function chain(n) {
  const els = [], boxes = [];
  for (let i = 0; i < n; i++) {
    const b = box(i * 400, 0, 340, 70); boxes.push(b);
    els.push(b, inBox(b, `step number ${i}\nwith a second line`));
    if (i) els.push(arrow(i * 400 - 56, 35, 50));
  }
  return { els, boxes };
}

test("a 2,700 px chain fits the column with every label at 14 px, in reading order", () => {
  const { els, boxes } = chain(7), r = lay(els);
  assert.deepEqual(r.problems, []);
  assert.ok(r.width <= 760, `${r.width}`);
  assert.ok(r.elements.filter((e) => e.type === "text").every((e) => e.fontSize >= 14));
  const at = boxes.map((b) => get(r, b));
  for (let i = 1; i < at.length; i++) assert.ok(at[i].y > at[i - 1].y + 1 || at[i].x > at[i - 1].x, `box ${i}`);
  assert.ok(r.elements.some((e) => e.elbow), "rows are joined by an elbow arrow");
});

test("bars keep their proportions and a reference line keeps its place on the scale", () => {
  const bars = [[164, 0], [328, 1], [655, 2], [1310, 3]].map(([w, i]) => box(100, i * 60, w, 46));
  const line = { id: "ref", type: "line", x: 650, y: -20, width: 0, height: 270, points: [[0, 0], [0, 270]] };
  const r = lay([...bars, line, ...bars.map((b, i) => text(20, b.y + 14, `B=${i}`))]);
  assert.deepEqual(r.problems, []);
  const out = bars.map((b) => get(r, b)), scale = out[3].width / 1310;
  bars.forEach((b, i) => assert.ok(Math.abs(out[i].width / b.width / scale - 1) < 0.02, `bar ${i}`));
  assert.ok(Math.abs((get(r, line).x - out[0].x) / scale - 550) < 6);
});

test("columns typed with spaces are never re-flowed", () => {
  const t = text(0, 0, "a     1   x\nbb    2   y\nccc   3   z", { textAlign: "left" });
  assert.ok(L.typedTables([t]).has(t));
  assert.equal(get(lay([t, box(0, 200, 1500, 40)]), t).text, t.text);
});

test("wrapping keeps every character except spaces", () => {
  const s = "GQA stores 8 K and 8 V heads and\nrepeats each one 4x for the 32 query heads.";
  const out = L.wrap(s, 120, (l) => measure(l, 14));
  assert.ok(out.length > 2 && out.every((l) => measure(l, 14) <= 120));
  assert.equal(out.join("").replace(/\s/g, ""), s.replace(/\s/g, ""));
});

test("turn makes a left-to-right flow run downwards", () => {
  const a = box(0, 0, 200, 80), b = box(300, 0, 200, 80);
  const r = lay([a, inBox(a, "one"), b, inBox(b, "two"), arrow(204, 40, 90)], { turn: [-10, 90] });
  assert.deepEqual(r.problems, []);
  assert.ok(get(r, b).y > get(r, a).y + get(r, a).height);
});

test("parts are stacked in the order given and nothing is dropped", () => {
  const a = box(0, 0, 300, 60), b = box(900, 0, 300, 60);
  const r = lay([a, inBox(a, "left"), b, inBox(b, "right")], { parts: [{ box: [800, -10, 1300, 90] }, { box: [-10, -10, 400, 90] }] });
  assert.equal(r.elements.length, 4);
  assert.ok(get(r, b).y < get(r, a).y);
});

test("check reports a lost label, an overlap and a loose arrow", () => {
  const a = box(0, 0, 100, 40), t = inBox(a, "hi"), u = text(0, 100, "free one"), v = text(0, 140, "free two"), z = arrow(102, 20, 60);
  const src = [a, t, u, v, z], o = { width: 720, minFont: 14, linear: [], tables: new Set() };
  assert.deepEqual(L.check(src, src, L.owners(src), o), []);
  const bad = L.check(src, [a, u, { ...v, y: 104 }, { ...z, x: 400 }], L.owners(src), o).join("\n");
  assert.match(bad, /lost: "hi"/); assert.match(bad, /overlap/); assert.match(bad, /came loose/);
});

test("move shifts a row before the layout, so 32 small cells can wrap", () => {
  const cells = Array.from({ length: 32 }, (_, i) => box(i * 44, 0, 44, 44)), labels = cells.map((c, i) => inBox(c, String(i)));
  const r = lay([...cells, ...labels], { move: [{ box: [704, -10, 1500, 60], by: [-704, 50] }] });
  assert.deepEqual(r.problems, []);
  assert.ok(Math.abs(get(r, cells[16]).x - get(r, cells[0]).x) < 1 && get(r, cells[16]).y > get(r, cells[0]).y + 40);
});

test("a plot keeps both axes: a point on a line stays on it, a dot stays round", () => {
  const line = { id: "plot", type: "line", x: 100, y: 600, width: 1000, height: 600, points: [[0, 0], [1000, -600]] };
  const grid = [0, 150, 480, 600].map((y, i) => ({ id: `g${i}`, type: "line", x: 100, y, width: 1000, height: 0, points: [[0, 0], [1000, 0]] }));
  const dot = { ...box(591, 291, 18, 18), type: "ellipse" };
  const r = lay([line, ...grid, dot, text(20, 142, "1000")], { linear: [[100, 1100]], linearY: [[0, 600]], keep: true });
  const p = get(r, line), d = get(r, dot), end = p.points[1];
  assert.equal(d.width, d.height);
  const x = d.x + d.width / 2, y = d.y + d.height / 2;
  assert.ok(Math.abs((x - p.x) / end[0] - (y - p.y) / end[1]) < 0.01, `${x} ${y}`);
});

test("a typed table too wide for the column loses blank columns, not its alignment", () => {
  const t = text(0, 0, ["a" + " ".repeat(90) + "note 1", "bb" + " ".repeat(89) + "note 2", "ccc" + " ".repeat(88) + "note 3"].join("\n"), { textAlign: "left" });
  const r = lay([t, box(0, 200, 1500, 40)]), lines = get(r, t).text.split("\n");
  assert.deepEqual(r.problems, []);
  assert.equal(lines.length, 3);
  assert.equal(new Set(lines.map((l) => l.indexOf("note"))).size, 1);
  assert.ok(get(r, t).width < 720);
});

test("split cuts a timeline arrow so each part keeps its own piece", () => {
  const a = { ...arrow(0, 0, 1600), id: "time" }, bs = [0, 400, 800, 1200].map((x) => box(x, 20, 300, 60));
  const r = lay([a, ...bs, ...bs.map((b, i) => inBox(b, `era ${i}`))], { split: { time: [750] }, parts: [{ box: [-10, -10, 750, 200] }, { box: [750, -10, 1700, 200] }] });
  assert.deepEqual(r.problems, []);
  assert.equal(r.elements.filter((e) => e.type === "arrow").length, 2);
});

test("a formula table that cannot fit breaks with a hanging indent", () => {
  const rows = [["per block", 40], ["per sequence", 130], ["paged", 60]].map(([a, n]) => a.padEnd(16) + ": " + "word ".repeat(n / 5).trim());
  const t = text(0, 0, rows.join("\n"), { textAlign: "left" }), r = lay([t, box(0, 200, 1500, 40)]);
  assert.deepEqual(r.problems, []);
  const more = get(r, t).text.split("\n").filter((l) => !l.includes(":"));
  assert.ok(more.length >= 1 && more.every((l) => l.startsWith(" ".repeat(18)) && l[18] !== " "));
});

test("typed rows in separate boxes shrink together and stay lined up", () => {
  const rows = ["a       | one" + " ".repeat(60) + "| x", "bb      | three" + " ".repeat(58) + "| y", "cccc    | five and more" + " ".repeat(50) + "| z"];
  const bs = rows.map((_, i) => box(0, i * 50, 900, 40)), ts = rows.map((t, i) => ({ ...text(10, i * 50 + 10, t, { textAlign: "left" }), containerId: bs[i].id }));
  const r = lay([...bs, ...ts]), out = ts.map((t) => get(r, t));
  assert.deepEqual(r.problems, []);
  assert.equal(new Set(out.map((t) => t.text.lastIndexOf("|"))).size, 1);
  assert.equal(new Set(out.map((t) => t.fontSize)).size, 1);
});

test("skip leaves out sheet furniture without calling it lost", () => {
  const a = box(0, 0, 200, 60), line = { id: "divider", type: "line", x: 100, y: -900, width: 0, height: 2000, points: [[0, 0], [0, 2000]] };
  const r = lay([a, inBox(a, "card"), line], { skip: ["divider"] });
  assert.deepEqual(r.problems, []);
  assert.equal(r.elements.length, 2);
});
