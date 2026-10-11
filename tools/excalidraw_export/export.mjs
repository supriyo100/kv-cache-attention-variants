// Export every docs/assets/excalidraw/*.excalidraw to a sibling .svg with fonts embedded.
//
//   cd tools/excalidraw_export && npm install && node export.mjs          (all drawings)
//   node export.mjs gqa mla                                              (only these)
//   node export.mjs --panels paged_attention                             (one SVG per section)
//
// --panels cuts a drawing at its numbered section headings ("3  Logical blocks -> ...", text of
// 26 px or more) and writes each section to docs/assets/excalidraw/panels/<name>/NN.svg, plus a
// panels.json index. A poster is ~3100 px wide and lands at a quarter of that in the page column;
// one section is ~1500 px, so the same hand-drawn notes show at twice the size. A section wider
// than WIDE is re-laid out (recursive XY-cut): blocks separated by empty gutters, with no arrow
// crossing the gutter, are re-packed into rows no wider than WIDE, so three side-by-side columns
// become a stack. Nothing inside a block moves relative to the rest of it. Panel SVGs link
// the shared fonts in docs/assets/fonts instead of embedding them (hooks/embeds.py inlines them).
//
// Uses the same Excalidraw build as docs/assets/viewer/excalidraw.html, run in a locally
// installed Chrome/Edge through playwright-core (set CHROME_PATH to override the browser).
import { chromium } from "playwright-core";
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const EXCALIDRAW = "https://unpkg.com/@excalidraw/excalidraw@0.17.6";
const DIR = resolve(dirname(fileURLToPath(import.meta.url)), "../../docs/assets/excalidraw");

const BROWSERS = [
  process.env.CHROME_PATH,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].filter(Boolean);
const executablePath = BROWSERS.find((p) => existsSync(p));
if (!executablePath) throw new Error("No Chrome/Edge found; set CHROME_PATH.");

const PANELS = process.argv.includes("--panels");
const wanted = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const FONTS = resolve(DIR, "../fonts");
const SECTION_FONT = 26;  // same rule as hooks/embeds.py
const WIDE = 1400;        // max panel width (drawing px) before blocks are re-packed
const GUTTER = 8;         // empty space that separates two blocks
const STACK_GAP = 56;     // vertical space between re-packed rows
const files = readdirSync(DIR)
  .filter((f) => f.endsWith(".excalidraw"))
  .filter((f) => !wanted.length || wanted.includes(basename(f, ".excalidraw")));

const fontCache = new Map();
async function dataUri(url) {
  if (!fontCache.has(url)) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`font ${url}: HTTP ${res.status}`);
    const b64 = Buffer.from(await res.arrayBuffer()).toString("base64");
    fontCache.set(url, `data:font/woff2;base64,${b64}`);
  }
  return fontCache.get(url);
}

const browser = await chromium.launch({ executablePath });
const page = await browser.newPage();
await page.setContent(`<!doctype html><html><head>
  <script>window.EXCALIDRAW_ASSET_PATH = "${EXCALIDRAW}";</script>
  <script src="https://unpkg.com/react@18.2.0/umd/react.production.min.js"></script>
  <script src="https://unpkg.com/react-dom@18.2.0/umd/react-dom.production.min.js"></script>
  <script src="${EXCALIDRAW}/dist/excalidraw.production.min.js"></script>
  </head><body></body></html>`, { waitUntil: "load" });
await page.waitForFunction(() => !!window.ExcalidrawLib);

async function render(elements, scene) {
  return page.evaluate(async ({ elements, scene }) => {
    const el = await window.ExcalidrawLib.exportToSvg({
      elements,
      appState: {
        exportBackground: true,
        viewBackgroundColor: scene.appState?.viewBackgroundColor || "#ffffff",
        exportWithDarkMode: false,
        exportPadding: 24,
      },
      files: scene.files || {},
    });
    return el.outerHTML;
  }, { elements, scene });
}

function bbox(e) {
  const xs = [e.x, e.x + e.width], ys = [e.y, e.y + e.height];
  for (const [px, py] of e.points || []) { xs.push(e.x + px); ys.push(e.y + py); }
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

// Numbered section headings, each with the rectangle of the sheet it owns: from its own top down
// to the next row of headings, and across to the next heading on its row (side-by-side sections).
function sections(elements) {
  const heads = elements
    .filter((e) => e.type === "text" && (e.fontSize || 0) >= SECTION_FONT && /^\d+\s/.test(e.text.trim()))
    .sort((a, b) => a.y - b.y || a.x - b.x);
  const rows = [];
  for (const h of heads) {
    const row = rows.find((r) => Math.abs(r[0].y - h.y) < 40);
    if (row) row.push(h); else rows.push([h]);
  }
  const out = [];
  rows.forEach((row, i) => {
    row.sort((a, b) => a.x - b.x);
    const y1 = i + 1 < rows.length ? Math.min(...rows[i + 1].map((h) => h.y)) : Infinity;
    row.forEach((h, j) => {
      out.push({
        head: h,
        title: h.text.replace(/\s+/g, " ").trim(),
        x0: j === 0 ? -Infinity : h.x,
        x1: j + 1 < row.length ? row[j + 1].x : Infinity,
        y0: h.y - 4,
        y1,
      });
    });
  });
  return out.sort((a, b) => parseInt(a.title) - parseInt(b.title));
}

function cut(elements, s) {
  const byId = new Map(elements.map((e) => [e.id, e]));
  const inside = (e) => {
    const owner = e.containerId && byId.get(e.containerId) ? byId.get(e.containerId) : e;
    const [a, b, c, d] = bbox(owner);
    const cx = (a + c) / 2, cy = (b + d) / 2;
    return cx >= s.x0 && cx < s.x1 && cy >= s.y0 && cy < s.y1;
  };
  return elements.filter(inside);
}

// Units move as one piece: an element, the text bound to it, and everything in its outer group.
function units(elements) {
  const byId = new Map(elements.map((e) => [e.id, e]));
  const key = (e) => {
    const owner = e.containerId && byId.get(e.containerId) ? byId.get(e.containerId) : e;
    return owner.groupIds?.length ? "g:" + owner.groupIds[owner.groupIds.length - 1] : "e:" + owner.id;
  };
  const map = new Map();
  for (const e of elements) {
    const k = key(e);
    const [a, b, c, d] = bbox(e);
    const u = map.get(k) || { els: [], box: [Infinity, Infinity, -Infinity, -Infinity] };
    u.els.push(e);
    u.box = [Math.min(u.box[0], a), Math.min(u.box[1], b), Math.max(u.box[2], c), Math.max(u.box[3], d)];
    map.set(k, u);
  }
  return [...map.values()];
}

const span = (us) => us.reduce((m, u) => [Math.min(m[0], u.box[0]), Math.min(m[1], u.box[1]),
  Math.max(m[2], u.box[2]), Math.max(m[3], u.box[3])], [Infinity, Infinity, -Infinity, -Infinity]);

// Split into bands along an axis (0 = x, 1 = y) wherever a gutter of GUTTER px or more is empty.
function bands(us, axis) {
  const sorted = [...us].sort((a, b) => a.box[axis] - b.box[axis]);
  const out = [];
  let end = -Infinity;
  for (const u of sorted) {
    if (!out.length || u.box[axis] - end >= GUTTER) out.push([]);
    out[out.length - 1].push(u);
    end = Math.max(end, u.box[axis + 2]);
  }
  return out;
}

// Horizontal bands, with neighbours merged while they share a column structure: a row of
// column headings and the column bodies under it stay one block, so columns keep their heads.
function rowsOf(us) {
  const rows = bands(us, 1);
  const merged = [];
  for (const row of rows) {
    const prev = merged[merged.length - 1];
    if (prev && (bands(prev, 0).length > 1 || bands(row, 0).length > 1) && bands([...prev, ...row], 0).length > 1) {
      prev.push(...row);
    } else merged.push([...row]);
  }
  return merged;
}

// Returns { at: Map(unit -> [x, y] new top-left relative to the node), w, h }.
function layout(us) {
  const [x0, y0, x1, y1] = span(us);
  const identity = () => ({
    at: new Map(us.map((u) => [u, [u.box[0] - x0, u.box[1] - y0]])), w: x1 - x0, h: y1 - y0,
  });
  if (x1 - x0 <= WIDE || us.length < 2) return identity();
  const rows = rowsOf(us);
  if (rows.length > 1) {
    const at = new Map();
    let y = 0, w = 0, prevBottom = null;
    for (const row of rows) {
      const [rx0, ry0, , ry1] = span(row);
      const sub = layout(row);
      if (prevBottom !== null) y += ry0 - prevBottom;  // keep the original gap
      const dx = rx0 - x0 + sub.w <= WIDE ? rx0 - x0 : 0;
      for (const [u, [ux, uy]] of sub.at) at.set(u, [dx + ux, y + uy]);
      y += sub.h; w = Math.max(w, dx + sub.w); prevBottom = ry1;
    }
    return { at, w, h: y };
  }
  const cols = bands(us, 0);
  if (cols.length < 2) return identity();
  // A narrow side column (row labels, a legend) next to one dominant block stays beside it:
  // stacking it would save little width and cut the labels off from what they label.
  const widest = Math.max(...cols.map((c) => { const b = span(c); return b[2] - b[0]; }));
  if (x1 - x0 <= WIDE * 1.2 || x1 - x0 - widest < 400) return identity();
  // Pack columns left to right into rows no wider than WIDE, keeping their original gaps.
  const packed = [];
  let x = 0, prevRight = null;
  for (const col of cols) {
    const [cx0, cy0, cx1] = span(col);
    const sub = layout(col);
    let gap = prevRight === null ? 0 : cx0 - prevRight;
    if (!packed.length || x + gap + sub.w > WIDE) { packed.push([]); x = 0; gap = 0; }
    x += gap;
    packed[packed.length - 1].push({ sub, x, top: cy0 });
    x += sub.w; prevRight = cx1;
  }
  const at = new Map();
  let y = 0, w = 0;
  packed.forEach((row, i) => {
    if (i) y += STACK_GAP;
    const rowTop = Math.min(...row.map((c) => c.top));
    let h = 0;
    for (const c of row) {
      const dy = c.top - rowTop;
      for (const [u, [ux, uy]] of c.sub.at) at.set(u, [c.x + ux, y + dy + uy]);
      h = Math.max(h, dy + c.sub.h); w = Math.max(w, c.x + c.sub.w);
    }
    y += h;
  });
  return { at, w, h: y };
}

// Decoration that spans the sheet would pin every panel at full width: horizontal divider
// rules are dropped, and backdrop rectangles (a plain box behind three or more elements) are
// left out of the layout and re-fitted around their contents afterwards, keeping their padding.
function repack(elements) {
  const [sx0, , sx1] = span(elements.map((e) => ({ box: bbox(e) })));
  const isRule = (e) => (e.type === "line" || e.type === "arrow") && !e.startBinding && !e.endBinding &&
    Math.abs(e.height) < 4 && e.width > 0.6 * (sx1 - sx0) && e.width > WIDE;
  const bound = new Set(elements.filter((e) => e.containerId).map((e) => e.containerId));
  const encloses = (b, e) => { const [a, c, d, f] = bbox(e); return a >= b.x && c >= b.y && d <= b.x + b.width && f <= b.y + b.height; };
  const backdrops = elements.filter((b) => b.type === "rectangle" && !bound.has(b.id) && !b.groupIds?.length &&
    b.width > WIDE && elements.filter((e) => e !== b && encloses(b, e)).length >= 3);
  const inside = new Map(backdrops.map((b) => [b, elements.filter((e) => e !== b && encloses(b, e))]));
  const rest = elements.filter((e) => !isRule(e) && !backdrops.includes(e));

  const us = units(rest);
  const [x0, y0] = span(us);
  const { at } = layout(us);
  const moved = new Map();
  for (const u of us) {
    const [nx, ny] = at.get(u);
    const dx = x0 + nx - u.box[0], dy = y0 + ny - u.box[1];
    for (const e of u.els) moved.set(e.id, dx || dy ? { ...e, x: e.x + dx, y: e.y + dy } : e);
  }
  const fitted = backdrops.map((b) => {
    const kids = inside.get(b).map((e) => moved.get(e.id)).filter(Boolean);
    if (!kids.length) return b;
    const old = span(inside.get(b).map((e) => ({ box: bbox(e) })));
    const [a, c, d, f] = span(kids.map((e) => ({ box: bbox(e) })));
    const l = old[0] - b.x, t = old[1] - b.y, r = b.x + b.width - old[2], btm = b.y + b.height - old[3];
    return { ...b, x: a - l, y: c - t, width: d - a + l + r, height: f - c + t + btm };
  });
  return [...fitted, ...rest.map((e) => moved.get(e.id))];  // backdrops first, so they stay behind
}

async function localFonts(svg) {
  mkdirSync(FONTS, { recursive: true });
  for (const url of new Set(svg.match(/https?:[^"')\s]+\.woff2/g) || [])) {
    const file = join(FONTS, basename(url));
    if (!existsSync(file)) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`font ${url}: HTTP ${res.status}`);
      writeFileSync(file, Buffer.from(await res.arrayBuffer()));
    }
    svg = svg.split(url).join(`../../../fonts/${basename(url)}`);
  }
  return svg;
}

for (const f of files) {
  const scene = JSON.parse(readFileSync(join(DIR, f), "utf8"));
  const elements = scene.elements.filter((e) => !e.isDeleted);
  const name = basename(f, ".excalidraw");
  if (PANELS) {
    const outDir = join(DIR, "panels", name);
    mkdirSync(outDir, { recursive: true });
    const index = [];
    for (const s of sections(elements)) {
      const n = String(parseInt(s.title)).padStart(2, "0");
      let svg = await localFonts(await render(repack(cut(elements, s)), scene));
      const [, w, h] = svg.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/) || [];
      writeFileSync(join(outDir, `${n}.svg`), svg);
      index.push({ n, file: `${n}.svg`, title: s.title.replace(/^\d+\s+/, ""), width: +w, height: +h });
      console.log(`panels/${name}/${n}.svg  ${(+w).toFixed(0)}x${(+h).toFixed(0)}  ${(svg.length / 1024).toFixed(0)} KiB  ${s.title}`);
    }
    // Drop panels left over from an earlier cut (overwrite, don't wipe: mkdocs serve may hold them).
    for (const old of readdirSync(outDir)) {
      if (old.endsWith(".svg") && !index.some((p) => p.file === old)) rmSync(join(outDir, old));
    }
    if (!index.length) console.log(`${name}: no numbered section headings, nothing cut`);
    writeFileSync(join(outDir, "panels.json"), JSON.stringify(index, null, 2) + "\n");
    continue;
  }
  let svg = await render(elements, scene);
  for (const url of new Set(svg.match(/https?:[^"')\s]+\.woff2/g) || [])) {
    svg = svg.split(url).join(await dataUri(url));
  }
  const out = join(DIR, f.replace(/\.excalidraw$/, ".svg"));
  writeFileSync(out, svg);
  console.log(`${basename(out)}  ${(svg.length / 1024).toFixed(0)} KiB`);
}
await browser.close();
