// Export every docs/assets/excalidraw/*.excalidraw to a sibling .svg with fonts embedded.
//
//   cd tools/excalidraw_export && npm install && node export.mjs          (all drawings)
//   node export.mjs gqa mla                                              (only these)
//   node export.mjs --panels paged_attention                             (one SVG per section)
//
// --panels rebuilds each section of a drawing for the page column: it reads the boxes, labels and
// arrows from the .excalidraw file, lays them out again about 720 px wide with the text at 14 px or
// more (layout.cjs explains how), and writes docs/assets/excalidraw/panels/<name>/NN.svg plus a
// panels.json index. It stops with an error if a label is lost, too small, overlapping or outside
// its box, or if an arrow came loose. layouts.json holds settings for sections that need help:
//   {"<name>": {"<NN>": {"linear": [[x0, x1]], "keep": true, "cuts": [x], "width": 720, "parts": [{"box": [x0, y0, x1, y1]}],
//   "turn": [y0, y1], "move": [{"box": [x0, y0, x1, y1], "by": [dx, dy]}], "split": {"<arrow id>": [x]}, "linearY": [[y0, y1]], "skip": ["<id>"], "take": ["<id>"], "arrow": 44, "minFont": 13, "maxFont": 14, "accept": ["..."]}}}
// linear = x ranges drawn to scale, keep = don't split into blocks, cuts = where to break a chain
// (all in drawing px); move = shift everything centred in a box before the layout (wrap a row of
// cells); split = cut a timeline arrow; linearY = a plot's vertical axis; skip = sheet furniture to leave out;
// take = a box drawn so low that it falls in the next section;
// arrow = room for a sideways arrow in px; accept = problems someone looked at and judged harmless. Panel SVGs link the
// shared fonts in docs/assets/fonts instead of embedding them (hooks/embeds.py inlines them).
//   node export.mjs --panels --draft mla       write the panels even if a check fails
//
// Uses the same Excalidraw build as docs/assets/viewer/excalidraw.html, run in a locally
// installed Chrome/Edge through playwright-core (set CHROME_PATH to override the browser).
import { chromium } from "playwright-core";
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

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

const PANELS = process.argv.includes("--panels"), DRAFT = process.argv.includes("--draft");
const wanted = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const FONTS = resolve(DIR, "../fonts");
const HERE = dirname(fileURLToPath(import.meta.url));
const { parseHeading } = createRequire(import.meta.url)("./layout.cjs");
const HINTS = JSON.parse(readFileSync(join(HERE, "layouts.json"), "utf8"));
const SECTION_FONT = 26;  // same rule as hooks/embeds.py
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

if (PANELS) {
  // Measure labels with the fonts the drawings use, so wrapped lines fit when Excalidraw draws them.
  for (const [family, file] of [["Virgil", "Virgil"], ["Cascadia", "Cascadia"]]) {
    const b64 = readFileSync(join(FONTS, `${file}.woff2`)).toString("base64");
    await page.evaluate(async ([family, b64]) => {
      document.fonts.add(await new FontFace(family, `url(data:font/woff2;base64,${b64})`).load());
    }, [family, b64]);
  }
  await page.addScriptTag({ path: join(HERE, "layout.cjs") });
}
async function relayout(elements, hints) {
  return page.evaluate(({ elements, hints }) => {
    const ctx = document.createElement("canvas").getContext("2d");
    const names = { 1: "Virgil, 'Segoe UI Emoji'", 2: "Helvetica, 'Segoe UI Emoji'", 3: "Cascadia, 'Segoe UI Emoji'" };
    const measure = (s, size, family) => { ctx.font = `${size}px ${names[family] || names[1]}`; return ctx.measureText(s).width; };
    return window.XDLayout.layoutSection(elements, { ...hints, measure });
  }, { elements, hints });
}

async function render(elements, scene, pad = 24) {
  return page.evaluate(async ({ elements, scene, pad }) => {
    const el = await window.ExcalidrawLib.exportToSvg({
      elements,
      appState: {
        exportBackground: true,
        viewBackgroundColor: scene.appState?.viewBackgroundColor || "#ffffff",
        exportWithDarkMode: false,
        exportPadding: pad,
      },
      files: scene.files || {},
    });
    return el.outerHTML;
  }, { elements, scene, pad });
}

function bbox(e) {
  const xs = [e.x, e.x + e.width], ys = [e.y, e.y + e.height];
  for (const [px, py] of e.points || []) { xs.push(e.x + px); ys.push(e.y + py); }
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

// Section headings, each with the rectangle of the sheet it owns: from its own top down to the next
// row of headings, and across to the next heading on its row (side-by-side sections). A sheet with
// numbered headings is split at those only; otherwise every heading below the title counts.
function sections(elements) {
  const big = elements.filter((e) => e.type === "text" && (e.fontSize || 0) >= SECTION_FONT);
  const title = Math.max(...big.map((e) => e.fontSize));
  const all = big.filter((e) => e.fontSize < title && e.text.trim().length >= 6).map((e) => ({ ...parseHeading(e.text), x: e.x, y: e.y, id: e.id }));
  const numbered = all.filter((h) => h.n !== null);
  const heads = (numbered.length >= 3 ? numbered : all).sort((a, b) => a.y - b.y || a.x - b.x);
  const rows = [];
  for (const h of heads) {
    const row = rows.find((r) => Math.abs(r[0].y - h.y) < 40);
    if (row) row.push(h); else rows.push([h]);
  }
  const out = [];
  rows.forEach((row, i) => {
    row.sort((a, b) => a.x - b.x);
    const y1 = i + 1 < rows.length ? Math.min(...rows[i + 1].map((h) => h.y)) : Infinity;
    row.forEach((h, j) => out.push({ head: h, title: h.title, x0: j === 0 ? -Infinity : h.x,
      x1: j + 1 < row.length ? row[j + 1].x : Infinity, y0: h.y - 4, y1 }));
  });
  const own = heads.every((h, i) => heads.some((g) => g.n === i + 1));  // keep 1..N if that is what they are
  if (own) out.sort((a, b) => a.head.n - b.head.n);
  return out.map((s, i) => ({ ...s, n: i + 1 }));
}

function cut(elements, s, taken) {
  const byId = new Map(elements.map((e) => [e.id, e]));
  const inside = (e) => {
    const owner = e.containerId && byId.get(e.containerId) ? byId.get(e.containerId) : e;
    if (taken[owner.id]) return taken[owner.id] === s.n;
    const [a, b, c, d] = bbox(owner);
    const cx = (a + c) / 2, cy = (b + d) / 2;
    return cx >= s.x0 && cx < s.x1 && cy >= s.y0 && cy < s.y1;
  };
  return elements.filter(inside);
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

let failures = 0;
for (const f of files) {
  const scene = JSON.parse(readFileSync(join(DIR, f), "utf8"));
  const elements = scene.elements.filter((e) => !e.isDeleted);
  const name = basename(f, ".excalidraw");
  if (PANELS) {
    const outDir = join(DIR, "panels", name);
    mkdirSync(outDir, { recursive: true });
    const index = [];
    const taken = Object.fromEntries(Object.entries(HINTS[name] || {}).flatMap(([n, h]) => (h.take || []).map((id) => [id, +n])));
    for (const s of sections(elements)) {
      const n = String(s.n).padStart(2, "0"), hints = HINTS[name]?.[n] || {};
      const src = cut(elements, s, taken).filter((e) => e.id !== s.head.id);  // the page shows the title itself
      const r = await relayout(src, hints);
      const open = r.problems.filter((p) => !(hints.accept || []).some((a) => p.startsWith(a)));
      failures += open.length;
      const svg = await localFonts(await render(r.elements, scene, 12));
      const [, w, h] = svg.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/) || [];
      if (!open.length || DRAFT) writeFileSync(join(outDir, `${n}.svg`), svg);
      const minFont = Math.min(...r.elements.filter((e) => e.type === "text").map((e) => e.fontSize));
      index.push({ n, file: `${n}.svg`, title: s.title, width: +w, height: +h, minFont, labels: r.elements.filter((e) => e.type === "text").length });
      console.log(`panels/${name}/${n}.svg  ${(+w).toFixed(0)}x${(+h).toFixed(0)}  fit ${r.quality.toFixed(2)}  ${s.title}`);
      for (const p of open) console.log(`    ! ${p}`);
    }
    // Drop panels left over from an earlier cut (overwrite, don't wipe: mkdocs serve may hold them).
    for (const old of readdirSync(outDir)) {
      if (old.endsWith(".svg") && !index.some((p) => p.file === old)) rmSync(join(outDir, old));
    }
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
if (failures) { console.error(`${failures} problem(s): fix them or add a setting to layouts.json`); process.exitCode = 1; }
