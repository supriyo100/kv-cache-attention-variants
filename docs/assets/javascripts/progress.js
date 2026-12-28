/* Progress widgets for Part 1 (the KV cache track). No dependencies.
     <div data-widget="curriculum"></div>                   map of every module (study/kv/index.md)
     <div data-widget="progress" data-module="K05"></div>    objectives and prerequisites, top of a module
     <div data-widget="checkpoint" data-module="K05"></div>  mark complete and go on, end of a module
   State lives in this browser only (localStorage, key IEProgress.KEY). Export/import moves it. */
(function () {
  "use strict";
  const P = window.IEProgress;
  if (!P) return;
  const SRC = document.currentScript ? document.currentScript.src : location.href;
  const DATA = new URL("../data/curriculum.json", SRC).href;
  const ROOT = new URL("../../", SRC).href;
  let curP = null;
  const curriculum = () => curP || (curP = fetch(DATA).then((r) => {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }));

  function load() { try { return P.parse(localStorage.getItem(P.KEY)); } catch (e) { return P.empty(); } }
  function save(p) {
    try { localStorage.setItem(P.KEY, JSON.stringify(p)); } catch (e) { /* no storage: lasts this page view */ }
    document.dispatchEvent(new CustomEvent("ie-progress"));
  }
  const today = () => new Date().toISOString().slice(0, 10);
  const url = (page) => ROOT + page.replace(/\.md$/, ".html");
  const here = (u) => new URL(u, location.href).pathname.replace(/index\.html$/, "");
  // A link to the page already open would only reload it; jump to that module's checkpoint
  // instead, which every module page mounts.
  const samePage = (page) => here(url(page)) === here(location.href);
  const href = (page, id) => (id && samePage(page) ? "#ie-check-" + id : url(page));
  // The theme's instant navigation swallows same-page hash clicks, so scroll by hand.
  document.addEventListener("click", (e) => {
    const a = e.target.closest && e.target.closest('a[href^="#ie-check-"]');
    const t = a && document.getElementById(a.getAttribute("href").slice(1));
    if (!t) return;
    e.preventDefault();
    e.stopPropagation();
    history.replaceState(null, "", a.getAttribute("href"));
    t.scrollIntoView({ behavior: "smooth", block: "center" });
  }, true);
  const byId = (c, id) => c.modules.find((m) => m.id === id);
  function el(tag, attrs, kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") n.textContent = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
    }
    (kids || []).forEach((c) => n.appendChild(typeof c === "string" ? document.createTextNode(c) : c));
    return n;
  }
  // Re-render on every progress change while mounted; drop the listener once the page is left.
  function live(root, render) {
    const f = () => { if (!root.isConnected) { document.removeEventListener("ie-progress", f); return; } render(); };
    document.addEventListener("ie-progress", f);
    render();
  }
  const STATE_LABEL = { done: "done", ready: "ready", early: "prerequisites open", planned: "coming soon" };
  function tile(c, p, m) {
    const s = P.moduleState(c, p, m.id);
    const kids = [el("span", { class: "ie-tile__id", text: m.id }), el("span", { class: "ie-tile__t", text: m.title }),
      el("span", { class: "ie-tile__s", text: STATE_LABEL[s] })];
    return s === "planned"
      ? el("span", { class: "ie-tile is-planned", "aria-disabled": "true" }, kids)
      : el("a", { class: "ie-tile is-" + s, href: href(m.page, m.id) }, kids);
  }

  function curriculumMap(root, c) {
    let armed = false;
    live(root, () => {
      const p = load();
      const pct = P.percent(c, p);
      const next = P.nextModule(c, p);
      const file = el("input", { type: "file", accept: "application/json", hidden: true, onchange: async (e) => {
        const f = e.target.files[0]; if (!f) return;
        save(P.merge(load(), P.parse(await f.text())));
      } });
      root.replaceChildren(el("div", { class: "ie-prog ie-ui" }, [
        el("div", { class: "ie-bar", role: "progressbar", "aria-valuenow": pct, "aria-valuemin": 0, "aria-valuemax": 100,
          "aria-label": "Part 1 progress" }, [el("span", { style: `width:${pct}%` })]),
        el("p", { class: "ie-prog__pct", text: `${pct}% of published modules complete` }),
        next ? el("a", { class: "md-button md-button--primary", href: href(next.page, next.id), text: `Continue: ${next.id} · ${next.title}` }) : el("span"),
        ...c.levels.map((lv) => el("section", { class: "ie-level" }, [
          el("h3", { text: `${lv.id.replace("L", "Level ")} · ${lv.title}` }),
          el("p", { class: "ie-level__blurb", text: lv.blurb }),
          el("div", { class: "ie-tiles" }, c.modules.filter((m) => m.level === lv.id).map((m) => tile(c, p, m))),
        ])),
        el("div", { class: "ie-prog__io" }, [
          el("button", { class: "md-button", type: "button", text: "Export progress", onclick: () => {
            const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(load(), null, 2)], { type: "application/json" })),
              download: `kv-progress-${today()}.json` });
            a.click(); URL.revokeObjectURL(a.href);
          } }),
          el("button", { class: "md-button", type: "button", text: "Import progress", onclick: () => file.click() }), file,
          el("button", { class: "md-button", type: "button", text: armed ? "Click again to erase" : "Reset", onclick: () => {
            if (armed) { armed = false; save(P.empty()); } else { armed = true; document.dispatchEvent(new CustomEvent("ie-progress")); }
          } }),
        ]),
      ]));
    });
  }

  function progressBox(root, c, id) {
    const m = byId(c, id);
    if (!m) throw new Error("unknown module " + id);
    live(root, () => {
      const p = load();
      const ticks = p.objectives[id] || [];
      const pre = m.prereqs.map((q) => {
        const pm = byId(c, q);
        return el("a", { class: "ie-pre" + (p.done[q] ? " is-done" : ""), href: href(pm.page, q), text: `${q} ${pm.title}` });
      });
      root.replaceChildren(el("aside", { class: "ie-prog ie-ui", "aria-label": "Module progress" }, [
        el("p", { class: "ie-prog__meta", text: `${m.id} · ${m.level.replace("L", "Level ")} · about ${m.minutes} min` + (p.done[id] ? ` · completed ${p.done[id]}` : "") }),
        pre.length ? el("p", { class: "ie-prog__pre" }, ["Builds on: ", ...pre]) : el("span"),
        el("p", { class: "ie-prog__h", text: "By the end you can:" }),
        el("ul", { class: "ie-prog__obj" }, m.objectives.map((o, i) => el("li", {}, [el("label", {}, [
          el("input", { type: "checkbox", checked: Boolean(ticks[i]), onchange: () => save(P.toggleObjective(load(), id, i, m.objectives.length)) }),
          " " + o])]))),
      ]));
    });
  }

  function checkpoint(root, c, id) {
    const m = byId(c, id);
    if (!m) throw new Error("unknown module " + id);
    live(root, () => {
      const p = load();
      const n = (p.objectives[id] || []).filter(Boolean).length;
      const done = Boolean(p.done[id]);
      const after = c.modules[c.modules.indexOf(m) + 1]; // next in the story, whatever is ticked
      const next = P.nextModule(c, p);
      root.id = "ie-check-" + id;
      root.replaceChildren(el("div", { class: "ie-prog ie-ui ie-check" }, [
        el("p", { text: `${n} of ${m.objectives.length} objectives ticked.` }),
        el("button", { type: "button", class: "md-button" + (done ? "" : " md-button--primary"),
          text: done ? `Completed ${p.done[id]} · undo` : `Mark ${m.id} complete`,
          onclick: () => save(P.setDone(load(), id, !done, today())) }),
        done && next && next !== after ? el("a", { class: "md-button", href: href(next.page, next.id), text: `Continue: ${next.id} · ${next.title}` }) : el("span"),
        samePage("study/kv/index.md") ? el("span") : el("a", { class: "ie-check__map", href: url("study/kv/index.md"), text: "See the whole map" }),
        m.bridge && after ? el("div", { class: "ie-bridge" }, [
          el("p", { text: m.bridge }),
          el("a", { href: href(after.page, after.id), text: `Next: ${after.id} · ${after.title}` }),
        ]) : el("span"),
      ]));
    });
  }

  const KINDS = { curriculum: curriculumMap, progress: progressBox, checkpoint };
  // The course bar (hooks/course_nav.py) is plain HTML; saved progress only marks finished lessons.
  function markBar() {
    const p = load();
    document.querySelectorAll(".course-bar a[data-module]").forEach((a) => a.classList.toggle("is-done", Boolean(p.done[a.dataset.module])));
  }
  document.addEventListener("ie-progress", markBar);
  function mount() {
    markBar();
    const nodes = [...document.querySelectorAll("[data-widget]")].filter((n) => KINDS[n.dataset.widget] && !n.dataset.mounted);
    if (!nodes.length) return;
    nodes.forEach((n) => { n.dataset.mounted = "1"; });
    curriculum().then((c) => nodes.forEach((n) => {
      try { KINDS[n.dataset.widget](n, c, n.dataset.module); } catch (e) { n.textContent = "Progress tracker failed to load: " + e.message; }
    })).catch(() => nodes.forEach((n) => {
      n.textContent = "Progress tracking needs the site to be served over http (mkdocs serve), not opened as a file.";
    }));
  }
  if (typeof document$ !== "undefined") document$.subscribe(mount);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
