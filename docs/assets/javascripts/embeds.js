// Load the live Excalidraw viewer only when its <details> is first opened.
document.addEventListener("toggle", function (event) {
  var details = event.target;
  if (!details.classList || !details.classList.contains("xd-live") || !details.open) return;
  var frame = details.querySelector("iframe[data-src]");
  if (frame) {
    frame.src = frame.getAttribute("data-src");
    frame.removeAttribute("data-src");
  }
}, true);

// Full screen for any figure. Uses the Fullscreen API, or a fixed overlay where the API is missing
// or refused (iPhone Safari). Fires "ie-fullscreen" on the figure whenever its state changes.
window.IEFull = (function () {
  var current = null;
  function is(fig) { return document.fullscreenElement === fig || fig.classList.contains("fs-fallback"); }
  function notify(fig) { fig.dispatchEvent(new CustomEvent("ie-fullscreen", { detail: is(fig) })); }
  function overlay(fig, on) {
    fig.classList.toggle("fs-fallback", on);
    document.documentElement.classList.toggle("fs-lock", on);
    current = on ? fig : null;
    notify(fig);
  }
  function enter(fig) {
    current = fig;
    if (fig.requestFullscreen) fig.requestFullscreen().catch(function () { overlay(fig, true); });
    else overlay(fig, true);
  }
  function exit(fig) {
    if (document.fullscreenElement === fig) document.exitFullscreen();
    else if (fig.classList.contains("fs-fallback")) overlay(fig, false);
  }
  function toggle(fig) { if (is(fig)) exit(fig); else enter(fig); }
  document.addEventListener("fullscreenchange", function () {
    var fig = current;
    if (fig) notify(fig);
    if (!document.fullscreenElement && fig && !fig.classList.contains("fs-fallback")) current = null;
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && current && current.classList.contains("fs-fallback")) overlay(current, false);
  });
  return { is: is, enter: enter, exit: exit, toggle: toggle };
})();

// Excalidraw posters (hooks/embeds.py). Two states:
//   fit    - the whole drawing at column width, no inner scrolling; a click zooms in there.
//   zoomed - the drawing at a fixed scale inside a pannable stage (drag, scroll, arrow keys).
// Section chips, +/-, Ctrl+wheel and "#sheet-<name>@<n>" links all move between them.
(function () {
  var LEVELS = [0.35, 0.5, 0.7, 1, 1.4];

  function setup(fig) {
    if (fig.dataset.ready) return;
    fig.dataset.ready = "1";
    var stage = fig.querySelector(".xd-stage");
    var img = stage && stage.querySelector("img");
    if (!img) return;
    var readZoom = +fig.dataset.zoom || 0.7;
    var level = fig.querySelector(".xd-level");
    var fullBtn = fig.querySelector('[data-act="full"]');
    var zoom = "fit";

    // The live viewer: its own Full screen button, and the poster's "Live" toggle (full screen only)
    // that swaps the image stage for it. Opening the <details> is what lazy-loads the iframe.
    var live = fig.querySelector(".xd-live");
    var panel = live && live.querySelector(".xd-live__panel");
    var liveBtn = fig.querySelector('[data-act="live"]');
    var liveFull = panel && panel.querySelector('[data-act="live-full"]');
    var wasOpen = false;
    function setLive(on) {
      if (!live || !liveBtn || on === fig.classList.contains("live")) return;
      if (on) { wasOpen = live.open; live.open = true; } else live.open = wasOpen;
      fig.classList.toggle("live", on);
      liveBtn.setAttribute("aria-pressed", on ? "true" : "false");
      liveBtn.textContent = on ? "Image" : "Live";
      if (!on) stage.focus({ preventScroll: true });
    }
    if (liveFull) {
      liveFull.addEventListener("click", function () { IEFull.toggle(panel); });
      panel.addEventListener("ie-fullscreen", function () {
        var on = IEFull.is(panel);
        liveFull.textContent = on ? "Exit full screen" : "Full screen";
        var frame = panel.querySelector("iframe");
        if (on && frame) frame.focus();
      });
    }

    function natural() { return +img.getAttribute("width") || img.naturalWidth || 1; }
    function fitScale() { return stage.clientWidth / natural(); }
    function label() {
      var s = zoom === "fit" ? fitScale() : zoom;
      level.textContent = (zoom === "fit" ? "Fit · " : "") + Math.round(s * 100) + "%";
    }

    // Set the zoom, keeping image point (fx, fy) (fractions) at stage point (sx, sy) (pixels).
    function setZoom(z, fx, fy, sx, sy) {
      if (z !== "fit" && z <= fitScale() * 1.02 && !IEFull.is(fig)) z = "fit";
      zoom = z;
      fig.classList.toggle("zoomed", z !== "fit");
      img.style.width = z === "fit" ? "" : Math.round(natural() * z) + "px";
      if (z !== "fit" && fx !== undefined) {
        stage.scrollLeft = fx * img.clientWidth - sx;
        stage.scrollTop = fy * img.clientHeight - sy;
      }
      label();
    }
    function step(dir, fx, fy, sx, sy) {
      var cur = zoom === "fit" ? fitScale() : zoom;
      var next = dir > 0 ? LEVELS.find(function (l) { return l > cur * 1.02; })
                         : LEVELS.slice().reverse().find(function (l) { return l < cur * 0.98; });
      if (fx === undefined) {  // keep the centre of the view
        sx = stage.clientWidth / 2;
        sy = Math.min(stage.clientHeight, window.innerHeight) / 2;
        fx = (stage.scrollLeft + sx) / img.clientWidth;
        fy = (stage.scrollTop + sy) / img.clientHeight;
      }
      setZoom(next === undefined ? (dir > 0 ? LEVELS[LEVELS.length - 1] : "fit") : next, fx, fy, sx, sy);
    }

    fig.querySelector(".xd-bar").addEventListener("click", function (e) {
      var b = e.target.closest("button[data-act]");
      if (!b) return;
      var act = b.dataset.act;
      if (act === "in") step(1);
      else if (act === "out") step(-1);
      else if (act === "fit") setZoom("fit");
      else if (act === "full") IEFull.toggle(fig);
      else if (act === "live") setLive(!fig.classList.contains("live"));
    });
    fig.addEventListener("ie-fullscreen", function () {
      var on = IEFull.is(fig);
      fullBtn.textContent = on ? "Exit full screen" : "Full screen";
      if (!on) setLive(false);
      if (!on && zoom !== "fit" && zoom <= fitScale()) setZoom("fit");
      label();
    });

    function jump(b) {
      var go = function () {
        setZoom(Math.max(readZoom, zoom === "fit" ? 0 : zoom), +b.dataset.x, +b.dataset.y, 24, 16);
        if (!IEFull.is(fig)) {
          var top = fig.getBoundingClientRect().top;
          if (top < 0 || top > window.innerHeight * 0.4) fig.scrollIntoView({ block: "start" });
        }
      };
      img.loading = "eager";
      if (img.complete && img.naturalWidth) go(); else img.addEventListener("load", go, { once: true });
      fig.querySelectorAll(".xd-sections button").forEach(function (o) { o.classList.toggle("on", o === b); });
    }
    fig.querySelectorAll(".xd-sections button").forEach(function (b) {
      b.addEventListener("click", function () { jump(b); });
    });
    fig.jump = function (n) {
      var b = fig.querySelectorAll(".xd-sections button")[n];
      if (b) jump(b); else fig.scrollIntoView({ block: "start" });
    };

    // Pointer: drag pans when zoomed; a click without movement zooms in at that point.
    var drag = null;
    stage.addEventListener("pointerdown", function (e) {
      if (e.button !== 0 || (e.pointerType !== "mouse" && zoom !== "fit")) return;
      drag = { x: e.clientX, y: e.clientY, l: stage.scrollLeft, t: stage.scrollTop, moved: false, id: e.pointerId };
    });
    stage.addEventListener("pointermove", function (e) {
      if (!drag || zoom === "fit" || e.pointerType !== "mouse") return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.abs(dx) + Math.abs(dy) > 4) {
        drag.moved = true;
        stage.classList.add("dragging");
        stage.setPointerCapture(drag.id);
      }
      if (drag.moved) {
        stage.scrollLeft = drag.l - dx;
        stage.scrollTop = drag.t - dy;
      }
    });
    stage.addEventListener("pointerup", function (e) {
      var d = drag;
      drag = null;
      stage.classList.remove("dragging");
      if (!d || d.moved || zoom !== "fit") return;
      var r = img.getBoundingClientRect();
      var fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
      var sr = stage.getBoundingClientRect();
      // the zoomed stage is shorter than the fitted image, so put the clicked point mid-stage
      setZoom(readZoom, fx, fy, e.clientX - sr.left, Math.min(stage.clientHeight || 400, 420) / 2);
      if (sr.top < 0) fig.scrollIntoView({ block: "start" });
    });
    stage.addEventListener("pointercancel", function () { drag = null; stage.classList.remove("dragging"); });

    stage.addEventListener("wheel", function (e) {
      if (!e.ctrlKey) return;
      e.preventDefault();
      var r = img.getBoundingClientRect(), sr = stage.getBoundingClientRect();
      step(e.deltaY < 0 ? 1 : -1, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height,
           e.clientX - sr.left, e.clientY - sr.top);
    }, { passive: false });

    stage.addEventListener("keydown", function (e) {
      if (e.key === "+" || e.key === "=") step(1);
      else if (e.key === "-" || e.key === "_") step(-1);
      else if (e.key === "0") setZoom("fit");
      else if (e.key === "f" || e.key === "F") IEFull.toggle(fig);
      else if ((e.key === "l" || e.key === "L") && IEFull.is(fig)) setLive(true);
      else if (e.key === "Escape" && zoom !== "fit" && !IEFull.is(fig)) setZoom("fit");
      else return;
      e.preventDefault();
    });

    if (window.ResizeObserver) new ResizeObserver(label).observe(stage);
    img.addEventListener("load", label);
    label();
  }

  // "#sheet-<name>-<NN>" is one sketch of a drawing, "#sheet-<name>@<n>" the n-th section of its
  // sheet. Both open the matching sketch. A section that was not cut into a sketch opens the whole
  // sheet and zooms there. Returns false when the drawing is not on this page.
  function show(hash) {
    var step = /^#sheet-[\w-]+-\d+$/.test(hash) && document.getElementById(hash.slice(1));
    var m = !step && hash.match(/^#sheet-([\w-]+)@(\d+)$/);
    var seq = m && document.querySelector('.xd-seq[data-sheet="' + m[1] + '"]');
    if (seq) step = seq.querySelector('.xd-seq__item[data-at~="' + m[2] + '"]');
    if (step) {
      step.parentNode.querySelectorAll(":scope > .xd-seq__item[open]").forEach(function (o) { if (o !== step) o.open = false; });
      step.open = true;
      // after the layout of the closed and opened steps has settled
      requestAnimationFrame(function () {
        step.scrollIntoView({ block: "start" });
        step.querySelector("summary").focus({ preventScroll: true });
      });
      return true;
    }
    var img = m && document.querySelector('.xd-poster img[src$="/' + m[1] + '.svg"]');
    if (!img) return false;
    var whole = img.closest(".xd-seq__whole");
    if (whole) whole.open = true;
    img.closest(".xd-poster").jump(+m[2]);
    return true;
  }

  function init() {
    document.querySelectorAll(".xd-poster").forEach(setup);
    document.querySelectorAll('a[href*="#sheet-"]').forEach(function (a) {
      if (a.dataset.sheet) return;
      a.dataset.sheet = "1";
      a.addEventListener("click", function (e) {
        if (e.ctrlKey || e.metaKey || e.shiftKey || a.pathname !== location.pathname) return;
        if (!show(a.hash)) return;
        e.preventDefault();
        history.replaceState(history.state, "", a.hash);
      });
    });
    // Arriving from another page with one of these addresses.
    if (location.hash.indexOf("#sheet-") === 0) show(location.hash);
  }
  // document$ (Material instant navigation) re-runs init after page swaps; it does not emit when the
  // site is opened from file://, so also run on first load. init() is idempotent.
  if (window.document$) window.document$.subscribe(init);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

// Plates, path figures and HTML diagrams: a Full screen button, and in full screen a fit-to-screen
// view with zoom (+ / -, Ctrl + wheel), drag to pan, 0 to fit. On touch screens a tap on a plate
// or figure opens it full screen.
(function () {
  var STEP = 1.25, MAX = 4;

  function button(label, act, title) {
    var b = document.createElement("button");
    b.type = "button"; b.dataset.act = act; b.textContent = label; if (title) b.title = title;
    return b;
  }

  function setup(fig) {
    if (fig.dataset.fsReady) return;
    fig.dataset.fsReady = "1";
    var isPlate = fig.classList.contains("vs-plate");
    var svg = isPlate ? fig.querySelector(".vs-plate__canvas > svg") : fig.querySelector(":scope > svg");
    var stage = null;
    if (isPlate) stage = fig.querySelector(".vs-plate__canvas");
    else if (svg) {
      stage = document.createElement("div");
      stage.className = "fs-stage";
      svg.parentNode.insertBefore(stage, svg);
      stage.appendChild(svg);
    }
    var tools = document.createElement("span");
    tools.className = "fs-tools";
    var level = null;
    if (svg) {
      tools.appendChild(button("−", "out", "Zoom out (−)"));
      level = document.createElement("output"); level.className = "fs-level"; level.textContent = "Fit";
      tools.appendChild(level);
      tools.appendChild(button("+", "in", "Zoom in (+)"));
      tools.appendChild(button("Fit", "fit", "Fit to screen (0)"));
    }
    var full = button("⛶ Full screen", "full", "Full screen (F)");
    full.className = "fs-btn";
    if (isPlate) {
      var bar = fig.querySelector(".vs-plate__bar");
      var open = bar.querySelector(".vs-plate__open");
      bar.insertBefore(tools, open); bar.insertBefore(full, open);
    } else {
      var holder = document.createElement("div");
      holder.className = "fs-bar";
      holder.appendChild(tools); holder.appendChild(full);
      fig.insertBefore(holder, fig.firstChild);
    }

    var natural = 1000, aspect = 1.6, zoom = "fit";
    if (svg) {
      var vb = (svg.getAttribute("viewBox") || "").split(/[\s,]+/).map(Number);
      if (vb[2] && vb[3]) { natural = vb[2]; aspect = vb[2] / vb[3]; }
    }
    function fitWidth() {
      var w = stage.clientWidth - 24, h = stage.clientHeight - 24;
      return Math.max(200, Math.min(w, h * aspect));
    }
    function label() {
      if (!level) return;
      var s = (zoom === "fit" ? fitWidth() : zoom * natural) / natural;
      level.textContent = (zoom === "fit" ? "Fit · " : "") + Math.round(s * 100) + "%";
    }
    function apply(z, fx, fy, sx, sy) {
      if (!svg) return;
      if (!IEFull.is(fig)) {
        zoom = "fit"; svg.style.width = ""; svg.style.maxHeight = ""; fig.classList.remove("fs-zoomed");
        return;
      }
      zoom = z;
      svg.style.maxHeight = "none";
      svg.style.width = Math.round(z === "fit" ? fitWidth() : z * natural) + "px";
      fig.classList.toggle("fs-zoomed", z !== "fit");
      if (fx !== undefined) {
        stage.scrollLeft = fx * svg.clientWidth - sx;
        stage.scrollTop = fy * svg.clientHeight - sy;
      }
      label();
    }
    function step(dir, fx, fy, sx, sy) {
      var cur = (zoom === "fit" ? fitWidth() : zoom * natural) / natural;
      var next = dir > 0 ? Math.min(MAX, cur * STEP) : cur / STEP;
      if (fx === undefined) {
        sx = stage.clientWidth / 2; sy = stage.clientHeight / 2;
        fx = (stage.scrollLeft + sx) / svg.clientWidth; fy = (stage.scrollTop + sy) / svg.clientHeight;
      }
      apply(next * natural <= fitWidth() ? "fit" : next, fx, fy, sx, sy);
    }

    fig.addEventListener("click", function (e) {
      var b = e.target.closest("button[data-act]");
      if (!b || !fig.contains(b) || b.closest(".xd-bar")) return;
      var act = b.dataset.act;
      if (act === "full") IEFull.toggle(fig);
      else if (act === "in") step(1);
      else if (act === "out") step(-1);
      else if (act === "fit") apply("fit");
    });
    fig.addEventListener("ie-fullscreen", function () {
      var on = IEFull.is(fig);
      full.textContent = on ? "Exit" : "⛶ Full screen";
      // wait one frame so the stage has its full-screen size; on narrow screens open at a readable 75 %
      requestAnimationFrame(function () {
        var small = on && svg && fitWidth() / natural < 0.6;
        apply(small ? 0.75 : "fit", small ? 0 : undefined, small ? 0.5 : undefined, small ? 0 : undefined, small ? stage.clientHeight / 2 : undefined);
        if (on && stage) stage.focus({ preventScroll: true });
      });
    });
    if (!stage || !svg) return;
    stage.tabIndex = 0;
    window.addEventListener("resize", function () { if (IEFull.is(fig) && zoom === "fit") apply("fit"); });
    stage.addEventListener("click", function (e) {
      if (IEFull.is(fig) || !window.matchMedia("(hover: none)").matches) return;
      if (e.target.closest("a, button")) return;
      IEFull.enter(fig);
    });
    stage.addEventListener("wheel", function (e) {
      if (!e.ctrlKey || !IEFull.is(fig)) return;
      e.preventDefault();
      var r = svg.getBoundingClientRect(), sr = stage.getBoundingClientRect();
      step(e.deltaY < 0 ? 1 : -1, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height,
           e.clientX - sr.left, e.clientY - sr.top);
    }, { passive: false });
    stage.addEventListener("keydown", function (e) {
      if (!IEFull.is(fig)) {
        if (e.key === "f" || e.key === "F") { IEFull.enter(fig); e.preventDefault(); }
        return;
      }
      if (e.key === "+" || e.key === "=") step(1);
      else if (e.key === "-" || e.key === "_") step(-1);
      else if (e.key === "0") apply("fit");
      else return;
      e.preventDefault();
    });
    var drag = null;
    stage.addEventListener("pointerdown", function (e) {
      if (!IEFull.is(fig) || zoom === "fit" || e.pointerType !== "mouse" || e.button !== 0) return;
      drag = { x: e.clientX, y: e.clientY, l: stage.scrollLeft, t: stage.scrollTop };
      stage.classList.add("dragging"); stage.setPointerCapture(e.pointerId);
    });
    stage.addEventListener("pointermove", function (e) {
      if (!drag) return;
      stage.scrollLeft = drag.l - (e.clientX - drag.x); stage.scrollTop = drag.t - (e.clientY - drag.y);
    });
    function end() { drag = null; stage.classList.remove("dragging"); }
    stage.addEventListener("pointerup", end);
    stage.addEventListener("pointercancel", end);
  }

  // Animations (figure.ie-anim) are left alone: the <video> controls carry their own full screen.
  function init() { document.querySelectorAll(".vs-plate, .md-typeset figure.ie-fig:not(.ie-anim), .dg-embed").forEach(setup); }
  if (window.document$) window.document$.subscribe(init);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

// Manim animations (<figure class="ie-anim"><video muted loop playsinline preload="none" controls>).
// They play while at least half on screen and pause when scrolled away, but only for readers whose
// system reports no reduced-motion preference; everyone else sees the poster and the controls.
// A video the reader paused stays paused until they press play again.
(function () {
  var io = null;
  function observer() {
    if (io) return io;
    io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (e.isIntersecting && e.intersectionRatio >= 0.5) {
          if (v.dataset.userPaused || !v.paused) return;
          v.preload = "auto";
          var p = v.play();
          if (p && p.catch) p.catch(function () {});  // autoplay refused: poster + controls remain
        } else if (!v.paused) {
          v.dataset.autoPaused = "1";
          v.pause();
        }
      });
    }, { threshold: [0, 0.5] });
    return io;
  }
  function init() {
    var still = !window.matchMedia || !window.matchMedia("(prefers-reduced-motion: no-preference)").matches;
    if (still || !("IntersectionObserver" in window)) return;
    document.querySelectorAll("figure.ie-anim video").forEach(function (v) {
      if (v.dataset.animReady) return;
      v.dataset.animReady = "1";
      v.addEventListener("pause", function () {
        if (v.dataset.autoPaused) delete v.dataset.autoPaused;
        else if (!v.ended) v.dataset.userPaused = "1";
      });
      v.addEventListener("play", function () { delete v.dataset.userPaused; });
      observer().observe(v);
    });
  }
  if (window.document$) window.document$.subscribe(init);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
