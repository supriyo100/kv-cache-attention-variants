"""The Manim animations (tools/manim -> docs/assets/video): files, embeds, palette, provenance.

Nothing here renders: rendering needs the optional `anim` extra and takes minutes. These checks
read the committed files only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from inference_lab import disagg, flash, linear_attn, tiers
from inference_lab import kv_math as K
from inference_lab.kvcache import rows_with_cache, rows_without_cache
from inference_lab.quant import bytes_per_elem

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
VIDEO = DOCS / "assets" / "video"
SCENES = ROOT / "tools" / "manim"
METRIC_CLIPS = ("metrics_timeline", "batch_tradeoff", "prefix_ttft", "batching_slots", "chunked_prefill",
                "tpot_bytes", "spec_decode")
OPENERS = {  # every lesson and every step of Part 2 starts with an animation
    "study/kv/00": "attention_read", "study/kv/01": "decode_cache", "study/kv/02": "decode_cache",
    "study/kv/03": "cache_growth", "study/kv/04": "tpot_bytes", "study/kv/05": "gqa_groups",
    "study/kv/06": "mla_latent", "study/kv/07": "window_layers", "study/kv/08": "state_vs_cache",
    "study/kv/09": "paged_blocks", "study/kv/10": "prefix_ttft", "study/kv/11": "batching_slots",
    "study/kv/12": "evict_compress", "study/kv/13": "evict_compress", "study/kv/14": "lowrank_merge",
    "study/kv/15": "tier_ladder", "study/kv/16": "kv_transfer", "study/kv/17": "strategy_picker",
    "study/kv/18": "runbook_alarm",
    "path/01": "metrics_timeline", "path/02": "batch_tradeoff", "path/03": "attention_cost",
    "path/04": "cache_growth", "path/05": "cache_shrink", "path/06": "paged_blocks",
    "path/07": "paged_blocks", "path/08": "prefix_ttft", "path/09": "batching_slots",
    "path/10": "flash_tiles", "path/11": "evict_compress", "path/12": "spec_decode",
}
NAMES = tuple(sorted({"cache_shrink", "mqa_share", *METRIC_CLIPS, *OPENERS.values()}))
MAX_BYTES = 1_500_000
VIDEO_TAG = re.compile(r"<video\b[^>]*>", re.DOTALL)


def _embeds() -> list[tuple[Path, str]]:
    found = []
    for page in DOCS.rglob("*.md"):
        for tag in VIDEO_TAG.findall(page.read_text(encoding="utf-8")):
            found.append((page, tag))
    return found


def _attr(tag: str, name: str) -> str | None:
    m = re.search(rf'\b{name}="([^"]*)"', tag)
    return m[1] if m else None


def test_every_animation_is_rendered_small_and_vp9():
    for name in NAMES:
        webm, png = VIDEO / f"{name}.webm", VIDEO / f"{name}.png"
        assert webm.is_file() and png.is_file(), name
        assert webm.stat().st_size <= MAX_BYTES, (name, webm.stat().st_size)
        head = webm.read_bytes()[:512]
        assert head[:4] == bytes.fromhex("1a45dfa3") and b"webm" in head and b"V_VP9" in head, name
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name


def test_every_embedded_video_exists_with_its_poster():
    embeds = _embeds()
    assert embeds, "no <video> embeds found"
    used = set()
    for page, tag in embeds:
        src, poster = _attr(tag, "src"), _attr(tag, "poster")
        assert src and src.endswith(".webm") and poster, (page, tag)
        assert poster == src[: -len(".webm")] + ".png", (page, poster)
        for ref in (src, poster):
            target = (page.parent / ref).resolve()
            assert target.is_file(), (page, ref)
        assert (page.parent / src).resolve().stat().st_size <= MAX_BYTES
        for flag in ("muted", "loop", "playsinline", "controls"):
            assert re.search(rf"\s{flag}[\s>]", tag), (page, flag)
        assert _attr(tag, "preload") == "none" and _attr(tag, "aria-label"), page
        assert "autoplay" not in tag, page  # embeds.js starts playback, and only without reduced motion
        used.add(Path(src).stem)
    assert used == set(NAMES), used


def test_embeds_sit_in_an_ie_anim_figure_with_a_caption():
    for page in DOCS.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        for m in re.finditer(r"<figure class=\"ie-fig ie-anim\">(.*?)</figure>", text, re.DOTALL):
            body = m[1]
            assert body.count("<video") == 1, page
            cap = re.search(r"<figcaption>(.+?)</figcaption>", body, re.DOTALL)
            assert cap and len(re.sub(r"<[^>]+>", "", cap[1]).split()) >= 20, page
        assert text.count("<video") == text.count('<figure class="ie-fig ie-anim">'), page


def test_target_pages_embed_their_animations():
    want = {
        "01-decoding-without-a-cache.md": "decode_cache",
        "02-build-a-kv-cache.md": "decode_cache",
        "05-mqa-gqa.md": "cache_shrink",
        "06-mla.md": "cache_shrink",
        "09-fragmentation-and-paging.md": "paged_blocks",
        "10-prefix-caching.md": "paged_blocks",
        "12-eviction.md": "evict_compress",
        "13-quantization.md": "evict_compress",
    }
    metrics = (DOCS / "study" / "kv" / "metrics.md").read_text(encoding="utf-8")
    assert all(f"assets/video/{name}.webm" in metrics for name in METRIC_CLIPS)
    for page, name in want.items():
        assert f"assets/video/{name}.webm" in (DOCS / "study" / "kv" / page).read_text(encoding="utf-8"), page


def test_every_lesson_and_step_has_an_opener():
    pages = {f"{d}/{p.name[:2]}" for d in ("study/kv", "path") for p in (DOCS / d).glob("[0-9][0-9]-*.md")}
    assert pages == set(OPENERS)


@pytest.mark.parametrize("page,name", OPENERS.items())
def test_lesson_opens_with_its_animation(page, name):
    """Right after the opening paragraph, before the progress box and the first heading."""
    folder, number = page.rsplit("/", 1)
    (path,) = (DOCS / folder).glob(f"{number}-*.md")
    text = path.read_text(encoding="utf-8")
    at = text.index(f"assets/video/{name}.webm")
    assert at == re.search(r"assets/video/\w+\.webm", text).start()
    assert text.index('class="lede"') < at < text.index("\n## ")
    if folder == "study/kv":
        assert at < text.index('data-widget="progress"')


@pytest.mark.parametrize("name,modules", [
    ("decode_cache", ["inference_lab.kvcache"]),
    ("cache_shrink", ["inference_lab.kv_math"]),
    ("paged_blocks", ["inference_lab.paged"]),
    ("evict_compress", ["inference_lab.eviction", "inference_lab.kv_math", "inference_lab.quant"]),
    *[(name, ["inference_lab.metrics"]) for name in METRIC_CLIPS if name != "spec_decode"],
    ("spec_decode", ["inference_lab.specdec"]),
    *[(name, ["inference_lab.kv_math"]) for name in (
        "cache_growth", "gqa_groups", "mla_latent", "window_layers", "strategy_picker", "runbook_alarm", "attention_cost")],
    *[(name, ["inference_lab.transformer_basics"]) for name in ("mqa_share", "attention_read")],
    ("state_vs_cache", ["inference_lab.linear_attn"]),
    ("lowrank_merge", ["inference_lab.lowrank"]),
    ("tier_ladder", ["inference_lab.kv_math", "inference_lab.tiers"]),
    ("kv_transfer", ["inference_lab.disagg", "inference_lab.kv_math"]),
    ("flash_tiles", ["inference_lab.flash"]),
])
def test_scenes_take_their_numbers_from_inference_lab(name, modules):
    src = (SCENES / f"{name}.py").read_text(encoding="utf-8")
    for mod in modules:
        assert f"from {mod} import" in src, (name, mod)
    assert "MathTex" not in src and "Tex(" not in src, name  # no LaTeX on the render machine
    assert (SCENES / "render.py").read_text(encoding="utf-8").count(f'"{name}"') == 1


def test_scene_palette_matches_the_dark_theme_tokens():
    css = (DOCS / "assets" / "stylesheets" / "ie.css").read_text(encoding="utf-8")
    slate = css[css.index('[data-md-color-scheme="slate"]'):]
    slate = slate[: slate.index("}")]
    tokens = dict(re.findall(r"--ie-([\w-]+):\s*(#[0-9a-fA-F]{6})", slate))
    style = (SCENES / "ie_style.py").read_text(encoding="utf-8")
    pairs = re.findall(r'^\w+ = "(#[0-9a-fA-F]{6})"  # --ie-([\w-]+)$', style, re.MULTILINE)
    assert len(pairs) >= 9
    for hexval, token in pairs:
        assert tokens[token].lower() == hexval.lower(), token
    assert "#1b2128" in css  # the video frame background named in ie.css


def test_embeds_js_autoplays_only_without_reduced_motion():
    js = (DOCS / "assets" / "javascripts" / "embeds.js").read_text(encoding="utf-8")
    assert "prefers-reduced-motion: no-preference" in js and "IntersectionObserver" in js
    assert "figure.ie-fig:not(.ie-anim)" in js  # no second full-screen wrapper around the video


def test_labels_quote_library_numbers():
    k01 = (DOCS / "study" / "kv" / "01-decoding-without-a-cache.md").read_text(encoding="utf-8")
    naive, cached = rows_without_cache(4, 6), rows_with_cache(4, 6)
    assert f"{naive} rows in total, {naive - cached} of them repeats" in k01
    assert f"{cached} in total" in k01

    k05 = (DOCS / "study" / "kv" / "05-mqa-gqa.md").read_text(encoding="utf-8")
    sizes = {v: K.kv_bytes_per_token_variant(K.LLAMA3_8B, v) for v in ("mha", "gqa", "mqa", "mla")}
    for v, b in sizes.items():
        assert f"{b:,.0f}" in k05, v
    assert f"{sizes['mha'] / sizes['mla']:.1f} times smaller" in k05

    k13 = (DOCS / "study" / "kv" / "13-quantization.md").read_text(encoding="utf-8")
    share = bytes_per_elem(2, 32) / K.DTYPE_BYTES["bf16"]
    assert f"{100 * share:.0f} percent of the BF16 bytes" in k13
    assert f"{K.kv_bytes_per_token(K.LLAMA3_8B) * share:,.0f} bytes per token" in k13
    assert f"{bytes_per_elem(2, 32)} bytes per number" in k13


def _aria(name: str) -> str:
    return next(_attr(tag, "aria-label") for _, tag in _embeds() if f"/{name}.webm" in tag)


def test_new_clip_descriptions_quote_library_numbers():
    toy, gib = K.TOY_7B, 2**30
    full = K.kv_cache_bytes(K.LLAMA3_8B, 32_768) / gib
    mixed = K.kv_bytes_windowed(K.LLAMA3_8B, 32_768, 4096, global_every=4) / gib
    for part in (f"{full:g} GiB", f"{full / 2:g} GiB", f"{mixed:g} GiB", "512 MiB"):
        assert part in _aria("window_layers")
    assert f"{linear_attn.state_elems(128, 128):,}" in _aria("state_vs_cache")
    assert f"{linear_attn.cache_elems(100_000, 128, 128):,}" in _aria("state_vs_cache")
    assert f"{4096 * 32 + 32 * 128:,}" in _aria("lowrank_merge")
    for t in tiers.TIERS[1:3]:
        assert f"{1e5 * tiers.load_s_per_token(toy, t.gbs) * 1000:.0f} ms" in _aria("tier_ladder")
    assert f"{1e5 * tiers.recompute_s_per_token(toy, K.H100_SXM):.2f} seconds" in _aria("tier_ladder")
    assert f"{1000 * disagg.transfer_time(toy, 100_000, 50):.0f} ms" in _aria("kv_transfer")
    assert f"{disagg.prefill_time(toy, K.H100_SXM, 100_000):.2f} seconds" in _aria("kv_transfer")
    one = K.kv_cache_bytes(toy, 100_000) / 1e9
    assert f"{18 + 4 * one:.1f} GB" in _aria("runbook_alarm") and f"{18 + 2 * one:.1f} GB" in _aria("runbook_alarm")
    for t in (8192, 32_768, 131_072):
        assert f"{K.attention_flops(K.LLAMA3_8B, 1, t) / 1e9:.0f}" in _aria("attention_cost")
    for x in (flash.io_naive(16_384, 128), flash.io_flash(16_384, 128, 100_000)):
        assert f"{x * 2 / 2**20:,.0f} MiB" in _aria("flash_tiles")
