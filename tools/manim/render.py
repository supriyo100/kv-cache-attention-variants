"""Render the Part 1 animations to docs/assets/video/<name>.webm plus a poster <name>.png.

    uv sync --extra anim
    uv run --extra anim python tools/manim/render.py                 # all of them
    uv run --extra anim python tools/manim/render.py paged_blocks    # one
    uv run --extra anim python tools/manim/render.py decode_cache --frames 2 6 12   # preview stills

Manim (Community) renders each scene to an H.264 mp4 at 720p30 in build/manim_media (ignored by
git). This script then re-encodes it with PyAV's bundled FFmpeg to VP9 webm (libvpx-vp9,
constant quality, no audio), so no system ffmpeg is needed, and saves the poster: the frame
POSTER_FROM_END seconds before the end, after the scene's summary is on screen and before it
fades out for the loop. Every number on screen is computed in the scene files from inference_lab.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "docs" / "assets" / "video"
MEDIA = ROOT / "build" / "manim_media"
PREVIEW = ROOT / "build" / "manim_preview"
SCENES = {
    # one media folder per scene, so several render.py processes can run side by side
    "decode_cache": "DecodeCache",
    "cache_shrink": "CacheShrink",
    "paged_blocks": "PagedBlocks",
    "evict_compress": "EvictCompress",
    "metrics_timeline": "MetricsTimeline",
    "batching_slots": "BatchingSlots",
    "chunked_prefill": "ChunkedPrefill",
    "batch_tradeoff": "BatchTradeoff",
    "prefix_ttft": "PrefixTtft",
    "spec_decode": "SpecDecode",
    "tpot_bytes": "TpotBytes",
    "cache_growth": "CacheGrowth",
    "mqa_share": "MqaShare",
    "gqa_groups": "GqaGroups",
    "mla_latent": "MlaLatent",
    "attention_read": "AttentionRead",
    "window_layers": "WindowLayers",
    "state_vs_cache": "StateVsCache",
    "lowrank_merge": "LowrankMerge",
    "tier_ladder": "TierLadder",
    "kv_transfer": "KvTransfer",
    "strategy_picker": "StrategyPicker",
    "runbook_alarm": "RunbookAlarm",
    "attention_cost": "AttentionCost",
    "flash_tiles": "FlashTiles",
}
MAX_BYTES = 1_500_000
POSTER_FROM_END = 1.0  # seconds; every scene ends with a >= 2 s hold, then a 0.6 s fade
CRF = (36, 40, 44, 48)  # tried in order until the webm fits MAX_BYTES


def manim(name: str, quality: str) -> Path:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "manim", "render", f"-q{quality}", "--media_dir", str(MEDIA / name),
           "--disable_caching", str(HERE / f"{name}.py"), SCENES[name]]
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    folder = {"l": "480p15", "m": "720p30", "h": "1080p60"}[quality]
    return MEDIA / name / "videos" / name / folder / f"{SCENES[name]}.mp4"


def to_webm(src: Path, dst: Path, crf: int) -> None:
    with av.open(str(src)) as inp, av.open(str(dst), mode="w", format="webm") as out:
        vin = inp.streams.video[0]
        r = vin.average_rate
        rate = Fraction(r.numerator, r.denominator) if r else Fraction(30)
        vout = out.add_stream("libvpx-vp9", rate=rate)
        vout.width, vout.height, vout.pix_fmt = vin.width, vin.height, "yuv420p"
        vout.options = {"crf": str(crf), "b": "0", "deadline": "good", "cpu-used": "2", "row-mt": "1"}
        for i, frame in enumerate(inp.decode(vin)):
            frame = frame.reformat(format="yuv420p")
            frame.pts, frame.time_base = i, 1 / rate  # one tick per frame, so the header has the duration
            for packet in vout.encode(frame):
                out.mux(packet)
        for packet in vout.encode():
            out.mux(packet)


def frames_at(src: Path, times: list[float]) -> list:
    """PIL images of the frames nearest each time (seconds; negative = from the end)."""
    with av.open(str(src)) as inp:
        stream = inp.streams.video[0]
        frames = [(float(f.pts * stream.time_base), f.to_image()) for f in inp.decode(stream)]
    end = frames[-1][0]
    out = []
    for t in times:
        t = end + t if t < 0 else t
        out.append(min(frames, key=lambda f: abs(f[0] - t))[1])
    return out


def duration(path: Path) -> float:
    """Seconds, from the container header (what a browser shows)."""
    with av.open(str(path)) as inp:
        return (inp.duration or 0) / av.time_base


def render(name: str, quality: str = "m") -> None:
    mp4 = manim(name, quality)
    OUT.mkdir(parents=True, exist_ok=True)
    webm = OUT / f"{name}.webm"
    for crf in CRF:
        to_webm(mp4, webm, crf)
        if webm.stat().st_size <= MAX_BYTES:
            break
    else:
        raise SystemExit(f"{webm} is {webm.stat().st_size:,} B even at crf {CRF[-1]}")
    poster = frames_at(mp4, [-POSTER_FROM_END])[0]
    # flat colors: a 96-color palette keeps the PNG small without visible banding
    poster.convert("RGB").quantize(96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
        OUT / f"{name}.png", optimize=True)
    print(f"{name}: {webm.stat().st_size:,} B, {duration(webm):.1f} s, crf {crf}, "
          f"{poster.width}x{poster.height}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {', '.join(SCENES)} (default: all)")
    ap.add_argument("--frames", nargs="+", type=float, help="only render at low quality and save stills")
    args = ap.parse_args()
    names = args.names or list(SCENES)
    unknown = set(names) - set(SCENES)
    if unknown:
        ap.error(f"unknown scene(s): {', '.join(sorted(unknown))}")
    for name in names:
        if args.frames:
            mp4 = manim(name, "l")
            PREVIEW.mkdir(parents=True, exist_ok=True)
            for t, img in zip(args.frames, frames_at(mp4, args.frames), strict=True):
                img.save(PREVIEW / f"{name}_{t:g}.png")
            print(f"{name}: {duration(mp4):.1f} s; stills in {PREVIEW}")
        else:
            render(name)


if __name__ == "__main__":
    main()
