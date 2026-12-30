"""Render the LinkedIn series images (1920x1080) with headless Chrome or Edge.

    uv run python tools/linkedin_series_card.py

`page()` holds the look shared by every card in the series: dark title band, light panels,
dark takeaway. Each article supplies its own panels, so a new card is one function plus a line
in CARDS. Numbers come from inference_lab.kv_math; author-reported ones are labelled as such.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from inference_lab import kv_math as K

OUT = Path(__file__).resolve().parents[1] / "meta" / "linkedin"
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

CSS = """
*{box-sizing:border-box;margin:0}
body{width:1920px;height:1080px;overflow:hidden;background:#fff;color:#14203a;
  font-family:"Segoe UI","Open Sans",Arial,sans-serif}
header{height:262px;background:linear-gradient(100deg,#0b1430,#101c40 60%,#1a1a4a);color:#fff;
  padding:30px 60px;display:flex;justify-content:space-between;align-items:center}
.tag{display:inline-block;background:#2476ea;border-radius:8px;padding:4px 16px;font-size:25px;font-weight:700}
.sub{font-size:25px;margin-left:16px;color:#dbe4fa}
h1{font-size:60px;line-height:1.08;margin-top:14px;letter-spacing:-1px}
h1 b{color:#ffab26}
.hero{width:510px;border:2px solid #4a7fc4;border-radius:18px;padding:20px 28px;font-size:25px;line-height:1.35}
.hero b{display:block;font-size:42px;color:#ffab26;line-height:1.15}
main{padding:18px 24px;display:grid;gap:16px}
.panel{border:2px solid #cbd6e8;border-radius:16px;background:#f8faff;padding:16px 26px}
h2{font-size:32px;line-height:1.2}
h2 span{font-size:23px;font-weight:400;color:#44516c;margin-left:12px}
.row{display:grid;gap:14px;margin-top:14px}
.blue{--c:#1666d0;--b:#e2eeff}.purple{--c:#7a35cf;--b:#f0e6ff}
.orange{--c:#b85a00;--b:#ffeedd}.green{--c:#187a3b;--b:#e2f6e8}.grey{--c:#5b667c;--b:#edf0f5}
.card{background:var(--b);border:2px solid var(--c);border-radius:12px;padding:14px 16px;font-size:25px;line-height:1.35}
.card h3{font-size:29px;color:var(--c);line-height:1.2}
.card b{color:var(--c)}
.dark{background:#0f1a38;color:#fff;border-color:#0f1a38}
.dark h2{color:#ffab26}
footer{position:absolute;left:28px;right:28px;bottom:9px;display:flex;justify-content:space-between;
  font-size:18px;color:#44516c}
"""


def page(tag: str, sub: str, title: str, hero: str, body: str, note: str, css: str = "") -> str:
    return f"""<!doctype html><meta charset="utf-8"><style>{CSS}{css}</style>
<header><div><span class="tag">{tag}</span><span class="sub">{sub}</span><h1>{title}</h1></div>
<div class="hero">{hero}</div></header><main>{body}</main>
<footer><span>{note}</span><b>supriyo100.github.io/kv-cache-attention-variants</b></footer>"""


def one_formula() -> str:
    """Overview card for meta/linkedin/kv-cache-article.md."""
    m, context, gib = K.LLAMA3_70B, 128 * 1024, 2**30
    chat = K.kv_cache_bytes(m, context) / gib
    unshared = K.kv_cache_bytes(replace(m, kv_heads=m.q_heads, attention="mha"), context) / gib
    fits = {d: K.max_concurrent_tokens(m, K.H100_SXM, n_gpus=8, kv_dtype=d) // context for d in ("bf16", "fp8")}
    prefix = K.kv_cache_bytes(K.LLAMA3_8B, 2000)

    terms = [
        ("grey", "2", "key + value", "", "Always two"),
        ("grey", "B", "requests", "", "Your traffic"),
        ("purple", "S", "tokens kept", "Keep fewer tokens", "StreamingLLM, SnapKV<br>Sliding window (in model)"),
        ("blue", "L", "layers", "Share across layers", "CLA, YOCO"),
        ("blue", "H", "KV heads", "Share across heads", f"GQA, MQA<br><b>{unshared:.0f} → {chat:.0f} GiB</b>"),
        ("blue", "D", "head size", "Store a summary", "MLA (shrinks H × D)<br>Palu (added later)"),
        ("orange", "P", "bytes each", "Use fewer bits", f"FP8, then 4-bit<br><b>{chat:.0f} → {chat / 2:.0f} GiB</b>"),
    ]
    cells = "<i>×</i>".join(
        f'<div class="term {c}"><div class="big">{s}</div><div class="what">{w}</div>'
        f'<div class="fix"><strong>{fix}</strong>{how}</div></div>'
        for c, s, w, fix, how in terms
    )
    waste = [
        ("Paged memory", "No empty reserved space.<br>Use for any shared server."),
        ("Prefix caching", f"1,000 chats, one 2K prompt:<br><b>{1000 * prefix / gib:.0f} GiB → {prefix / 2**20:.0f} MiB</b>"),
        ("Offloading", "Park idle chats off the GPU,<br>if loading beats recomputing."),
    ]
    steps = ["Do the arithmetic", "Paging + prefix cache", "Offload idle chats", "8-bit cache", "Eviction or 4-bit, last"]
    risks = [("Shared caches", "can leak prompts"), ("Agents", "can lose early rules"), ("Paper results", "rarely compare")]
    body = f"""
<section class="panel"><h2>KV cache bytes = <span>multiply these together, then pick a letter to shrink</span></h2>
<div class="formula">{cells}</div>
<div class="key"><span class="blue">Comes with the model</span><span class="orange">Fewer bits: small loss at 8-bit</span>
<span class="purple">Fewer tokens: dropped ones are gone</span></div></section>
<section class="two"><div class="panel"><h2>Or waste less <span>no letter shrinks, values stay exact: try these first</span></h2>
<div class="row" style="grid-template-columns:repeat(3,1fr)">
{"".join(f'<div class="card green"><h3>{h}</h3>{t}</div>' for h, t in waste)}</div></div>
<div class="panel"><h2>Three risks to check</h2><ul>{"".join(f"<li><b>{a}</b> {b}</li>" for a, b in risks)}</ul></div></section>
<section class="panel dark order"><h2>Work in this order</h2><ol>
{"".join(f"<li><b>{i}</b>{s}</li>" for i, s in enumerate(steps, 1))}</ol></section>"""
    css = """
.formula{display:grid;grid-template-columns:.62fr 14px .62fr 14px 1.35fr 14px 1.12fr 14px 1.12fr 14px 1.22fr 14px 1.12fr;
  gap:5px;margin-top:10px;align-items:stretch}
.formula i{align-self:start;margin-top:26px;font-style:normal;font-size:28px;font-weight:700;color:#5b667c}
.term{background:var(--b);border:2px solid var(--c);border-radius:12px;text-align:center;padding:4px 6px 10px}
.big{font-size:74px;font-weight:800;color:var(--c);line-height:1.1}
.what{font-size:24px;color:#33405c;padding-bottom:7px;border-bottom:2px solid var(--c)}
.fix{font-size:23px;line-height:1.38;padding-top:8px}.fix strong{display:block;font-size:26px;color:var(--c)}
.fix b{font-size:27px}
.key{display:flex;gap:44px;margin-top:13px;font-size:24px}
.key span:before{content:"";display:inline-block;width:18px;height:18px;border-radius:4px;background:var(--c);
  margin-right:10px;vertical-align:-2px}
.two{display:grid;grid-template-columns:2.35fr 1fr;gap:16px}
ul{list-style:none;padding:0;margin-top:12px;font-size:27px;line-height:1.8}ul b{color:#b3263c}
.order{display:flex;align-items:center;gap:34px;padding:14px 26px}.order h2{white-space:nowrap}
ol{list-style:none;padding:0;display:flex;flex:1;justify-content:space-between;font-size:25px}
ol b{display:inline-block;width:34px;height:34px;line-height:34px;border-radius:50%;background:#2476ea;
  text-align:center;margin-right:9px}
"""
    return page(
        "LLM Inference Series", "The KV cache map",
        "<b>One formula</b> shows you<br>how to shrink the KV cache",
        f"<b>{chat:.0f} GiB</b>for one 128K-token request on Llama 3.1 70B. Eight H100s hold about "
        f"{fits['bf16']}, or {fits['fp8']} with an 8-bit cache.",
        body,
        "Calculated from model shapes and datasheets, 10% of memory kept free. Not benchmarks. Prefix example: Llama-3-8B.",
        css,
    )


CARDS = {"kv-cache-article.png": one_formula}


def render(html: str, out: Path) -> None:
    browser = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("chromium") or shutil.which("google-chrome")
    if not browser:
        raise SystemExit("Chrome, Edge or Chromium is needed to render the cards")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src = Path(tmp) / "card.html"
        src.write_text(html, encoding="utf-8")
        subprocess.run(
            [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1080",
             f"--user-data-dir={tmp}/profile", f"--screenshot={out}", src.as_uri()],
            check=True, capture_output=True, timeout=60,
        )
    print("wrote", out)


if __name__ == "__main__":
    for name, card in CARDS.items():
        render(card(), OUT / name)
