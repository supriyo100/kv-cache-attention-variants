"""Build a PDF guide and its diagrams with headless Chrome or Edge.

    uv run python tools/publications/build.py          # diagrams, layout check, PDF

The layout check opens the pages in the browser and fails if anything leaves its page, runs into
the footer, or is set below 22 px.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p01_kv_cache  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "publications"
GUIDES = {"01-kv-cache-fundamentals": p01_kv_cache}
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]
CHECK = """<script>addEventListener('load',()=>{const bad=[];
document.querySelectorAll('.page').forEach((p,i)=>{const r=p.getBoundingClientRect(),f=p.querySelector('footer');
 const floor=f?f.getBoundingClientRect().top:r.bottom;
 p.querySelectorAll('*').forEach(e=>{if(e.closest('footer')||e.closest('defs'))return;const b=e.getBoundingClientRect();
  if(!b.width)return;const t=(e.textContent||'').trim().slice(0,40);
  if(!e.matches('.bleed,.bleed *')&&(b.bottom>floor+1||b.right>r.right-20||b.left<r.left+20))bad.push([i+1,e.tagName,'outside',t]);
  const own=[...e.childNodes].some(n=>n.nodeType==3&&n.data.trim());
  if(own&&parseFloat(getComputedStyle(e).fontSize)<22&&!e.matches('sub,sup'))bad.push([i+1,e.tagName,'small',t]);
  if(e.tagName=='PRE'&&e.scrollWidth>e.clientWidth)bad.push([i+1,'PRE','cut off',t]);
  if(e.tagName=='text'){const s=e.ownerSVGElement.getBoundingClientRect();
   if(b.right>s.right+1||b.left<s.left-1||b.bottom>s.bottom+1)bad.push([i+1,'text','outside its diagram',t])}});
});const o=document.createElement('output');o.id='check';o.textContent=JSON.stringify(bad);document.body.append(o)})</script>"""


def browser(*args: str) -> str:
    exe = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("chromium") or shutil.which("google-chrome")
    if not exe:
        raise SystemExit("Chrome, Edge or Chromium is needed to build the guides")
    return subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1080,1350", *args],
                          check=True, capture_output=True, timeout=60, encoding="utf-8").stdout


def build(slug: str) -> None:
    guide, out = GUIDES[slug], OUT / slug
    (out / "diagrams").mkdir(parents=True, exist_ok=True)
    for name, drawing in guide.DIAGRAMS.items():
        (out / "diagrams" / f"{name}.svg").write_text(drawing(), encoding="utf-8", newline="\n")
    doc = guide.html()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src = Path(tmp) / "guide.html"
        src.write_text(doc.replace("</body>", CHECK + "</body>"), encoding="utf-8")
        dom = browser(f"--user-data-dir={tmp}/a", "--dump-dom", src.as_uri())
        found = re.search(r'<output id="check">(.*?)</output>', dom, re.S)
        if not found:
            raise SystemExit("layout check did not run")
        bad = json.loads(html.unescape(found[1]))
        if bad:
            print(f"{slug}: layout problems\n  " + "\n  ".join(map(str, bad)))
        src.write_text(doc, encoding="utf-8")
        browser(f"--user-data-dir={tmp}/b", "--no-pdf-header-footer", f"--print-to-pdf={out / 'guide.pdf'}", src.as_uri())
    print("wrote", out / "guide.pdf")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    for name in GUIDES:
        build(name)
