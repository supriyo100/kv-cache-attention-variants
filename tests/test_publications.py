"""The publication guides print numbers that inference_lab still produces, and ship their files."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "publications"))
import p01_kv_cache as p01

from inference_lab.kvcache import rows_with_cache, rows_without_cache

DIR = ROOT / "docs" / "publications" / "01-kv-cache-fundamentals"
ARTICLE = (DIR / "index.md").read_text(encoding="utf-8")


def test_calculated_facts():
    f = p01.facts()
    assert f["request_gib"] == 40 and f["fits"] == 10
    assert f["weights_gb"] == pytest.approx(141.2) and f["budget_gb"] == pytest.approx(434.8)
    assert f["ms_weights"] == pytest.approx(5.27, abs=0.01)
    assert f["ms_loaded"] == pytest.approx(21.29, abs=0.01)
    assert f["ms_compute"] == pytest.approx(0.61, abs=0.01)
    assert (f["max_8k"], f["safe_8k"], f["max_16k"], f["safe_16k"]) == (59, 52, 29, 26)
    assert 3 * f["request_gb"] < f["weights_gb"] < 4 * f["request_gb"]
    per_token = [p01.K.kv_bytes_per_token_variant(p01.M70, v) / 1024 for v in ("mha", "gqa", "mqa", "mla")]
    assert per_token == [2560, 320, 40, 90]
    assert (rows_without_cache(1000, 1000), rows_with_cache(1000, 1000)) == (1_499_500, 1_999)


def test_guide_and_article_agree():
    guide = p01.html()
    for number in ("1,499,500", "1,999", "320 KiB", "128 KiB", "2,560 GiB", "26.8 TB", "7.52 s", "1.29 s", "435 GB", "3.4 GiB", "11,100"):
        assert number in guide and number in ARTICLE, number
    for new, slow, fast in p01.MEASURED:
        assert f"| {new} | {slow:.2f} s | {fast:.2f} s | {slow / fast:.1f}× |" in ARTICLE


def test_article_example_runs():
    code = re.search(r"```python\n(.*?)```", ARTICLE, re.DOTALL)[1]
    scope: dict = {}
    exec(code, scope)  # noqa: S102  (our own article text)
    assert np.allclose(scope["full"], scope["out"])


def test_files_are_built_and_current():
    pdf = (DIR / "guide.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and len(p01.pages()) == 12
    for name, draw in p01.DIAGRAMS.items():
        assert (DIR / "diagrams" / f"{name}.svg").read_text(encoding="utf-8") == draw(), f"{name}: run tools/publications/build.py"
        assert f"diagrams/{name}.svg" in ARTICLE
