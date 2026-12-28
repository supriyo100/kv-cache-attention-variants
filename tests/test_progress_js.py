"""Runs the Node unit tests in tests/js from pytest."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_progress_core_js():
    r = subprocess.run([NODE, "--test", str(ROOT / "tests/js/progress-core.test.cjs")],
                       capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_kv_core_js():
    """Level 0 widget maths (docs/assets/javascripts/kv-core.js): K01 rows, K04 roofline and latency."""
    r = subprocess.run([NODE, "--test", str(ROOT / "tests/js/kv-core.test.cjs")],
                       capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_excalidraw_layout_js():
    """The panel layout (tools/excalidraw_export/layout.cjs): order, scale, wrapping and its own checks."""
    r = subprocess.run([NODE, "--test", str(ROOT / "tests/js/excalidraw-layout.test.cjs")],
                       capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
