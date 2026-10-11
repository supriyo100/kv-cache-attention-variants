"""Keeps docs/assets/data/curriculum.json, the module pages and mkdocs.yml consistent.

Published modules must exist, be in the nav, mount both progress widgets, follow the tutor
template in order, and link only to interview questions that exist."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CUR = json.loads((DOCS / "assets/data/curriculum.json").read_text(encoding="utf-8"))
MODULES = CUR["modules"]
PUBLISHED = [m for m in MODULES if m["status"] == "published"]
NAV = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")

REQUIRED_HEADINGS = [
    "## The question",
    "## Intuition first",
    "## Work it by hand",
    "## The mechanism",
    "## Build it",
    "## In production",
    "## Where research is going",
    "## Check yourself",
    "## Takeaways",
]


def test_ids_unique_ordered_and_well_formed():
    ids = [m["id"] for m in MODULES]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"K\d\d", i) for i in ids)
    assert ids == sorted(ids)


def test_levels_exist_and_are_monotone():
    levels = [lv["id"] for lv in CUR["levels"]]
    order = [levels.index(m["level"]) for m in MODULES]
    assert order == sorted(order), "modules must be grouped by level, simple to complex"


def test_prereqs_point_backwards():
    seen: set[str] = set()
    for m in MODULES:
        for p in m["prereqs"]:
            assert p in seen, f"{m['id']} requires {p}, which is not earlier in the course"
        seen.add(m["id"])


def test_fields_are_sane():
    for m in MODULES:
        assert m["kind"] in {"hub", "module"}
        assert m["status"] in {"planned", "published"}
        assert 10 <= m["minutes"] <= 90
        assert 2 <= len(m["objectives"]) <= 5
        assert m["page"].startswith("study/kv/") and m["page"].endswith(".md")


def test_published_pages_exist_mount_widgets_and_are_in_nav():
    for m in PUBLISHED:
        text = (DOCS / m["page"]).read_text(encoding="utf-8")
        assert f'data-widget="progress" data-module="{m["id"]}"' in text or m["kind"] == "hub"
        assert f'data-widget="checkpoint" data-module="{m["id"]}"' in text or m["kind"] == "hub"
        assert m["page"] in NAV, f"{m['page']} missing from mkdocs.yml nav"


def test_published_modules_follow_the_template_in_order():
    for m in PUBLISHED:
        if m["kind"] != "module":
            continue
        lines = (DOCS / m["page"]).read_text(encoding="utf-8").splitlines()
        h2 = [ln.strip() for ln in lines if ln.startswith("## ")]
        positions = [h2.index(h) if h in h2 else -1 for h in REQUIRED_HEADINGS]
        assert -1 not in positions, f"{m['id']} missing {[h for h, p in zip(REQUIRED_HEADINGS, positions) if p < 0]}"
        assert positions == sorted(positions), f"{m['id']} template sections out of order"


def test_linked_questions_exist():
    bank = (DOCS / "study/interview_questions.md").read_text(encoding="utf-8")
    have = set(re.findall(r"^### (Q\d+[a-z]?)\. ", bank, flags=re.MULTILINE))
    for m in MODULES:
        missing = set(m["questions"]) - have
        assert not missing, f"{m['id']} links unknown questions {missing}"


def test_sota_links_resolve_for_published_modules():
    for m in PUBLISHED:
        for link in m["sota"]:
            assert (DOCS / link.split("#")[0]).exists(), f"{m['id']} → {link}"


def test_hub_is_published_and_mounts_the_map():
    hub = next(m for m in MODULES if m["kind"] == "hub")
    assert hub["status"] == "published"
    assert 'data-widget="curriculum"' in (DOCS / hub["page"]).read_text(encoding="utf-8")


def test_progress_scripts_are_registered_in_order():
    core = NAV.index("assets/javascripts/progress-core.js")
    ui = NAV.index("assets/javascripts/progress.js")
    assert core < ui
    assert "assets/stylesheets/progress.css" in NAV


SOTA_DIRECTIONS = ["eviction", "compression", "hybrid-memory", "new-attention", "combination"]
CARD_FIELDS = ["**Paper:**", "**Phase:**", "**Mechanism:**", "**Reported:**", "**Breaks when:**", "**Learn the base idea:**"]


def test_sota_direction_pages_use_the_paper_card_format():
    for name in SOTA_DIRECTIONS:
        text = (DOCS / f"sota/{name}.md").read_text(encoding="utf-8")
        cards = [c for c in re.split(r"^### ", text, flags=re.MULTILINE)[1:]]
        assert len(cards) >= 3, f"{name}: fewer than 3 paper cards"
        for c in cards:
            title = c.splitlines()[0]
            for f in CARD_FIELDS:
                assert f in c, f"{name} / {title}: missing {f}"
            assert re.search(r"\{#[a-z0-9-]+\}", title), f"{name} / {title}: needs an explicit anchor"


def test_hub_can_be_completed_on_its_own_page():
    # The map's "Continue" and K00 tile point at the hub itself; without a checkpoint there,
    # K00 can never be marked done and every other module stays "prerequisites open".
    hub = next(m for m in MODULES if m["kind"] == "hub")
    text = (DOCS / hub["page"]).read_text(encoding="utf-8")
    assert f'data-widget="checkpoint" data-module="{hub["id"]}"' in text
