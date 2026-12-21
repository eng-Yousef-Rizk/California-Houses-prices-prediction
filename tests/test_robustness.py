"""Tests for the robustness stress suite (src/robustness.py)."""
from __future__ import annotations

import json

import config
from src.robustness import run_robustness


def test_robustness_suite_passes_on_production_model():
    report = run_robustness(n_rows=500)
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    assert not failed, f"failed robustness checks: {failed}"
    assert report["passed"] == report["total"] == len(report["checks"]) >= 8
    # report is persisted for the README / review
    saved = json.loads((config.REPORTS_DIR / "robustness.json").read_text(encoding="utf-8"))
    assert saved["model"] == report["model"]
    assert saved["total"] == report["total"]
