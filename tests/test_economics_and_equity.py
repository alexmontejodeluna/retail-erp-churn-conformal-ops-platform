"""Retention campaign economics, conformal & segment equity tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_ev_policy_beats_naive_churn_and_recency() -> None:
    pol = _metrics()["economics"]["policies"]
    assert pol["clv_ev_gbt"]["net_profit_gbp"] > pol["naive_recency_gt60d"]["net_profit_gbp"]
    assert pol["clv_ev_gbt"]["net_profit_gbp"] > pol["highest_churn_prob"]["net_profit_gbp"]
    assert len(_metrics()["economics"]["capacity_sweep"]) >= 6


def test_mondrian_class_conditional_coverage() -> None:
    cf = _metrics()["benchmark"]["conformal"]["mondrian"]
    assert cf["coverage_y0"] >= 0.85
    assert cf["coverage_y1"] >= 0.85


def test_equity_tiers_and_geographies_present() -> None:
    eq = _metrics()["equity"]
    assert len(eq["by_spend_tier"]) == 4
    assert len(eq["by_geography"]) == 2
    assert eq["mit_delta_fpr_pp"] <= eq["raw_delta_fpr_pp"] + 1e-6
