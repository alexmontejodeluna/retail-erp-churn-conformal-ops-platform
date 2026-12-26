"""Benchmark, RFM leakage mirage, backtest & UK->International shift tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_full_table_rfm_leakage_exceeds_clean_rfm() -> None:
    lk = _metrics()["benchmark"]["leakage_audit"]
    assert lk["leaky_rfm_roc"] > lk["clean_rfm_roc"]
    assert lk["roc_mirage_delta"] > 0.0


def test_causal_erp_models_beat_recency_baseline() -> None:
    models = _metrics()["benchmark"]["models"]
    rec = models["recency_only_baseline"]["roc_auc"]
    assert models["causal_erp_18feat_irls"]["roc_auc"] > rec
    assert models["causal_erp_18feat_gbt_platt"]["roc_auc"] > rec
    assert models["causal_erp_18feat_gbt_platt"]["ece"] < 0.08


def test_backtest_and_cross_border_shift_populated() -> None:
    bm = _metrics()["benchmark"]
    assert len(bm["backtest_3period"]["periods"]) == 3
    sh = bm["domain_shift_intl"]
    assert sh["intl_cal_rows"] >= 100
    assert sh["intl_test_rows"] >= 100
    assert sh["intl_platt"]["roc_auc"] > 0.60
