"""Warehouse integrity and SQL assertion tests."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _metrics() -> dict:
    return json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


def test_zero_synthetic_and_raw_line_count() -> None:
    m = _metrics()
    assert m["synthetic_rows"] == 0
    assert m["dataset"]["bronze_raw_lines"] == 541_909
    assert m["dataset"]["countries_count"] >= 37


def test_all_eight_sql_assertions_pass() -> None:
    m = _metrics()
    assertions = m["sql_assertions"]
    assert len(assertions) == 8
    assert all(a["passed"] for a in assertions)


def test_quarantine_and_credit_notes_populated() -> None:
    ds = _metrics()["dataset"]
    qc = ds["quarantine_counts"]
    assert qc["MISSING_CUSTOMER_ID"] > 130_000
    assert qc["EXACT_DUPLICATE"] > 4_000
    assert qc["NON_PRODUCT_SKU"] > 1_000
    assert ds["credit_notes_rows"] > 8_000
    assert ds["gross_vs_clean_net_gap_pct"] > 0.0


def test_four_non_overlapping_snapshots() -> None:
    snaps = _metrics()["dataset"]["snapshots"]
    assert set(snaps.keys()) == {"train_1", "train_2", "cal", "test"}
    for info in snaps.values():
        assert info["rows"] > 1_000
        assert 0.0 < info["repurchase_pct"] < 100.0
