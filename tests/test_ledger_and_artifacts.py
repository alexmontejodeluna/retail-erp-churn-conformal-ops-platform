"""SHA-256 ledger, 3 charts, dossier, and 7-tab Studio tests."""

from __future__ import annotations

import json
from pathlib import Path

from retail_erp_ai.governance.ledger import AuditLedger

ROOT = Path(__file__).resolve().parents[1]


def test_ledger_valid_and_rich() -> None:
    led = AuditLedger(ROOT / "results" / "audit_ledger.sqlite").verify()
    assert led["valid"] is True
    assert led["rows"] >= 60


def test_three_charts_and_dossier_exist() -> None:
    m = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert len(m["charts"]) == 3
    for ch in m["charts"]:
        assert (ROOT / "assets" / ch).exists()
        assert (ROOT / "assets" / ch).stat().st_size > 20_000
    assert (ROOT / "results" / "erp_governance_dossier.md").exists()


def test_studio_has_seven_tabs() -> None:
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert html.count('data-tab="') == 7
    assert "Alejandro Montejo de Luna" in html
