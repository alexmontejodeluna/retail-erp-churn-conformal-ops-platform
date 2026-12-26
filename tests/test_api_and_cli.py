"""FastAPI 15-endpoint contract and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from retail_erp_ai.api.app import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_read_endpoints_ok() -> None:
    paths = [
        "/health",
        "/dataset/summary",
        "/dataset/assertions",
        "/erp/quarantine",
        "/models/benchmark",
        "/models/backtest",
        "/models/leakage-audit",
        "/models/shift-intl",
        "/conformal/summary",
        "/economics/policies",
        "/equity/segments",
        "/explain/global",
        "/explain/case",
        "/ledger/verify",
    ]
    for p in paths:
        r = client.get(p)
        assert r.status_code == 200, f"{p} returned {r.status_code}"
    assert client.get("/ledger/verify").json()["valid"] is True


def test_predict_real_vip_sample() -> None:
    sample = json.loads((ROOT / "examples" / "sample_vip_account.json").read_text(encoding="utf-8"))
    r = client.post("/predict/repurchase", json=sample)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["repurchase_prob_60d"] <= 1.0
    assert abs((body["repurchase_prob_60d"] + body["churn_prob_60d"]) - 1.0) <= 0.002


def test_predict_rejects_empty_features() -> None:
    r = client.post("/predict/repurchase", json={"account_ref": "X", "features": {}})
    assert r.status_code == 422
