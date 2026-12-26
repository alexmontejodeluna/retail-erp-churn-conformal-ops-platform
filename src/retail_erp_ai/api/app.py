"""FastAPI service exposing 15 endpoints for ERP repurchase, conformal & governance."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retail_erp_ai.config import (
    CHURN_ALERT_THRESHOLD,
    LEDGER_FILENAME,
    METRICS_FILENAME,
    RESULTS_DIR,
    SERVING_MODEL_FILENAME,
)
from retail_erp_ai.governance.ledger import AuditLedger

app = FastAPI(title="Retail ERP Churn Conformal Ops API", version="1.0.0")
_BASE = Path(__file__).resolve().parents[3]


def _load(name: str) -> dict[str, Any]:
    p = _BASE / RESULTS_DIR / name
    if not p.exists():
        raise HTTPException(status_code=503, detail=f"Missing artifact: {name}. Run 'retail-ai run' first.")
    return json.loads(p.read_text(encoding="utf-8"))


class ScoreAccountRequest(BaseModel):
    account_ref: str = Field("DEMO-ACCT")
    features: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0", "author": "Alejandro Montejo de Luna"}


@app.get("/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["dataset"]


@app.get("/dataset/assertions")
def dataset_assertions() -> list[dict[str, Any]]:
    return _load(METRICS_FILENAME)["sql_assertions"]


@app.get("/erp/quarantine")
def erp_quarantine() -> dict[str, Any]:
    ds = _load(METRICS_FILENAME)["dataset"]
    return {
        "quarantine_counts": ds["quarantine_counts"],
        "quarantine_abs_gbp": ds["quarantine_abs_gbp"],
        "credit_notes_rows": ds["credit_notes_rows"],
        "credit_notes_gbp": ds["credit_notes_gbp"],
        "gross_vs_clean_net_gap_pct": ds["gross_vs_clean_net_gap_pct"],
    }


@app.get("/models/benchmark")
def models_benchmark() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["models"]


@app.get("/models/backtest")
def models_backtest() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["backtest_3period"]


@app.get("/models/leakage-audit")
def models_leakage_audit() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["leakage_audit"]


@app.get("/models/shift-intl")
def models_shift_intl() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["domain_shift_intl"]


@app.get("/conformal/summary")
def conformal_summary() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["benchmark"]["conformal"]


@app.get("/economics/policies")
def economics_policies() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["economics"]


@app.get("/equity/segments")
def equity_segments() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["equity"]


@app.get("/explain/global")
def explain_global() -> dict[str, Any]:
    ex = _load(METRICS_FILENAME)["explainability"]
    return {"permutation_top12": ex["permutation_top12"], "baseline_roc_auc": ex["baseline_roc_auc"]}


@app.get("/explain/case")
def explain_case() -> dict[str, Any]:
    return _load(METRICS_FILENAME)["explainability"]["real_vip_churn_case"]


@app.get("/ledger/verify")
def ledger_verify() -> dict[str, Any]:
    p = _BASE / RESULTS_DIR / LEDGER_FILENAME
    if not p.exists():
        raise HTTPException(status_code=503, detail="Audit ledger missing.")
    return AuditLedger(p).verify()


@app.post("/predict/repurchase")
def predict_repurchase(req: ScoreAccountRequest) -> dict[str, Any]:
    if not req.features:
        raise HTTPException(status_code=422, detail="features dict cannot be empty")
    art = _load(SERVING_MODEL_FILENAME)
    names = art["feature_names"]
    meds = art["train_medians"]
    x = np.asarray([float(req.features.get(n, meds[i])) for i, n in enumerate(names)], dtype=np.float64)
    slog = np.sign(x) * np.log1p(np.abs(x))
    z = np.clip(
        (slog - np.asarray(art["scaler"]["median"])) / np.asarray(art["scaler"]["scale"]),
        -float(art["scaler"]["clip"]),
        float(art["scaler"]["clip"]),
    )
    raw_logit = float(art["irls"]["intercept"] + z @ np.asarray(art["irls"]["coef"]))
    raw_p = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, raw_logit))))
    pc = max(1e-6, min(1.0 - 1e-6, raw_p))
    pl_logit = float(art["platt_irls"]["a"]) * math.log(pc / (1.0 - pc)) + float(art["platt_irls"]["b"])
    p_rep = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, pl_logit))))
    p_churn = 1.0 - p_rep
    q0 = float(art["conformal_mondrian"]["q0"])
    q1 = float(art["conformal_mondrian"]["q1"])
    in0 = p_rep <= q0
    in1 = (1.0 - p_rep) <= q1
    pred_set = [lbl for lbl, ok in ((0, in0), (1, in1)) if ok]
    return {
        "account_ref": req.account_ref,
        "repurchase_prob_60d": round(p_rep, 4),
        "churn_prob_60d": round(p_churn, 4),
        "alert_churn": p_churn >= CHURN_ALERT_THRESHOLD,
        "mondrian_prediction_set": pred_set,
        "requires_hitl_review": in0 and in1,
    }
