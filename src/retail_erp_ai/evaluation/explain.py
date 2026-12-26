"""Permutation importance (18 ERP features) and exact IRLS log-odds case explanation."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from retail_erp_ai.config import ERP_FEATURES, SEED
from retail_erp_ai.evaluation.benchmark import roc_auc_score
from retail_erp_ai.models.calibration import PlattCalibrator
from retail_erp_ai.models.gbt import FastBinnedGBTClassifier
from retail_erp_ai.models.logistic import IRLSLogisticRegression
from retail_erp_ai.models.preprocessing import SignedLogRobustScaler


def explain_model_and_case(
    X_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: list[str],
    countries_te: list[str],
    customer_ids_te: list[str],
    scaler: SignedLogRobustScaler,
    irls: IRLSLogisticRegression,
    platt_irls: PlattCalibrator,
    gbt: FastBinnedGBTClassifier,
    platt_gbt: PlattCalibrator,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    p_base = platt_gbt.predict_proba(gbt.predict_proba(X_te))
    base_roc = roc_auc_score(y_te, p_base)

    perm_rows: list[dict[str, Any]] = []
    for j, name in enumerate(ERP_FEATURES):
        drops = []
        for _ in range(5):
            Xp = X_te.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pp = platt_gbt.predict_proba(gbt.predict_proba(Xp))
            drops.append(base_roc - roc_auc_score(y_te, pp))
        perm_rows.append({"feature": name, "roc_auc_drop": round(float(np.mean(drops)), 5)})
    perm_rows.sort(key=lambda r: r["roc_auc_drop"], reverse=True)

    # Select a real at-risk VIP (Q4_VIP) account that actually churned (y_repurchase == 0)
    p_irls_te = platt_irls.predict_proba(irls.predict_proba(scaler.transform(X_te)))
    candidates = [
        i
        for i in range(len(y_te))
        if tiers_te[i] == "Q4_VIP" and y_te[i] == 0 and 0.15 <= p_irls_te[i] <= 0.65
    ]
    if not candidates:
        candidates = [i for i in range(len(y_te)) if tiers_te[i] == "Q4_VIP" and y_te[i] == 0]
    idx = int(candidates[0])

    z_row = scaler.transform(X_te[idx : idx + 1])[0]
    contribs = irls.explain_row(z_row)
    wf = [
        {
            "feature": ERP_FEATURES[j],
            "raw_value": round(float(X_te[idx, j]), 2),
            "log_odds": round(float(contribs[j]), 4),
        }
        for j in range(len(ERP_FEATURES))
    ]
    wf.sort(key=lambda r: abs(r["log_odds"]), reverse=True)

    anon_id = "ACCT-" + hashlib.sha256(customer_ids_te[idx].encode("utf-8")).hexdigest()[:8].upper()
    case = {
        "account_ref": anon_id,
        "test_row_index": idx,
        "spend_tier": tiers_te[idx],
        "country": countries_te[idx],
        "actual_repurchase_60d": int(y_te[idx]),
        "gbt_platt_repurchase_prob": round(float(p_base[idx]), 4),
        "gbt_platt_churn_prob": round(float(1.0 - p_base[idx]), 4),
        "irls_repurchase_prob": round(float(p_irls_te[idx]), 4),
        "irls_intercept": round(float(irls.intercept_), 4),
        "waterfall_top10": wf[:10],
        "features": {ERP_FEATURES[j]: round(float(X_te[idx, j]), 4) for j in range(len(ERP_FEATURES))},
    }

    return {
        "sample_size": int(len(y_te)),
        "baseline_roc_auc": round(float(base_roc), 4),
        "gbt_used_features_count": len(gbt.used_features_),
        "permutation_ranking": perm_rows,
        "permutation_top12": perm_rows[:12],
        "real_vip_churn_case": case,
    }
