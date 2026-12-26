"""Spend-tier and geography churn-alert fairness audit with Equal-FPR mitigation."""

from __future__ import annotations

from typing import Any

import numpy as np

from retail_erp_ai.config import CHURN_ALERT_THRESHOLD
from retail_erp_ai.evaluation.benchmark import roc_auc_score


def _verdict(delta_pp: float) -> str:
    if delta_pp <= 5.0:
        return "PASS"
    if delta_pp <= 12.0:
        return "REVIEW_REQUIRED"
    return "FAIL"


def _rates(y_churn: np.ndarray, pred_churn: np.ndarray) -> tuple[float, float]:
    pos = y_churn == 1
    neg = y_churn == 0
    tpr = float(np.mean(pred_churn[pos])) * 100.0 if np.any(pos) else 0.0
    fpr = float(np.mean(pred_churn[neg])) * 100.0 if np.any(neg) else 0.0
    return tpr, fpr


def evaluate_equity(
    y_cal_rep: np.ndarray,
    p_cal_rep: np.ndarray,
    tiers_cal: list[str],
    y_te_rep: np.ndarray,
    p_te_rep: np.ndarray,
    tiers_te: list[str],
    is_intl_te: np.ndarray,
) -> dict[str, Any]:
    # Audit churn alerts (positive event = churn = 1 - repurchase)
    yc_cal = 1 - y_cal_rep
    pc_cal = 1.0 - p_cal_rep
    yc_te = 1 - y_te_rep
    pc_te = 1.0 - p_te_rep

    tc_arr = np.asarray(tiers_cal)
    tt_arr = np.asarray(tiers_te)
    global_pred_cal = (pc_cal >= CHURN_ALERT_THRESHOLD).astype(np.int64)
    _, target_fpr_pct = _rates(yc_cal, global_pred_cal)
    target_fpr = target_fpr_pct / 100.0

    by_tier: list[dict[str, Any]] = []
    raw_fprs, raw_tprs, mit_fprs, mit_tprs = [], [], [], []
    for tier in ("Q1_Micro", "Q2_Small", "Q3_Mid", "Q4_VIP"):
        mc = tc_arr == tier
        mt = tt_arr == tier
        # Calibrate group threshold on cal to hit target FPR on active accounts (yc==0)
        neg_scores = pc_cal[mc & (yc_cal == 0)]
        if len(neg_scores) >= 5:
            thr_eq = float(np.quantile(neg_scores, max(0.0, min(1.0, 1.0 - target_fpr))))
        else:
            thr_eq = CHURN_ALERT_THRESHOLD

        rt, rf = _rates(yc_te[mt], (pc_te[mt] >= CHURN_ALERT_THRESHOLD).astype(np.int64))
        mtpr, mfpr = _rates(yc_te[mt], (pc_te[mt] >= thr_eq).astype(np.int64))
        raw_fprs.append(rf)
        raw_tprs.append(rt)
        mit_fprs.append(mfpr)
        mit_tprs.append(mtpr)
        by_tier.append(
            {
                "tier": tier,
                "test_accounts": int(np.sum(mt)),
                "churn_pct": round(float(yc_te[mt].mean() * 100.0), 2),
                "roc_auc": round(roc_auc_score(yc_te[mt], pc_te[mt]), 4),
                "raw_fpr_pct": round(rf, 2),
                "raw_tpr_pct": round(rt, 2),
                "mit_fpr_pct": round(mfpr, 2),
                "mit_tpr_pct": round(mtpr, 2),
                "equal_fpr_threshold": round(thr_eq, 4),
            }
        )

    raw_dfpr = max(raw_fprs) - min(raw_fprs)
    raw_dtpr = max(raw_tprs) - min(raw_tprs)
    mit_dfpr = max(mit_fprs) - min(mit_fprs)
    mit_dtpr = max(mit_tprs) - min(mit_tprs)

    by_geo: list[dict[str, Any]] = []
    for label, flag in (("United Kingdom", 0), ("International (37)", 1)):
        mg = is_intl_te == flag
        gt, gf = _rates(yc_te[mg], (pc_te[mg] >= CHURN_ALERT_THRESHOLD).astype(np.int64))
        by_geo.append(
            {
                "geography": label,
                "test_accounts": int(np.sum(mg)),
                "churn_pct": round(float(yc_te[mg].mean() * 100.0), 2),
                "roc_auc": round(roc_auc_score(yc_te[mg], pc_te[mg]), 4),
                "fpr_pct": round(gf, 2),
                "tpr_pct": round(gt, 2),
            }
        )

    return {
        "alert_threshold": CHURN_ALERT_THRESHOLD,
        "target_cal_fpr_pct": round(target_fpr_pct, 2),
        "raw_delta_fpr_pp": round(raw_dfpr, 2),
        "raw_delta_tpr_pp": round(raw_dtpr, 2),
        "raw_verdict": _verdict(raw_dfpr),
        "mit_delta_fpr_pp": round(mit_dfpr, 2),
        "mit_delta_tpr_pp": round(mit_dtpr, 2),
        "mit_verdict": _verdict(mit_dfpr),
        "by_spend_tier": by_tier,
        "by_geography": by_geo,
    }
