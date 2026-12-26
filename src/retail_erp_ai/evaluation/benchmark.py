"""Binary metrics, 7-model benchmark, 3-period backtest, conformal & UK->Intl shift."""

from __future__ import annotations

from typing import Any

import numpy as np

from retail_erp_ai.config import (
    CHURN_ALERT_THRESHOLD,
    CLASSIC_RFM_FEATURES,
    CONFORMAL_ALPHA,
    ERP_FEATURES,
)
from retail_erp_ai.models.calibration import (
    IsotonicPAVACalibrator,
    PlattCalibrator,
    expected_calibration_error,
    reliability_bins,
)
from retail_erp_ai.models.conformal import SplitConformalClassifier
from retail_erp_ai.models.gbt import FastBinnedGBTClassifier
from retail_erp_ai.models.logistic import IRLSLogisticRegression
from retail_erp_ai.models.preprocessing import SignedLogRobustScaler


def roc_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    pos = y == 1
    neg = y == 0
    n1 = int(np.sum(pos))
    n0 = int(np.sum(neg))
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    # average ties
    sp = p[order]
    i = 0
    n = len(sp)
    while i < n:
        j = i + 1
        while j < n and sp[j] == sp[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    u = float(np.sum(ranks[pos])) - n1 * (n1 + 1) * 0.5
    return float(u / (n1 * n0))


def pr_auc_score(y: np.ndarray, p: np.ndarray) -> float:
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tps = np.cumsum(ys == 1)
    fps = np.cumsum(ys == 0)
    prec = tps / np.maximum(1, tps + fps)
    rec = tps / n_pos
    # Average precision (step integral)
    prev_rec = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - prev_rec) * prec))


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = CHURN_ALERT_THRESHOLD) -> dict[str, Any]:
    pc = np.clip(p, 0.0, 1.0)
    pred = (pc >= thr).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    prec = tp / max(1, tp + fp)
    f1 = 2.0 * prec * tpr / max(1e-12, prec + tpr)
    return {
        "roc_auc": round(roc_auc_score(y, pc), 4),
        "pr_auc": round(pr_auc_score(y, pc), 4),
        "brier": round(float(np.mean((pc - y) ** 2)), 4),
        "ece": round(expected_calibration_error(y, pc), 4),
        "tpr": round(float(tpr), 4),
        "fpr": round(float(fpr), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _stack(snaps: dict[str, dict[str, Any]], names: list[str], key: str = "X") -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([snaps[n][key] for n in names])
    y = np.concatenate([snaps[n]["y"] for n in names])
    return X, y


def run_benchmark(snaps: dict[str, dict[str, Any]]) -> dict[str, Any]:
    X_tr, y_tr = _stack(snaps, ["train_1", "train_2"], "X")
    X_cal, y_cal = snaps["cal"]["X"], snaps["cal"]["y"]
    X_te, y_te = snaps["test"]["X"], snaps["test"]["y"]

    # 1. Recency-only baseline (recency_days col 0)
    sc_rec = SignedLogRobustScaler().fit(X_tr[:, [0]])
    m_rec = IRLSLogisticRegression(l2=5.0).fit(sc_rec.transform(X_tr[:, [0]]), y_tr)
    p_rec_te = m_rec.predict_proba(sc_rec.transform(X_te[:, [0]]))

    # 2. Classic 3-feature RFM (recency, invoice_count, monetary_net_gbp)
    rfm_idx = [ERP_FEATURES.index(c) for c in CLASSIC_RFM_FEATURES]
    sc_rfm = SignedLogRobustScaler().fit(X_tr[:, rfm_idx])
    m_rfm = IRLSLogisticRegression(l2=8.0).fit(sc_rfm.transform(X_tr[:, rfm_idx]), y_tr)
    platt_rfm = PlattCalibrator().fit(m_rfm.predict_proba(sc_rfm.transform(X_cal[:, rfm_idx])), y_cal)
    p_rfm_te = platt_rfm.predict_proba(m_rfm.predict_proba(sc_rfm.transform(X_te[:, rfm_idx])))

    # 3. Full-table RFM leakage trap (anti-pattern: uses future orders inside features!)
    Xl_tr, _ = _stack(snaps, ["train_1", "train_2"], "X_leak")
    Xl_cal, _ = snaps["cal"]["X_leak"], y_cal
    Xl_te, _ = snaps["test"]["X_leak"], y_te
    sc_lk = SignedLogRobustScaler().fit(Xl_tr)
    m_lk = IRLSLogisticRegression(l2=8.0).fit(sc_lk.transform(Xl_tr), y_tr)
    platt_lk = PlattCalibrator().fit(m_lk.predict_proba(sc_lk.transform(Xl_cal)), y_cal)
    p_lk_te = platt_lk.predict_proba(m_lk.predict_proba(sc_lk.transform(Xl_te)))

    # 4. Causal 18-feature ERP IRLS L2 + Platt
    sc_all = SignedLogRobustScaler().fit(X_tr)
    Z_tr = sc_all.transform(X_tr)
    Z_cal = sc_all.transform(X_cal)
    Z_te = sc_all.transform(X_te)
    irls = IRLSLogisticRegression(l2=10.0).fit(Z_tr, y_tr)
    p_irls_cal_raw = irls.predict_proba(Z_cal)
    p_irls_te_raw = irls.predict_proba(Z_te)
    platt_irls = PlattCalibrator().fit(p_irls_cal_raw, y_cal)
    p_irls_cal = platt_irls.predict_proba(p_irls_cal_raw)
    p_irls_te = platt_irls.predict_proba(p_irls_te_raw)

    # 5. Causal 18-feature ERP Fast Binned GBT (raw / Platt / PAVA)
    gbt = FastBinnedGBTClassifier(n_estimators=60, max_depth=3, learning_rate=0.07, min_leaf=25, n_bins=32).fit(X_tr, y_tr)
    p_gbt_cal_raw = gbt.predict_proba(X_cal)
    p_gbt_te_raw = gbt.predict_proba(X_te)
    platt_gbt = PlattCalibrator().fit(p_gbt_cal_raw, y_cal)
    pava_gbt = IsotonicPAVACalibrator().fit(p_gbt_cal_raw, y_cal)
    p_gbt_cal = platt_gbt.predict_proba(p_gbt_cal_raw)
    p_gbt_te = platt_gbt.predict_proba(p_gbt_te_raw)
    p_gbt_pava_te = pava_gbt.predict_proba(p_gbt_te_raw)

    # 6. Marginal vs Mondrian Split Conformal (alpha=0.10, target 90%) on GBT+Platt
    cf_marg = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=False).fit(p_gbt_cal, y_cal)
    cf_mond = SplitConformalClassifier(alpha=CONFORMAL_ALPHA, mondrian=True).fit(p_gbt_cal, y_cal)
    in0_m, in1_m = cf_mond.predict_sets(p_gbt_te)

    tiers_te = np.asarray(snaps["test"]["tiers"])
    by_tier_cf: dict[str, Any] = {}
    for tier in ("Q1_Micro", "Q2_Small", "Q3_Mid", "Q4_VIP"):
        mask = tiers_te == tier
        by_tier_cf[tier] = cf_mond.evaluate(p_gbt_te[mask], y_te[mask]) if np.any(mask) else {}

    # 7. 3-period expanding-window temporal backtest
    bt_specs = [
        ("P1_JunJul", ["train_1"], "train_2"),
        ("P2_AugSep", ["train_1", "train_2"], "cal"),
        ("P3_OctNov_Q4", ["train_1", "train_2", "cal"], "test"),
    ]
    bt_rows: list[dict[str, Any]] = []
    for label, tr_names, te_name in bt_specs:
        Xb_tr, yb_tr = _stack(snaps, tr_names, "X")
        Xb_te, yb_te = snaps[te_name]["X"], snaps[te_name]["y"]
        sc_b = SignedLogRobustScaler().fit(Xb_tr)
        m_i = IRLSLogisticRegression(l2=10.0).fit(sc_b.transform(Xb_tr), yb_tr)
        pi = m_i.predict_proba(sc_b.transform(Xb_te))
        m_g = FastBinnedGBTClassifier(n_estimators=55, max_depth=3, learning_rate=0.07, min_leaf=25, n_bins=32).fit(Xb_tr, yb_tr)
        pg = m_g.predict_proba(Xb_te)
        bt_rows.append(
            {
                "period": label,
                "train_rows": int(len(yb_tr)),
                "test_rows": int(len(yb_te)),
                "test_repurchase_pct": round(float(yb_te.mean() * 100.0), 2),
                "irls_roc": round(roc_auc_score(yb_te, pi), 4),
                "irls_pr": round(pr_auc_score(yb_te, pi), 4),
                "gbt_roc": round(roc_auc_score(yb_te, pg), 4),
                "gbt_pr": round(pr_auc_score(yb_te, pg), 4),
            }
        )

    # 8. Cross-border domain shift: United Kingdom (domestic) -> International Export (37 countries)
    uk_tr_mask = np.concatenate([snaps["train_1"]["is_intl"] == 0, snaps["train_2"]["is_intl"] == 0])
    uk_cal_mask = snaps["cal"]["is_intl"] == 0
    intl_cal_mask = snaps["cal"]["is_intl"] == 1
    uk_te_mask = snaps["test"]["is_intl"] == 0
    intl_te_mask = snaps["test"]["is_intl"] == 1

    # Drop is_international column (last col) so model learns pure purchasing behavior
    X_uk_tr = X_tr[uk_tr_mask, :-1]
    y_uk_tr = y_tr[uk_tr_mask]
    gbt_uk = FastBinnedGBTClassifier(n_estimators=55, max_depth=3, learning_rate=0.07, min_leaf=25, n_bins=32).fit(X_uk_tr, y_uk_tr)
    platt_uk = PlattCalibrator().fit(gbt_uk.predict_proba(X_cal[uk_cal_mask, :-1]), y_cal[uk_cal_mask])

    p_uk_te = platt_uk.predict_proba(gbt_uk.predict_proba(X_te[uk_te_mask, :-1]))
    p_intl_cal_raw = gbt_uk.predict_proba(X_cal[intl_cal_mask, :-1])
    p_intl_te_raw = platt_uk.predict_proba(gbt_uk.predict_proba(X_te[intl_te_mask, :-1]))
    platt_intl = PlattCalibrator().fit(p_intl_cal_raw, y_cal[intl_cal_mask])
    p_intl_te_platt = platt_intl.predict_proba(gbt_uk.predict_proba(X_te[intl_te_mask, :-1]))

    m_uk = binary_metrics(y_te[uk_te_mask], p_uk_te)
    m_intl_raw = binary_metrics(y_te[intl_te_mask], p_intl_te_raw)
    m_intl_platt = binary_metrics(y_te[intl_te_mask], p_intl_te_platt)
    ece_chg = (m_intl_raw["ece"] - m_intl_platt["ece"]) / max(1e-6, m_intl_raw["ece"]) * 100.0

    models_out = {
        "recency_only_baseline": binary_metrics(y_te, p_rec_te),
        "classic_rfm_3feat_irls": binary_metrics(y_te, p_rfm_te),
        "causal_erp_18feat_irls": binary_metrics(y_te, p_irls_te),
        "causal_erp_18feat_gbt_raw": binary_metrics(y_te, p_gbt_te_raw),
        "causal_erp_18feat_gbt_platt": binary_metrics(y_te, p_gbt_te),
        "causal_erp_18feat_gbt_pava": binary_metrics(y_te, p_gbt_pava_te),
        "full_table_rfm_leak_trap": binary_metrics(y_te, p_lk_te),
    }

    leak_gap_roc = round(models_out["full_table_rfm_leak_trap"]["roc_auc"] - models_out["classic_rfm_3feat_irls"]["roc_auc"], 4)
    leak_gap_pr = round(models_out["full_table_rfm_leak_trap"]["pr_auc"] - models_out["classic_rfm_3feat_irls"]["pr_auc"], 4)

    return {
        "metrics": {
            "models": models_out,
            "leakage_audit": {
                "clean_rfm_roc": models_out["classic_rfm_3feat_irls"]["roc_auc"],
                "clean_rfm_pr": models_out["classic_rfm_3feat_irls"]["pr_auc"],
                "leaky_rfm_roc": models_out["full_table_rfm_leak_trap"]["roc_auc"],
                "leaky_rfm_pr": models_out["full_table_rfm_leak_trap"]["pr_auc"],
                "roc_mirage_delta": leak_gap_roc,
                "pr_mirage_delta": leak_gap_pr,
            },
            "backtest_3period": {
                "periods": bt_rows,
                "irls_roc_mean": round(float(np.mean([r["irls_roc"] for r in bt_rows])), 4),
                "irls_roc_std": round(float(np.std([r["irls_roc"] for r in bt_rows])), 4),
                "gbt_roc_mean": round(float(np.mean([r["gbt_roc"] for r in bt_rows])), 4),
                "gbt_roc_std": round(float(np.std([r["gbt_roc"] for r in bt_rows])), 4),
                "irls_pr_mean": round(float(np.mean([r["irls_pr"] for r in bt_rows])), 4),
                "gbt_pr_mean": round(float(np.mean([r["gbt_pr"] for r in bt_rows])), 4),
            },
            "calibration_curves": {
                "raw": reliability_bins(y_te, p_gbt_te_raw),
                "platt": reliability_bins(y_te, p_gbt_te),
                "pava": reliability_bins(y_te, p_gbt_pava_te),
            },
            "conformal": {
                "marginal": cf_marg.evaluate(p_gbt_te, y_te),
                "mondrian": cf_mond.evaluate(p_gbt_te, y_te),
                "by_spend_tier": by_tier_cf,
            },
            "domain_shift_intl": {
                "uk_test_rows": int(np.sum(uk_te_mask)),
                "intl_cal_rows": int(np.sum(intl_cal_mask)),
                "intl_test_rows": int(np.sum(intl_te_mask)),
                "uk_repurchase_pct": round(float(y_te[uk_te_mask].mean() * 100.0), 2),
                "intl_repurchase_pct": round(float(y_te[intl_te_mask].mean() * 100.0), 2),
                "uk_in_domain": m_uk,
                "intl_raw": m_intl_raw,
                "intl_platt": m_intl_platt,
                "intl_platt_ece_reduction_pct": round(float(ece_chg), 1),
            },
        },
        "artifacts": {
            "scaler": sc_all,
            "irls": irls,
            "platt_irls": platt_irls,
            "gbt": gbt,
            "platt_gbt": platt_gbt,
            "conformal_mondrian": cf_mond,
            "p_irls_cal": p_irls_cal,
            "p_irls_te": p_irls_te,
            "p_gbt_cal": p_gbt_cal,
            "p_gbt_te": p_gbt_te,
            "mond_in0_te": in0_m,
            "mond_in1_te": in1_m,
        },
    }
