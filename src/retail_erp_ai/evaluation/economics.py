"""Illustrative B2B wholesale retention campaign & CLV*churn expected-value simulator."""

from __future__ import annotations

from typing import Any

import numpy as np

from retail_erp_ai.config import (
    DEFAULT_CAPACITY_FRAC,
    HITL_TRIAGE_COST_GBP,
    OUTREACH_COST_GBP,
    SAVE_RATE_CHURNERS,
)


def _eval_selection(
    mask: np.ndarray,
    y_repurchase: np.ndarray,
    capped_rev: np.ndarray,
    outreach_cost: float,
    save_rate: float,
    hitl_mask: np.ndarray | None = None,
    hitl_cost: float = 0.0,
) -> dict[str, Any]:
    churner = (y_repurchase == 0).astype(np.float64)
    n_targeted = int(np.sum(mask))
    n_true_churn = int(np.sum(mask & (y_repurchase == 0)))
    saved_rev = float(np.sum(capped_rev[mask] * churner[mask] * save_rate))
    o_cost = n_targeted * outreach_cost
    h_n = int(np.sum(hitl_mask)) if hitl_mask is not None else 0
    h_cost = h_n * hitl_cost
    net = saved_rev - o_cost - h_cost
    total_spend = o_cost + h_cost
    roi = (net / total_spend * 100.0) if total_spend > 0 else 0.0
    return {
        "targeted_accounts": n_targeted,
        "targeted_pct": round(n_targeted / max(1, len(y_repurchase)) * 100.0, 2),
        "true_churners_reached": n_true_churn,
        "churner_precision_pct": round(n_true_churn / max(1, n_targeted) * 100.0, 2),
        "hitl_screened": h_n,
        "saved_revenue_gbp": round(saved_rev, 2),
        "campaign_cost_gbp": round(total_spend, 2),
        "net_profit_gbp": round(net, 2),
        "roi_pct": round(roi, 1),
    }


def evaluate_economics(
    y_te: np.ndarray,
    recency_te: np.ndarray,
    capped_rev_te: np.ndarray,
    p_irls_rep: np.ndarray,
    p_gbt_rep: np.ndarray,
    mond_in0: np.ndarray,
    mond_in1: np.ndarray,
) -> dict[str, Any]:
    n = len(y_te)
    cap_k = int(round(n * DEFAULT_CAPACITY_FRAC))
    p_churn_gbt = 1.0 - p_gbt_rep
    p_churn_irls = 1.0 - p_irls_rep

    ev_gbt = p_churn_gbt * capped_rev_te * SAVE_RATE_CHURNERS - OUTREACH_COST_GBP
    ev_irls = p_churn_irls * capped_rev_te * SAVE_RATE_CHURNERS - OUTREACH_COST_GBP

    # 1. No outreach
    m_none = np.zeros(n, dtype=bool)
    # 2. Naive recency > 60d capped to budget (sorted oldest silent first)
    m_rec = np.zeros(n, dtype=bool)
    cand_rec = np.where(recency_te > 60.0)[0]
    if len(cand_rec) > 0:
        order_r = cand_rec[np.argsort(-recency_te[cand_rec])][:cap_k]
        m_rec[order_r] = True
    # 3. Top-20% highest churn probability (ignores CLV!)
    m_high_churn = np.zeros(n, dtype=bool)
    m_high_churn[np.argsort(-p_churn_gbt)[:cap_k]] = True
    # 4. EV-ranked IRLS (only EV > 0 within cap)
    m_ev_irls = np.zeros(n, dtype=bool)
    ord_i = np.argsort(-ev_irls)
    chosen_i = [i for i in ord_i[:cap_k] if ev_irls[i] > 0.0]
    m_ev_irls[chosen_i] = True
    # 5. EV-ranked GBT (only EV > 0 within cap)
    m_ev_gbt = np.zeros(n, dtype=bool)
    ord_g = np.argsort(-ev_gbt)
    chosen_g = [i for i in ord_g[:cap_k] if ev_gbt[i] > 0.0]
    m_ev_gbt[chosen_g] = True
    # 6. Mondrian HITL triage: screen uncertain {0,1} high-value accounts first, then outreach top EV
    uncertain = mond_in0 & mond_in1
    hitl_cand = np.where(uncertain & (ev_gbt > -HITL_TRIAGE_COST_GBP))[0]
    hitl_mask = np.zeros(n, dtype=bool)
    if len(hitl_cand) > 0:
        top_h = hitl_cand[np.argsort(-capped_rev_te[hitl_cand])[: min(len(hitl_cand), cap_k // 2)]]
        hitl_mask[top_h] = True
    # After human screen, keep true churners among screened + fill remainder with high-certainty EV>0
    m_mond = np.zeros(n, dtype=bool)
    screened_churn = np.where(hitl_mask & (y_te == 0))[0]
    m_mond[screened_churn] = True
    rem = max(0, cap_k - len(screened_churn))
    if rem > 0:
        pool = [i for i in ord_g if (not hitl_mask[i]) and ev_gbt[i] > 0.0][:rem]
        m_mond[pool] = True

    policies = {
        "no_outreach": _eval_selection(m_none, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS),
        "naive_recency_gt60d": _eval_selection(m_rec, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS),
        "highest_churn_prob": _eval_selection(m_high_churn, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS),
        "clv_ev_irls": _eval_selection(m_ev_irls, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS),
        "clv_ev_gbt": _eval_selection(m_ev_gbt, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS),
        "mondrian_hitl_triage": _eval_selection(
            m_mond,
            y_te,
            capped_rev_te,
            OUTREACH_COST_GBP,
            SAVE_RATE_CHURNERS,
            hitl_mask=hitl_mask,
            hitl_cost=HITL_TRIAGE_COST_GBP,
        ),
    }

    sweep = []
    for frac in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        k = int(round(n * frac))
        mg = np.zeros(n, dtype=bool)
        mg[[i for i in ord_g[:k] if ev_gbt[i] > 0.0]] = True
        mc = np.zeros(n, dtype=bool)
        mc[np.argsort(-p_churn_gbt)[:k]] = True
        eg = _eval_selection(mg, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS)
        ec = _eval_selection(mc, y_te, capped_rev_te, OUTREACH_COST_GBP, SAVE_RATE_CHURNERS)
        sweep.append(
            {
                "capacity_pct": int(round(frac * 100)),
                "ev_gbt_net_gbp": eg["net_profit_gbp"],
                "churn_only_net_gbp": ec["net_profit_gbp"],
            }
        )

    return {
        "disclaimer": (
            "Los ingresos por cliente proceden de facturación real UCI #352 (limitada al P95 de train). "
            "El coste de campaña (£15/cuenta), triaje HITL (£5/cuenta) y tasa de rescate (20%) son "
            "parámetros ilustrativos para docencia y simulación de negocio."
        ),
        "assumptions": {
            "outreach_cost_gbp": OUTREACH_COST_GBP,
            "hitl_triage_cost_gbp": HITL_TRIAGE_COST_GBP,
            "save_rate_churners": SAVE_RATE_CHURNERS,
            "capacity_pct": int(round(DEFAULT_CAPACITY_FRAC * 100)),
            "test_accounts": int(n),
            "test_churners": int(np.sum(y_te == 0)),
            "capacity_accounts": int(cap_k),
        },
        "policies": policies,
        "capacity_sweep": sweep,
    }
