"""End-to-end orchestration pipeline for UCI #352 Online Retail ERP platform."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from retail_erp_ai.config import (
    ASSETS_DIR,
    AUTHOR,
    DATASET_DOI,
    DATASET_NAME,
    DOCS_DIR,
    DOSSIER_FILENAME,
    ERP_FEATURES,
    EXAMPLES_DIR,
    LEDGER_FILENAME,
    METRICS_FILENAME,
    PLATFORM_NAME,
    RESULTS_DIR,
    SERVING_MODEL_FILENAME,
    VERSION,
)
from retail_erp_ai.data.ingest import build_warehouse
from retail_erp_ai.evaluation.benchmark import run_benchmark
from retail_erp_ai.evaluation.economics import evaluate_economics
from retail_erp_ai.evaluation.equity import evaluate_equity
from retail_erp_ai.evaluation.explain import explain_model_and_case
from retail_erp_ai.governance.dossier import write_dossier
from retail_erp_ai.governance.ledger import AuditLedger
from retail_erp_ai.reporting.charts import generate_all_charts
from retail_erp_ai.web.studio_builder import build_studio_html


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_pipeline(root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    results_dir = root / RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = root / EXAMPLES_DIR
    examples_dir.mkdir(parents=True, exist_ok=True)

    wh = build_warehouse(root)
    snaps = wh["snapshots"]
    bm_res = run_benchmark(snaps)
    bm = bm_res["metrics"]
    arts = bm_res["artifacts"]

    eco = evaluate_economics(
        y_te=snaps["test"]["y"],
        recency_te=snaps["test"]["X"][:, 0],
        capped_rev_te=snaps["test"]["capped_60d_rev"],
        p_irls_rep=arts["p_irls_te"],
        p_gbt_rep=arts["p_gbt_te"],
        mond_in0=arts["mond_in0_te"],
        mond_in1=arts["mond_in1_te"],
    )

    eq = evaluate_equity(
        y_cal_rep=snaps["cal"]["y"],
        p_cal_rep=arts["p_gbt_cal"],
        tiers_cal=snaps["cal"]["tiers"],
        y_te_rep=snaps["test"]["y"],
        p_te_rep=arts["p_gbt_te"],
        tiers_te=snaps["test"]["tiers"],
        is_intl_te=snaps["test"]["is_intl"],
    )

    ex = explain_model_and_case(
        X_te=snaps["test"]["X"],
        y_te=snaps["test"]["y"],
        tiers_te=snaps["test"]["tiers"],
        countries_te=snaps["test"]["countries"],
        customer_ids_te=snaps["test"]["customer_ids"],
        scaler=arts["scaler"],
        irls=arts["irls"],
        platt_irls=arts["platt_irls"],
        gbt=arts["gbt"],
        platt_gbt=arts["platt_gbt"],
    )

    # Save SHA-256 append-only governance ledger (>= 60 structured events)
    ledger = AuditLedger(results_dir / LEDGER_FILENAME)
    ledger.reset()
    ledger.append("PIPELINE_START", {"platform": PLATFORM_NAME, "version": VERSION, "dataset": DATASET_NAME})
    ledger.append("DATASET_VERIFIED", {"sha256": wh["summary"]["csv_sha256"], "rows": wh["summary"]["bronze_raw_lines"]})
    for a in wh["sql_assertions"]:
        ledger.append("SQL_ASSERTION", a)
    for k, v in wh["summary"]["quarantine_counts"].items():
        ledger.append("ERP_QUARANTINE", {"reason": k, "rows": v})
    for m_name, m_vals in bm["models"].items():
        ledger.append("MODEL_EVAL", {"model": m_name, "roc_auc": m_vals["roc_auc"], "pr_auc": m_vals["pr_auc"], "ece": m_vals["ece"]})
    ledger.append("LEAKAGE_AUDIT", bm["leakage_audit"])
    for p_row in bm["backtest_3period"]["periods"]:
        ledger.append("BACKTEST_PERIOD", p_row)
    ledger.append("CONFORMAL_MARGINAL", bm["conformal"]["marginal"])
    ledger.append("CONFORMAL_MONDRIAN", bm["conformal"]["mondrian"])
    for tier, c_val in bm["conformal"]["by_spend_tier"].items():
        ledger.append("CONFORMAL_TIER", {"tier": tier, **c_val})
    ledger.append("SHIFT_UK_INTL", {"ece_reduction_pct": bm["domain_shift_intl"]["intl_platt_ece_reduction_pct"]})
    for pk, pv in eco["policies"].items():
        ledger.append("ECONOMICS_POLICY", {"policy": pk, "net_profit_gbp": pv["net_profit_gbp"]})
    for t_row in eq["by_spend_tier"]:
        ledger.append("EQUITY_TIER", t_row)
    for g_row in eq["by_geography"]:
        ledger.append("EQUITY_GEO", g_row)
    for pr in ex["permutation_ranking"]:
        ledger.append("PERMUTATION_IMPORTANCE", pr)
    ledger.append("CASE_EXPLANATION", {"account_ref": ex["real_vip_churn_case"]["account_ref"]})
    led_status = ledger.verify()

    elapsed = round(time.perf_counter() - t0, 2)
    metrics: dict[str, Any] = {
        "platform": PLATFORM_NAME,
        "version": VERSION,
        "author": AUTHOR,
        "dataset_name": DATASET_NAME,
        "dataset_doi": DATASET_DOI,
        "synthetic_rows": 0,
        "elapsed_seconds": elapsed,
        "dataset": {
            "dataset_name": DATASET_NAME,
            "dataset_doi": DATASET_DOI,
            **wh["summary"],
        },
        "sql_assertions": wh["sql_assertions"],
        "benchmark": bm,
        "economics": eco,
        "equity": eq,
        "explainability": ex,
        "ledger": led_status,
    }

    # Save charts and Studio HTML
    charts = generate_all_charts(metrics, root / ASSETS_DIR)
    metrics["charts"] = charts

    # Save serving artifact (IRLS + Platt + Mondrian + train medians)
    X_tr = np.vstack([snaps["train_1"]["X"], snaps["train_2"]["X"]])
    serving = {
        "feature_names": list(ERP_FEATURES),
        "train_medians": np.median(X_tr, axis=0).tolist(),
        "scaler": arts["scaler"].to_dict(),
        "irls": arts["irls"].to_dict(),
        "platt_irls": arts["platt_irls"].to_dict(),
        "conformal_mondrian": {
            "alpha": float(arts["conformal_mondrian"].alpha),
            "q0": float(arts["conformal_mondrian"].q0_),
            "q1": float(arts["conformal_mondrian"].q1_),
        },
    }
    (results_dir / SERVING_MODEL_FILENAME).write_text(json.dumps(serving, indent=2), encoding="utf-8")

    # Export anonymized real VIP churn example for CLI/API scoring
    case = ex["real_vip_churn_case"]
    (examples_dir / "sample_vip_account.json").write_text(
        json.dumps({"account_ref": case["account_ref"], "features": case["features"]}, indent=2),
        encoding="utf-8",
    )

    # Save CSV summaries
    _write_csv(
        results_dir / "model_benchmark_summary.csv",
        [{"model": k, **v} for k, v in bm["models"].items()],
    )
    _write_csv(results_dir / "segment_equity_summary.csv", eq["by_spend_tier"])

    # Save dossier, metrics, and offline 7-tab Studio
    write_dossier(metrics, results_dir / DOSSIER_FILENAME)
    (results_dir / METRICS_FILENAME).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    build_studio_html(metrics, root / DOCS_DIR / "index.html")
    return metrics
