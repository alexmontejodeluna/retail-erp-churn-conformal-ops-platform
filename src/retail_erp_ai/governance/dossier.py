"""Generate Spanish ERP & AI governance dossier markdown."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_dossier(metrics: dict[str, Any], out_path: Path) -> None:
    ds = metrics["dataset"]
    bm = metrics["benchmark"]
    m = bm["models"]
    lk = bm["leakage_audit"]
    cf = bm["conformal"]
    sh = bm["domain_shift_intl"]
    ec = metrics["economics"]
    eq = metrics["equity"]
    led = metrics["ledger"]

    lines = [
        "# Dossier de Gobernanza Analítica ERP y Retención B2B",
        "",
        f"- **Plataforma:** `{metrics['platform']}` v{metrics['version']}",
        f"- **Autor:** {metrics['author']}",
        f"- **Dataset real:** {ds['dataset_name']} (`DOI: {ds['dataset_doi']}`, **{ds['bronze_raw_lines']:,}** líneas reales, **0 filas sintéticas**)",
        f"- **SHA-256 verificado:** `{ds['csv_sha256']}`",
        f"- **Ledger criptográfico:** `{led['rows']}` eventos SHA-256 (`valid={led['valid']}`)",
        "",
        "## 1. Auditoría de calidad ERP (Medallion SQLite)",
        "",
        f"- Rango temporal: `{ds['min_date']}` → `{ds['max_date']}` (`{ds['countries_count']}` países).",
        f"- Líneas en cuarentena explícita: **`{ds['quarantine_total_rows']:,}`** (`MISSING_CUSTOMER_ID`: `{ds['quarantine_counts'].get('MISSING_CUSTOMER_ID', 0):,}`, `EXACT_DUPLICATE`: `{ds['quarantine_counts'].get('EXACT_DUPLICATE', 0):,}`, `NON_PRODUCT_SKU`: `{ds['quarantine_counts'].get('NON_PRODUCT_SKU', 0):,}`, `NON_POSITIVE_PRICE_OR_ADJ`: `{ds['quarantine_counts'].get('NON_POSITIVE_PRICE_OR_ADJ', 0):,}`).",
        f"- Notas de crédito `'C'` aisladas: **`{ds['credit_notes_rows']:,}`** líneas (`£{ds['credit_notes_gbp']:,.2f}`).",
        f"- Distorsión facturación bruta raw vs neta limpia: **`£{ds['raw_gross_positive_gbp']:,.2f}` → `£{ds['clean_net_gbp']:,.2f}`** (**`−{ds['gross_vs_clean_net_gap_pct']}%`**).",
        "",
        "## 2. Benchmark oficial Q4 (`2011-10-01`) y trampa RFM leakage",
        "",
        "| Modelo | ROC-AUC | PR-AUC | Brier | ECE |",
        "|---|---:|---:|---:|---:|",
        f"| Recency solo | {m['recency_only_baseline']['roc_auc']:.4f} | {m['recency_only_baseline']['pr_auc']:.4f} | {m['recency_only_baseline']['brier']:.4f} | {m['recency_only_baseline']['ece']:.4f} |",
        f"| RFM clásico 3 vars (causal) | {m['classic_rfm_3feat_irls']['roc_auc']:.4f} | {m['classic_rfm_3feat_irls']['pr_auc']:.4f} | {m['classic_rfm_3feat_irls']['brier']:.4f} | {m['classic_rfm_3feat_irls']['ece']:.4f} |",
        f"| ERP 18 vars (IRLS L2 + Platt) | {m['causal_erp_18feat_irls']['roc_auc']:.4f} | {m['causal_erp_18feat_irls']['pr_auc']:.4f} | {m['causal_erp_18feat_irls']['brier']:.4f} | {m['causal_erp_18feat_irls']['ece']:.4f} |",
        f"| **ERP 18 vars (GBT + Platt)** | **{m['causal_erp_18feat_gbt_platt']['roc_auc']:.4f}** | **{m['causal_erp_18feat_gbt_platt']['pr_auc']:.4f}** | **{m['causal_erp_18feat_gbt_platt']['brier']:.4f}** | **{m['causal_erp_18feat_gbt_platt']['ece']:.4f}** |",
        f"| Trampa RFM tabla completa (leak) | {m['full_table_rfm_leak_trap']['roc_auc']:.4f} | {m['full_table_rfm_leak_trap']['pr_auc']:.4f} | {m['full_table_rfm_leak_trap']['brier']:.4f} | {m['full_table_rfm_leak_trap']['ece']:.4f} |",
        "",
        f"> **Espejismo de fuga temporal:** calcular RFM sobre los 12 meses completos infla ROC-AUC en **`+{lk['roc_mirage_delta']:.4f}`** y PR-AUC en **`+{lk['pr_mirage_delta']:.4f}`** frente al RFM causal.",
        "",
        "## 3. Garantías conformales (α = 0.10, objetivo 90%)",
        "",
        f"- **Marginal:** `y=0` `{cf['marginal']['coverage_y0']*100:.1f}%`, `y=1` `{cf['marginal']['coverage_y1']*100:.1f}%`, HITL `{cf['marginal']['abstain_hitl_pct']:.1f}%`, vacíos `{cf['marginal']['empty_set_pct']:.1f}%`.",
        f"- **Mondrian:** `y=0` `{cf['mondrian']['coverage_y0']*100:.1f}%`, `y=1` `{cf['mondrian']['coverage_y1']*100:.1f}%`, HITL `{cf['mondrian']['abstain_hitl_pct']:.1f}%`, vacíos `{cf['mondrian']['empty_set_pct']:.1f}%`.",
        "",
        "## 4. Shift transfronterizo (`United Kingdom → International`)",
        "",
        f"- `UK` (`n={sh['uk_test_rows']}`): ROC `{sh['uk_in_domain']['roc_auc']:.4f}`, ECE `{sh['uk_in_domain']['ece']:.4f}`.",
        f"- `International` bruto (`n={sh['intl_test_rows']}`): ROC `{sh['intl_raw']['roc_auc']:.4f}`, ECE `{sh['intl_raw']['ece']:.4f}`.",
        f"- `International` + Platt local (`n_cal={sh['intl_cal_rows']}`): ROC `{sh['intl_platt']['roc_auc']:.4f}`, ECE `{sh['intl_platt']['ece']:.4f}` (`{sh['intl_platt_ece_reduction_pct']:+.1f}%` reducción).",
        "",
        "## 5. Simulación ilustrativa de retención y equidad",
        "",
        f"> *{ec['disclaimer']}*",
        "",
        f"- Equidad por segmento de gasto (`Q1..Q4`): global `ΔFPR = {eq['raw_delta_fpr_pp']} pp` (`{eq['raw_verdict']}`) → Equal-FPR `ΔFPR = {eq['mit_delta_fpr_pp']} pp` (`{eq['mit_verdict']}`).",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
