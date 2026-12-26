"""Generate three 180-dpi 4-panel Matplotlib charts for UCI #352 Online Retail ERP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
PURPLE = "#7C3AED"
BG = "#F8FAFC"
GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": BG,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
    }
)


def _footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=7.8, color=MUTED)


def _chart1_erp_leakage_and_pnl(metrics: dict[str, Any], out_path: Path) -> None:
    ds = metrics["dataset"]
    m = metrics["benchmark"]["models"]
    ec = metrics["economics"]["policies"]
    sw = metrics["economics"]["capacity_sweep"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.7))
    fig.suptitle(
        "ERP Retail B2B: Cuarentena, Trampa RFM Leakage y Retención CLV",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        "UCI #352 Online Retail (541,909 líneas reales · 0 filas sintéticas) · Campaña de retención ilustrativa (£15/cuenta, 20% rescate)",
        ha="center",
        fontsize=9.1,
        color=SLATE,
    )

    # Panel A: ERP Quarantine breakdown (thousands of lines)
    ax = axes[0, 0]
    qc = ds["quarantine_counts"]
    labels = [
        "Ventas limpias\n(Silver)",
        "Sin CustomerID\n(cuarentena)",
        "Notas crédito\n'C' (aisladas)",
        "Duplicados\nexactos",
        "SKUs no\nproducto",
        "Precio<=0 /\najustes",
    ]
    vals = [
        ds["clean_sales_rows"] / 1000.0,
        qc.get("MISSING_CUSTOMER_ID", 0) / 1000.0,
        ds["credit_notes_rows"] / 1000.0,
        qc.get("EXACT_DUPLICATE", 0) / 1000.0,
        qc.get("NON_PRODUCT_SKU", 0) / 1000.0,
        qc.get("NON_POSITIVE_PRICE_OR_ADJ", 0) / 1000.0,
    ]
    cols = [TEAL, CRIMSON, AMBER, PURPLE, BLUE, SLATE]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=cols, height=0.62)
    mx = max(vals)
    for b, v in zip(bars, vals):
        ax.text(
            v + mx * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{v:.1f}k",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, mx * 1.24)
    ax.set_xlabel("Miles de líneas de factura (541.9k total)")
    ax.set_title(f"A. Auditoría ERP (bruto vs neto: −{ds['gross_vs_clean_net_gap_pct']:.1f}%)")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel B: 6-model ROC & PR including full-table RFM leak trap
    ax = axes[0, 1]
    order = [
        ("recency_only_baseline", "Recency\nsolo"),
        ("classic_rfm_3feat_irls", "RFM 3v\ncausal"),
        ("causal_erp_18feat_irls", "ERP 18v\nIRLS+Platt"),
        ("causal_erp_18feat_gbt_platt", "ERP 18v\nGBT+Platt"),
        ("causal_erp_18feat_gbt_pava", "ERP 18v\nGBT+PAVA"),
        ("full_table_rfm_leak_trap", "RFM Leak\n(trampa)"),
    ]
    x = np.arange(len(order))
    w = 0.36
    rocs = [m[k]["roc_auc"] for k, _ in order]
    prs = [m[k]["pr_auc"] for k, _ in order]
    b1 = ax.bar(x - w / 2, rocs, w, color=[SLATE, BLUE, BLUE, TEAL, PURPLE, CRIMSON], label="ROC-AUC")
    b2 = ax.bar(x + w / 2, prs, w, color="#94A3B8", alpha=0.88, label="PR-AUC")
    for b, v in zip(b1, rocs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=NAVY)
    for b, v in zip(b2, prs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", fontsize=6.7, color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in order], fontsize=7.6)
    ax.set_ylim(0, 1.24)
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("Puntuación (test Q4 real)")
    ax.set_title("B. Benchmark causal frente a trampa RFM leakage")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    # Panel C: Retention Campaign Net Profit (GBP thousands)
    ax = axes[1, 0]
    p_ord = [
        ("no_outreach", "Sin campaña"),
        ("naive_recency_gt60d", "Recency > 60d"),
        ("highest_churn_prob", "Mayor P(churn)"),
        ("clv_ev_irls", "CLV × EV (IRLS)"),
        ("clv_ev_gbt", "CLV × EV (GBT)"),
        ("mondrian_hitl_triage", "Mondrian + HITL*"),
    ]
    yp = np.arange(len(p_ord))
    vals_c = [ec[k]["net_profit_gbp"] / 1000.0 for k, _ in p_ord]
    max_vc = max(max(vals_c), 1.0)
    min_vc = min(min(vals_c), 0.0)
    colors_c = [SLATE, AMBER, CRIMSON, BLUE, TEAL, PURPLE]
    bars_c = ax.barh(yp, vals_c, color=colors_c, height=0.62)
    ax.axvline(0.0, color=NAVY, linewidth=0.9)
    for b, (k, _) in zip(bars_c, p_ord):
        v = b.get_width()
        prec = ec[k]["churner_precision_pct"]
        x_txt = v + max_vc * 0.02 if v >= 0 else v - max_vc * 0.02
        ha = "left" if v >= 0 else "right"
        ax.text(
            x_txt,
            b.get_y() + b.get_height() / 2,
            f"£{v:.1f}k ({prec:.0f}%)",
            va="center",
            ha=ha,
            fontsize=7.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels([l for _, l in p_ord], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(min_vc - max_vc * 0.28, max_vc * 1.40)
    ax.set_xlabel("Beneficio neto ilustrativo (£ miles · *incl. triaje £5)")
    ax.set_title("C. Beneficio neto campaña 20% capacidad (prec. churner)")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel D: Capacity sweep (5% - 50%)
    ax = axes[1, 1]
    caps = [r["capacity_pct"] for r in sw]
    ev_n = [r["ev_gbt_net_gbp"] / 1000.0 for r in sw]
    ch_n = [r["churn_only_net_gbp"] / 1000.0 for r in sw]
    ax.plot(caps, ev_n, marker="o", linewidth=2.2, markersize=5.0, color=TEAL, label="CLV × EV (GBT)")
    ax.plot(caps, ch_n, marker="s", linewidth=2.0, linestyle="--", markersize=4.6, color=CRIMSON, label="Solo P(churn)")
    ax.axvline(20, color=NAVY, linestyle=":", linewidth=1.2, label="Capacidad 20%")
    ax.axhline(0.0, color="#94A3B8", linewidth=0.9)
    ax.set_xlabel("Presupuesto / capacidad comercial (% cartera)")
    ax.set_ylabel("Beneficio neto ilustrativo (£ miles)")
    ax.set_title("D. Curva de beneficio según capacidad comercial")
    ax.grid(True, alpha=0.8)
    ax.legend(loc="best", fontsize=7.8, frameon=True, facecolor="#FFFFFF")

    _footer(fig, "Autor: Alejandro Montejo de Luna · retail-erp-churn-conformal-ops-platform v1.0.0 · UCI #352 (DOI: 10.24432/C5BW33)")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _chart2_conformal_and_shift(metrics: dict[str, Any], out_path: Path) -> None:
    bm = metrics["benchmark"]
    cal = bm["calibration_curves"]
    cm, cd = bm["conformal"]["marginal"], bm["conformal"]["mondrian"]
    sh = bm["domain_shift_intl"]
    bt = bm["backtest_3period"]["periods"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.7))
    fig.suptitle(
        "Calibración, Conformal Mondrian 90%, Shift UK→Export y Backtest",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        "Objetivo cobertura 90% (α=0.10) · Shift real UK → 37 países export · Backtest expansivo 3 periodos (2011)",
        ha="center",
        fontsize=9.1,
        color=SLATE,
    )

    # Panel A: Reliability curve (uniform bins)
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2, label="Perfecta")
    for key, lbl, clr, mk in (
        ("causal_erp_18feat_gbt_raw", "GBT bruto", AMBER, "^"),
        ("causal_erp_18feat_gbt_platt", "GBT + Platt", TEAL, "o"),
        ("causal_erp_18feat_gbt_pava", "GBT + PAVA", BLUE, "s"),
    ):
        short = key.split("_")[-1]
        pts = cal[short]
        ax.plot(
            [p["mean_pred"] for p in pts],
            [p["empirical_rate"] for p in pts],
            marker=mk,
            linewidth=2.0,
            markersize=4.8,
            color=clr,
            label=f"{lbl} (ECE {bm['models'][key]['ece']:.4f})",
        )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.12)
    ax.grid(True, alpha=0.8)
    ax.set_xlabel("Probabilidad predicha media (bins uniformes)")
    ax.set_ylabel("Frecuencia empírica de recompra 60d")
    ax.set_title("A. Diagrama de fiabilidad (bins uniformes)")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # Panel B: Marginal vs Mondrian Conformal (90% target)
    ax = axes[0, 1]
    groups = ["Global", "Clase y=0\n(churn)", "Clase y=1\n(recompra)", "Abstención\nHITL (%)"]
    mv = [cm["marginal_coverage"] * 100, cm["coverage_y0"] * 100, cm["coverage_y1"] * 100, cm["abstain_hitl_pct"]]
    dv = [cd["marginal_coverage"] * 100, cd["coverage_y0"] * 100, cd["coverage_y1"] * 100, cd["abstain_hitl_pct"]]
    xg = np.arange(4)
    w = 0.36
    b1 = ax.bar(xg - w / 2, mv, w, color=SLATE, label="Marginal")
    b2 = ax.bar(xg + w / 2, dv, w, color=TEAL, label="Mondrian")
    ax.axhline(90.0, color=CRIMSON, linestyle="--", linewidth=1.2, label="Objetivo 90%")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            if 82.0 <= v <= 96.0:
                ax.text(b.get_x() + b.get_width() / 2, v - 3.5, f"{v:.1f}%", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#FFFFFF")
            else:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=NAVY,
                    bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
                )
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.3)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("B. Cobertura Conformal: Marginal vs Mondrian (α=0.10)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.7, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel C: Cross-border Shift UK -> International
    ax = axes[1, 0]
    cats = [
        f"UK\n(n={sh['uk_test_rows']})",
        f"Export bruto\n(n={sh['intl_test_rows']})",
        f"Export\n(+Platt local)",
    ]
    vr = [sh["uk_in_domain"]["roc_auc"], sh["intl_raw"]["roc_auc"], sh["intl_platt"]["roc_auc"]]
    ve = [sh["uk_in_domain"]["ece"], sh["intl_raw"]["ece"], sh["intl_platt"]["ece"]]
    xc = np.arange(3)
    br = ax.bar(xc - 0.18, vr, 0.34, color=[BLUE, AMBER, TEAL], label="ROC-AUC (izq.)")
    for b, v in zip(br, vr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.set_ylim(0.55, 1.05)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("ROC-AUC")
    ax.grid(axis="y", alpha=0.8)
    ax2 = ax.twinx()
    be = ax2.bar(xc + 0.18, ve, 0.34, color=CRIMSON, alpha=0.72, label="ECE (der.)")
    for b, v in zip(be, ve):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}", ha="center", fontsize=7.5, color=CRIMSON, fontweight="bold")
    ax2.set_ylim(0, max(max(ve) * 1.48, 0.08))
    ax2.set_ylabel("ECE (menor = mejor)", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)
    ax.set_title("C. Shift transfronterizo: UK → Export (37 países)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="#FFFFFF")

    # Panel D: 3-period expanding backtest
    ax = axes[1, 1]
    xp = np.arange(len(bt))
    ax.plot(xp, [r["gbt_roc"] for r in bt], marker="o", linewidth=2.2, color=TEAL, label=f"GBT ROC ({bm['backtest_3period']['gbt_roc_mean']:.4f})")
    ax.plot(xp, [r["irls_roc"] for r in bt], marker="s", linewidth=2.0, color=BLUE, label=f"IRLS ROC ({bm['backtest_3period']['irls_roc_mean']:.4f})")
    ax.plot(xp, [r["gbt_pr"] for r in bt], marker="^", linewidth=1.8, linestyle="--", color=PURPLE, label=f"GBT PR ({bm['backtest_3period']['gbt_pr_mean']:.4f})")
    ax.plot(xp, [r["irls_pr"] for r in bt], marker="d", linewidth=1.8, linestyle=":", color=AMBER, label=f"IRLS PR ({bm['backtest_3period']['irls_pr_mean']:.4f})")
    for i, r in enumerate(bt):
        if r["gbt_pr"] >= r["gbt_roc"]:
            ax.text(i, r["gbt_roc"] - 0.032, f"{r['gbt_roc']:.3f}", ha="center", fontsize=7.2, color=TEAL, fontweight="bold")
            ax.text(i, r["gbt_pr"] + 0.017, f"{r['gbt_pr']:.3f}", ha="center", fontsize=7.0, color=PURPLE)
        else:
            ax.text(i, r["gbt_roc"] + 0.017, f"{r['gbt_roc']:.3f}", ha="center", fontsize=7.2, color=TEAL, fontweight="bold")
            ax.text(i, r["gbt_pr"] - 0.032, f"{r['gbt_pr']:.3f}", ha="center", fontsize=7.0, color=PURPLE)
    ax.set_xticks(xp)
    ax.set_xticklabels([r["period"] for r in bt], fontsize=8.4)
    ax.set_ylim(0.50, 0.96)
    ax.set_ylabel("Puntuación")
    ax.set_title("D. Backtest expansivo en 3 ventanas reales (60d)")
    ax.grid(True, alpha=0.8)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="#FFFFFF")

    _footer(fig, "Autor: Alejandro Montejo de Luna · retail-erp-churn-conformal-ops-platform v1.0.0 · Datos 100% reales UCI #352")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _chart3_equity_and_explain(metrics: dict[str, Any], out_path: Path) -> None:
    eq = metrics["equity"]
    ex = metrics["explainability"]
    case = ex["real_vip_churn_case"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.7))
    fig.suptitle(
        "Equidad por Segmento de Gasto, Geografía y Explicabilidad ERP",
        fontsize=14,
        fontweight="bold",
        color=NAVY,
        y=0.97,
    )
    fig.text(
        0.5,
        0.935,
        f"Segmentos Q1–Q4: ΔFPR {eq['raw_delta_fpr_pp']:.2f} pp ({eq['raw_verdict']}) → Equal-FPR {eq['mit_delta_fpr_pp']:.2f} pp ({eq['mit_verdict']})",
        ha="center",
        fontsize=9.1,
        color=SLATE,
    )

    # Panel A: Spend-tier FPR before vs after Equal-FPR
    ax = axes[0, 0]
    tiers = eq["by_spend_tier"]
    xt = np.arange(len(tiers))
    w = 0.36
    rf = [t["raw_fpr_pct"] for t in tiers]
    mf = [t["mit_fpr_pct"] for t in tiers]
    b1 = ax.bar(xt - w / 2, rf, w, color=CRIMSON, alpha=0.85, label="FPR global (thr=0.50)")
    b2 = ax.bar(xt + w / 2, mf, w, color=TEAL, label="FPR Equal-FPR (cal)")
    for b, v in zip(b1, rf):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    for b, v in zip(b2, mf):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
    ax.set_xticks(xt)
    ax.set_xticklabels([t["tier"] for t in tiers], fontsize=8.4)
    ax.set_ylim(0, max(max(rf + mf) * 1.28, 35.0))
    ax.set_ylabel("Falsos positivos de churn (%)")
    ax.set_title("A. Falsos positivos por segmento de gasto (Q1–Q4)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.7, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel B: UK vs International metrics
    ax = axes[0, 1]
    geos = eq["by_geography"]
    xg = np.arange(len(geos))
    tprs = [g["tpr_pct"] for g in geos]
    fprs = [g["fpr_pct"] for g in geos]
    chp = [g["churn_pct"] for g in geos]
    w2 = 0.25
    b1 = ax.bar(xg - w2, tprs, w2, color=TEAL, label="TPR churn (%)")
    b2 = ax.bar(xg, fprs, w2, color=AMBER, label="FPR churn (%)")
    b3 = ax.bar(xg + w2, chp, w2, color=BLUE, label="Tasa churn (%)")
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=NAVY)
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{g['geography']}\n(n={g['test_accounts']:,})" for g in geos], fontsize=8.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Porcentaje (%)")
    ax.set_title("B. Desempeño de alerta churn por geografía")
    ax.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True, facecolor="#FFFFFF")
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel C: Top-12 permutation importance
    ax = axes[1, 0]
    p12 = ex["permutation_top12"]
    yp = np.arange(len(p12))
    drops = [r["roc_auc_drop"] for r in p12]
    mx_d = max(max(drops), 1e-4)
    bars = ax.barh(yp, drops, color=BLUE, height=0.64)
    for b, v in zip(bars, drops):
        ax.text(v + mx_d * 0.02, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.4, color=NAVY)
    ax.set_yticks(yp)
    ax.set_yticklabels([r["feature"] for r in p12], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, mx_d * 1.28)
    ax.set_xlabel("Caída de ROC-AUC al permutar variable")
    ax.set_title(f"C. Top-12 importancia por permutación (n={ex['sample_size']:,})")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    # Panel D: Exact IRLS log-odds waterfall for real VIP churn case
    ax = axes[1, 1]
    wf = case["waterfall_top10"]
    yw = np.arange(len(wf))
    lvs = [r["log_odds"] for r in wf]
    mx_w = max(max(abs(v) for v in lvs), 0.1)
    # Positive log-odds favors repurchase (TEAL), negative pushes toward churn (CRIMSON)
    wcols = [TEAL if v >= 0 else CRIMSON for v in lvs]
    bars = ax.barh(yw, lvs, color=wcols, height=0.62)
    ax.axvline(0.0, color=NAVY, linewidth=0.9)
    for b, v in zip(bars, lvs):
        ha = "left" if v >= 0 else "right"
        off = mx_w * 0.025 if v >= 0 else -mx_w * 0.025
        ax.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=7.4, fontweight="bold", color=NAVY)
    ax.set_yticks(yw)
    ax.set_yticklabels([f"{r['feature']} ({r['raw_value']:.0f})" for r in wf], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-mx_w * 1.38, mx_w * 1.38)
    ax.set_xlabel("Contribución log-odds (+ recompra / − churn)")
    ax.set_title(f"D. Caso real VIP {case['account_ref']} (P_churn={case['gbt_platt_churn_prob']*100:.1f}%)")
    ax.grid(axis="x", alpha=0.8)
    ax.set_axisbelow(True)

    _footer(fig, "Autor: Alejandro Montejo de Luna · retail-erp-churn-conformal-ops-platform v1.0.0 · Atribución exacta IRLS sobre UCI #352")
    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_all_charts(metrics: dict[str, Any], assets_dir: Path) -> list[str]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    c1 = "retail_erp_leakage_and_pnl.png"
    c2 = "retail_conformal_and_shift.png"
    c3 = "retail_equity_and_explain.png"
    _chart1_erp_leakage_and_pnl(metrics, assets_dir / c1)
    _chart2_conformal_and_shift(metrics, assets_dir / c2)
    _chart3_equity_and_explain(metrics, assets_dir / c3)
    return [c1, c2, c3]
