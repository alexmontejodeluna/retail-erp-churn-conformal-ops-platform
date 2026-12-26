# Retail ERP Churn Conformal Ops Platform

[![Tests](https://github.com/alexmontejodeluna/retail-erp-churn-conformal-ops-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/retail-erp-churn-conformal-ops-platform/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Dataset: UCI #352](https://img.shields.io/badge/Dataset-UCI%20%23352%20(541.9k%20real%20lines)-0D9488.svg)](https://archive.ics.uci.edu/dataset/352/online+retail)

B2B/wholesale ERP repurchase and churn prediction, **invoice-line quarantine auditing**, **`full-table RFM leakage` mirage quantification**, **class-conditional Mondrian conformal prediction (`90%`)**, **`United Kingdom → International (37 countries)` shift analysis**, and **illustrative CLV×churn retention campaign ops** built entirely on **541,909 real ERP invoice lines** (`UCI #352 Online Retail`, **0 synthetic rows**).

- **Live interactive offline Studio (ES, 7 tabs):** https://alexmontejodeluna.github.io/retail-erp-churn-conformal-ops-platform/
- **Author:** Alejandro Montejo de Luna
- **16h Spanish Teaching Guide:** [docs/guia_docente_16h.md](docs/guia_docente_16h.md)
- **Medallion ERP Architecture:** [docs/arquitectura_medallion_erp.md](docs/arquitectura_medallion_erp.md)
- **Retail ERP Rubric:** [docs/rubrica_analitica_retail_ia.md](docs/rubrica_analitica_retail_ia.md)
- **ERP Governance Dossier:** [results/erp_governance_dossier.md](results/erp_governance_dossier.md)

> **Honest Scope & Caveats:**
> - All **541,909** invoice lines (`2010-12-01` → `2011-12-09`, `38` countries, `4,334` unique clean customers) are real historical UK/EU wholesale transactions from **UCI #352 Online Retail** (`DOI: 10.24432/C5BW33`, CC BY 4.0); **0 synthetic rows** are injected.
> - Customer revenue proxies derive from real historical invoices capped at the training 95th percentile (`£1,627.00` per 60d). The retention campaign cost (`£15/account`), HITL triage cost (`£5/account`), and save rate on true churners (`20%`) are **illustrative teaching parameters**, not audited marketing returns.
> - The raw `45.0 MB` CSV archive and rebuilt SQLite warehouse are excluded from Git (`.gitignore`) to keep the repo lean; `retail-ai run` downloads the CSV automatically and records its SHA-256 (`a2f79bbdd4463df6db8a3f5a50b9c980ae8f645a370bf5e2c0d6097f9e817b05`).

---

## Key Verified Findings (`results/metrics.json`, `0` synthetic rows)

1. **`−22.51%` ERP gross-to-clean-net revenue distortion hidden inside raw CSV lines:**
   - Explicit Medallion quarantine isolated **`142,253` raw lines** (`135,080` `MISSING_CUSTOMER_ID`, `5,225` `EXACT_DUPLICATE`, `1,915` `NON_PRODUCT_SKU`, `33` `NON_POSITIVE_PRICE_OR_ADJ`) and separated **`8,506` valid credit notes `'C'` (`−£471,750.71`)** from **`391,150` clean sales lines**.
   - Raw positive line sum **`£10,666,684.54`** dropped **`−22.51%`** to clean net revenue **`£8,265,476.93`**.
2. **`+0.1144` ROC / `+0.0805` PR fake inflation from the classic full-table RFM leakage trap:**
   - Computing RFM across the entire 12-month table without respecting the prediction cutoff inflated ROC-AUC from **`0.7338` (causal 3-feature RFM)** to **`0.8482`**, and PR-AUC from **`0.7415`** to **`0.8220`**.
3. **Classic parsimony win — damped `IRLS L2` beats `GBT` on Q4 test & 3-period backtest:**
   - On the official Q4 peak holdout (`2011-10-01`, `3,613` customers, `47.27%` repurchase), **`causal_erp_18feat_irls`** reached **`0.7431` ROC / `0.7515` PR / `0.2042` Brier** — beating `causal_erp_18feat_gbt_platt` (`0.7346` ROC / `0.7453` PR / `0.2080` Brier) and winning across all 3 expanding-window periods (**`0.7501 ± 0.0087` vs `0.7486 ± 0.0094` ROC**).
   - *Honest calibration note:* because Q4 holiday repurchase rose from `40.79%` (Aug–Sep `cal`) to `47.27%` (Oct–Nov `test`), **raw GBT (`ECE 0.0379`)** was slightly better calibrated than `Platt` (`0.0590`) and `PAVA` (`0.0605`).
4. **Targeting highest churn probability LOST money (`−£4,391.85`) while CLV × EV earned `+£38.6k–£44.6k` (illustrative):**
   - At a `20%` capacity cap (`723` accounts), `naive_recency_gt60d` lost **`−£461.70` (`−4.3%` ROI)** and `highest_churn_prob` lost **`−£4,391.85` (`−40.5%` ROI)** despite `74.27%` churner precision — because it burned outreach budget on tiny low-CLV accounts.
   - Ranking by expected value `EV = P(churn) × capped_60d_rev × 0.20 − £15` earned **`+£38,602.44` (`GBT`, `+355.9%` ROI)**, **`+£40,105.74` (`IRLS`, `+369.8%` ROI)**, and **`+£44,626.87` (`Mondrian HITL triage`, `361` screens, `+352.8%` ROI)**.
5. **Mondrian Conformal (`90%`), counter-intuitive `UK → Export` shift & honest `Equal-FPR` result:**
   - **Conformal (`α=0.10`):** Marginal covered `96.17%` of `y=0` (churn) vs `78.98%` of `y=1` (repurchase); **Mondrian** balanced both classes to **`89.66% / 87.76%`** (`52.01%` HITL abstentions, `0.00%` empty sets).
   - **Cross-border shift (`UK → 37 export countries`):** International accounts actually ranked *higher* (**`ROC 0.7839`** vs UK `0.7313`) with *lower* calibration error (**`ECE 0.0335`** vs UK `0.0611`); local Platt recalibration (`n_cal=300`) kept `ROC 0.7839` and nudged ECE to `0.0341` (`−1.8%` change).
   - **Spend-tier equity (`Q1_Micro .. Q4_VIP`):** global threshold `0.50` produced **`ΔFPR = 76.19 pp` (`FAIL`; `Q1_Micro 99.47%` vs `Q4_VIP 23.28%`)**. `Equal-FPR` cut the gap by `−60.32 pp` down to **`15.87 pp`**, honestly remaining **`FAIL`** against the strict `5 pp` gate due to Q4 seasonal base-rate shift on `Q1_Micro`.

---

## Visual Summary (180 dpi × 4 Panels Each)

![ERP Quarantine, RFM Leakage Trap & Retention Campaign P&L](assets/retail_erp_leakage_and_pnl.png)

![Calibration, Mondrian Conformal 90%, UK to Export Shift & 3-Period Backtest](assets/retail_conformal_and_shift.png)

![Spend-Tier Equity, Geography & Explainability](assets/retail_equity_and_explain.png)

---

## Benchmark Summary (Official Q4 Test: `3,613` real customers, `47.27%` repurchase)

| Model | ROC-AUC | PR-AUC | Brier | ECE | TPR | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recency_only_baseline` | 0.6725 | 0.5996 | 0.2363 | 0.0830 | 31.15% | 16.43% | 0.4168 |
| `classic_rfm_3feat_irls` (causal) | 0.7338 | 0.7415 | 0.2070 | 0.0475 | 52.93% | 18.69% | 0.6092 |
| **`causal_erp_18feat_irls`** (`IRLS + Platt`) | **0.7431** | **0.7515** | **0.2042** | 0.0568 | 51.29% | 15.64% | 0.6079 |
| `causal_erp_18feat_gbt_raw` | 0.7346 | 0.7453 | 0.2055 | **0.0379** | 50.82% | 17.06% | 0.5984 |
| `causal_erp_18feat_gbt_platt` | 0.7346 | 0.7453 | 0.2080 | 0.0590 | 45.26% | 13.28% | 0.5655 |
| `causal_erp_18feat_gbt_pava` | 0.7330 | 0.7448 | 0.2091 | 0.0605 | 44.38% | 12.91% | 0.5590 |
| `full_table_rfm_leak_trap` *(anti-pattern)* | 0.8482 | 0.8220 | 0.1793 | 0.1239 | 55.56% | 12.65% | 0.6549 |

### Illustrative Retention Campaign (`20%` capacity = `723` accounts, `£15` outreach, `£5` HITL, `20%` save rate)

| Policy | Targeted | Churner Precision | HITL Screens | Saved Revenue | Campaign Cost | Net Profit | ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_outreach` | 0 | 0.00% | 0 | £0.00 | £0.00 | £0.00 | 0.0% |
| `naive_recency_gt60d` | 723 | 75.38% | 0 | £10,383.30 | £10,845.00 | −£461.70 | −4.3% |
| `highest_churn_prob` | 723 | 74.27% | 0 | £6,453.15 | £10,845.00 | −£4,391.85 | −40.5% |
| `clv_ev_gbt` | 723 | 50.48% | 0 | £49,447.44 | £10,845.00 | **£38,602.44** | **355.9%** |
| `clv_ev_irls` | 723 | 52.28% | 0 | £50,950.74 | £10,845.00 | **£40,105.74** | **369.8%** |
| **`mondrian_hitl_triage`** | 723 | 64.59% | 361 | £57,276.87 | £12,650.00 | **£44,626.87** | **352.8%** |

### Real VIP Churn Case Explanation (`ACCT-4F2ED132`, `Q4_VIP`, `United Kingdom`, actually churned `y=0`)

- `GBT+Platt P(repurchase) = 70.52%` (`P_churn = 29.48%`), `IRLS P(repurchase) = 60.62%` (`intercept = -0.4544`).
- Top additive log-odds drivers (`+` repurchase / `−` churn): `invoice_count=5 (+0.8448)`, `orders_last_60d=2 (+0.3609)`, `tenure_days=303.58 (−0.2130)`, `monetary_gross_gbp=948.25 (+0.2086)`, `orders_last_30d=2 (−0.2016)`, `total_units=439 (+0.1980)`, `monetary_net_gbp=948.25 (+0.1038)`.
- Top global permutation drops (`n=3,613`, `17` features used by GBT): `#1 invoice_count (0.05641)`, `#2 recency_days (0.01455)`, `#3 unique_skus (0.00549)`, `#4 mean_interpurchase_days (0.00134)`, `#5 tenure_days (0.00129)`.

---

## Architecture & Quickstart

- **Medallion SQLite Warehouse** (`bronze → silver_quarantine / silver_credit_notes / silver_clean_sales → gold_customer_snapshots`) with **`8/8` SQL assertions PASS**.
- **Pure-NumPy ML Stack:** `SignedLogRobustScaler`, damped Armijo `IRLSLogisticRegression`, histogram-binned `uint8` `FastBinnedGBTClassifier`, clamped `PlattCalibrator`, `IsotonicPAVACalibrator`, and `SplitConformalClassifier` (Marginal + Mondrian).
- **SHA-256 Append-Only Ledger (`results/audit_ledger.sqlite`):** `63` chained governance events (`valid=True`, `head_hash: 43b8dedc41fcea4c0c093769ad44927fa83865f00a408110e57ff8a3c31919df`).
- **15-Endpoint FastAPI + Docker + 8-Command CLI (`retail-ai`) + CI (`20/20` pytest on Python 3.11/3.12) + 7-tab offline Studio.**

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
retail-ai run             # downloads UCI #352 CSV (~45 MB), runs full pipeline (~38s)
retail-ai verify-saved    # verifies 541,909 lines, 8 SQL assertions, 3 charts, Studio & ledger
retail-ai score examples/sample_vip_account.json
python -m pytest -v
uvicorn retail_erp_ai.api.app:app --reload
```

---

## Citation & License

- **Dataset:** Chen, D., Sain, S. L., & Guo, K. (2012). *Online Retail*, UCI Machine Learning Repository (`#352`, `DOI: 10.24432/C5BW33`, CC BY 4.0).
- **Code & Documentation:** MIT License — © **Alejandro Montejo de Luna**.
