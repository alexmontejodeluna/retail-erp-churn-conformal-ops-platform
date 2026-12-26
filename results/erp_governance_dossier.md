# Dossier de Gobernanza Analítica ERP y Retención B2B

- **Plataforma:** `retail-erp-churn-conformal-ops-platform` v1.0.0
- **Autor:** Alejandro Montejo de Luna
- **Dataset real:** UCI #352 Online Retail (`DOI: 10.24432/C5BW33`, **541,909** líneas reales, **0 filas sintéticas**)
- **SHA-256 verificado:** `a2f79bbdd4463df6db8a3f5a50b9c980ae8f645a370bf5e2c0d6097f9e817b05`
- **Ledger criptográfico:** `63` eventos SHA-256 (`valid=True`)

## 1. Auditoría de calidad ERP (Medallion SQLite)

- Rango temporal: `2010-12-01` → `2011-12-09` (`38` países).
- Líneas en cuarentena explícita: **`142,253`** (`MISSING_CUSTOMER_ID`: `135,080`, `EXACT_DUPLICATE`: `5,225`, `NON_PRODUCT_SKU`: `1,915`, `NON_POSITIVE_PRICE_OR_ADJ`: `33`).
- Notas de crédito `'C'` aisladas: **`8,506`** líneas (`£-471,750.71`).
- Distorsión facturación bruta raw vs neta limpia: **`£10,666,684.54` → `£8,265,476.93`** (**`−22.51%`**).

## 2. Benchmark oficial Q4 (`2011-10-01`) y trampa RFM leakage

| Modelo | ROC-AUC | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| Recency solo | 0.6725 | 0.5996 | 0.2363 | 0.0830 |
| RFM clásico 3 vars (causal) | 0.7338 | 0.7415 | 0.2070 | 0.0475 |
| ERP 18 vars (IRLS L2 + Platt) | 0.7431 | 0.7515 | 0.2042 | 0.0568 |
| **ERP 18 vars (GBT + Platt)** | **0.7346** | **0.7453** | **0.2080** | **0.0590** |
| Trampa RFM tabla completa (leak) | 0.8482 | 0.8220 | 0.1793 | 0.1239 |

> **Espejismo de fuga temporal:** calcular RFM sobre los 12 meses completos infla ROC-AUC en **`+0.1144`** y PR-AUC en **`+0.0805`** frente al RFM causal.

## 3. Garantías conformales (α = 0.10, objetivo 90%)

- **Marginal:** `y=0` `96.2%`, `y=1` `79.0%`, HITL `47.4%`, vacíos `0.0%`.
- **Mondrian:** `y=0` `89.7%`, `y=1` `87.8%`, HITL `52.0%`, vacíos `0.0%`.

## 4. Shift transfronterizo (`United Kingdom → International`)

- `UK` (`n=3262`): ROC `0.7313`, ECE `0.0611`.
- `International` bruto (`n=351`): ROC `0.7839`, ECE `0.0335`.
- `International` + Platt local (`n_cal=300`): ROC `0.7839`, ECE `0.0341` (`-1.8%` reducción).

## 5. Simulación ilustrativa de retención y equidad

> *Los ingresos por cliente proceden de facturación real UCI #352 (limitada al P95 de train). El coste de campaña (£15/cuenta), triaje HITL (£5/cuenta) y tasa de rescate (20%) son parámetros ilustrativos para docencia y simulación de negocio.*

- Equidad por segmento de gasto (`Q1..Q4`): global `ΔFPR = 76.19 pp` (`FAIL`) → Equal-FPR `ΔFPR = 15.87 pp` (`FAIL`).
