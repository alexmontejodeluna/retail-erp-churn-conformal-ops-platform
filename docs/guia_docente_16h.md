# Guía docente (16 h): Analítica ERP, Fuga Temporal RFM y Retención B2B Conformal

- **Autor:** Alejandro Montejo de Luna
- **Nivel:** FP Superior en IA y Big Data (Módulos 5072/5074/5075), Máster en Ciencia de Datos y formación ejecutiva MBA.
- **Dataset real:** UCI #352 Online Retail (`541,909` líneas reales de factura ERP, `DOI: 10.24432/C5BW33`, `0` filas sintéticas).

## Distribución en 4 bloques (16 horas)

1. **Bloque 1 (4 h) — Auditoría Medallion de un ERP real:**
   - Cargar las `541,909` líneas en `bronze_erp_lines`.
   - Cuarentenar filas sin `CustomerID`, duplicados exactos, SKUs administrativos (`POST`, `D`, `M`, `BANK CHARGES`, `AMAZONFEE`...) y precios `<= 0`.
   - Aislar las notas de crédito (`'C'`) en `silver_credit_notes` y cuantificar la distorsión entre facturación bruta raw y neta limpia.
2. **Bloque 2 (4 h) — La trampa del `RFM leakage` y validación temporal:**
   - Construir 4 cortes causales no solapados (`train_1`, `train_2`, `cal`, `test`).
   - Comparar `RFM` calculado sobre los 12 meses completos frente a `RFM` causal y 18 variables ERP en `IRLS L2` y `GBT`.
   - Analizar estabilidad temporal en el backtest expansivo de 3 ventanas reales (`2011`).
3. **Bloque 3 (4 h) — Calibración, Conformal Mondrian (90%) y Shift `UK → Export`:**
   - Interpretar diagramas de fiabilidad en bins uniformes (`raw`, `Platt`, `PAVA`).
   - Comparar cobertura Marginal vs Mondrian por clase (`y=0` churn vs `y=1` recompra).
   - Recalibrar con Platt local al pasar de clientes domésticos (`United Kingdom`) a exportación (`37` países).
4. **Bloque 4 (4 h) — Economía de retención, equidad y auditoría reproducible:**
   - Simular una campaña con presupuesto limitado (`20%` de capacidad): comparar `Recency > 60d`, `mayor P(churn)` y `EV = P(churn) × ingresos_60d × 20% − £15`.
   - Auditar falsos positivos por segmento de gasto (`Q1_Micro .. Q4_VIP`) y aplicar `Equal-FPR`.
   - Verificar la cadena criptográfica SHA-256 (`retail-ai verify-saved`) y desplegar la API FastAPI con Docker.
