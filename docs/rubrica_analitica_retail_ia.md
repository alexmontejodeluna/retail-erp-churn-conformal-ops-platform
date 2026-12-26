# Rúbrica de evaluación: Analítica Retail ERP e IA Responsable (10 puntos)

| Criterio | Peso | Insuficiente (0–49%) | Aceptable (50–79%) | Excelente (80–100%) |
|---|---:|---|---|---|
| **Calidad ERP y Medallion SQLite** | 2.0 | Carga el CSV sin limpiar ni aislar devoluciones `'C'`. | Filtra `CustomerID` nulos y duplicados básicos. | Cuarentena razonada completa, notas `'C'` separadas, distorsión bruto/neto y `8/8` aserciones SQL PASS. |
| **Control de fuga temporal (`RFM`)** | 2.0 | Calcula RFM sobre toda la tabla y hace split aleatorio. | Usa split temporal simple sin demostrar la fuga. | 4 cortes causales sin solapamiento ni censura + cuantificación explícita del espejismo `RFM leakage`. |
| **Calibración y Conformal (90%)** | 2.0 | Reporta solo ROC-AUC y umbral `0.50`. | Añade Brier/ECE y una gráfica de fiabilidad. | Compara Platt vs PAVA, Marginal vs Mondrian por clase (`y=0/y=1`) y recalibra shift `UK → Export`. |
| **Economía de retención y equidad** | 2.0 | Ordena solo por probabilidad de churn. | Aplica un valor esperado simple sin auditar segmentos. | Optimiza `EV = P(churn)×CLV×save−coste` con límite de capacidad, marca supuestos ilustrativos y audita `Q1–Q4` con `Equal-FPR`. |
| **Reproducibilidad y gobernanza** | 2.0 | Notebook suelto sin tests ni trazabilidad. | Scripts ejecutables con `pytest` básico. | CLI (`verify-saved`), FastAPI Docker, CI 3.11/3.12, ledger SHA-256 verificable y Studio offline de 7 pestañas. |
