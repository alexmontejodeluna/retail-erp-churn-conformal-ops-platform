# Arquitectura Medallion ERP (SQLite)

```text
UCI #352 CSV (541,909 líneas)
   │
   ▼
[Bronze] bronze_erp_lines
   │  (parseo fecha US -> ISO, line_revenue, flags is_credit / is_duplicate)
   ├──► [Silver] silver_quarantine
   │       • MISSING_CUSTOMER_ID
   │       • EXACT_DUPLICATE
   │       • NON_PRODUCT_SKU (POST, M, D, BANK CHARGES, C2, etc.)
   │       • NON_POSITIVE_PRICE_OR_ADJ
   ├──► [Silver] silver_credit_notes  (InvoiceNo 'C*', CustomerID válido, Qty < 0, Price > 0)
   └──► [Silver] silver_clean_sales   (deduplicado, CustomerID válido, SKU producto, Qty > 0, Price > 0)
           │
           ▼
[Gold] gold_customer_snapshots (4 ventanas causales de 60 días sin solapamiento)
   • train_1 : cutoff 2011-04-01 -> outcome [2011-04-01, 2011-05-31)
   • train_2 : cutoff 2011-06-01 -> outcome [2011-06-01, 2011-07-31)
   • cal     : cutoff 2011-08-01 -> outcome [2011-08-01, 2011-09-30)
   • test    : cutoff 2011-10-01 -> outcome [2011-10-01, 2011-11-30)
```

## 8 aserciones SQL automatizadas
1. `bronze_raw_lines_541909`
2. `date_span_2010_12_to_2011_12`
3. `missing_customer_id_quarantined` (`>130,000`)
4. `exact_duplicates_quarantined` (`>4,000`)
5. `non_product_skus_quarantined` (`>1,000`)
6. `credit_notes_isolated_gt_8000` (`>8,000`)
7. `zero_temporal_leakage_in_gold` (`last_feature_ts < cutoff_ts` para todas las filas)
8. `zero_right_censoring_test_window` (`2011-11-30 <= 2011-12-09` y `>=37` países)
