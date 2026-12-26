"""Shared constants and paths for UCI #352 Online Retail ERP platform."""

from __future__ import annotations

PLATFORM_NAME = "retail-erp-churn-conformal-ops-platform"
VERSION = "1.0.0"
AUTHOR = "Alejandro Montejo de Luna"

DATASET_NAME = "UCI #352 Online Retail"
DATASET_DOI = "10.24432/C5BW33"
DATASET_URL = "https://archive.ics.uci.edu/static/public/352/data.csv"

RAW_DIR = "data/raw"
RAW_CSV_FILENAME = "online_retail_uci352.csv"
RESULTS_DIR = "results"
ASSETS_DIR = "assets"
DOCS_DIR = "docs"
EXAMPLES_DIR = "examples"

WAREHOUSE_FILENAME = "retail_erp_warehouse.sqlite"
LEDGER_FILENAME = "audit_ledger.sqlite"
METRICS_FILENAME = "metrics.json"
SERVING_MODEL_FILENAME = "serving_model.json"
DOSSIER_FILENAME = "erp_governance_dossier.md"

SEED = 2026
CONFORMAL_ALPHA = 0.10  # target 90%

# Non-product administrative / fee / adjustment SKU codes in UCI #352
NON_PRODUCT_SKUS = {
    "POST",
    "D",
    "M",
    "BANK CHARGES",
    "DOT",
    "CRUK",
    "PADS",
    "C2",
    "AMAZONFEE",
    "S",
    "B",
    "ADJUST",
    "ADJUST2",
}

# 4 strictly non-overlapping 60-day outcome snapshots (features strictly < cutoff)
SNAPSHOTS = [
    ("train_1", "2011-04-01 00:00:00", "2011-05-31 00:00:00"),
    ("train_2", "2011-06-01 00:00:00", "2011-07-31 00:00:00"),
    ("cal", "2011-08-01 00:00:00", "2011-09-30 00:00:00"),
    ("test", "2011-10-01 00:00:00", "2011-11-30 00:00:00"),
]

ERP_FEATURES = [
    "recency_days",
    "tenure_days",
    "invoice_count",
    "monetary_net_gbp",
    "monetary_gross_gbp",
    "avg_order_value",
    "max_order_value",
    "total_units",
    "unique_skus",
    "avg_basket_skus",
    "avg_unit_price",
    "orders_last_30d",
    "orders_last_60d",
    "spend_last_60d_ratio",
    "mean_interpurchase_days",
    "cancel_invoice_count",
    "cancel_value_ratio",
    "is_international",
]

CLASSIC_RFM_FEATURES = ["recency_days", "invoice_count", "monetary_net_gbp"]

# Illustrative B2B wholesale retention campaign parameters
OUTREACH_COST_GBP = 15.0
HITL_TRIAGE_COST_GBP = 5.0
SAVE_RATE_CHURNERS = 0.20
DEFAULT_CAPACITY_FRAC = 0.20
CHURN_ALERT_THRESHOLD = 0.50
