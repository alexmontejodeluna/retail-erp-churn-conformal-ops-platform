"""Download UCI #352 Online Retail and build Medallion SQLite warehouse."""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from retail_erp_ai.config import (
    DATASET_URL,
    ERP_FEATURES,
    NON_PRODUCT_SKUS,
    RAW_CSV_FILENAME,
    RAW_DIR,
    RESULTS_DIR,
    SNAPSHOTS,
    WAREHOUSE_FILENAME,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dataset(root: Path) -> tuple[Path, str, int]:
    """Download UCI #352 CSV if absent and return (path, sha256, bytes)."""
    raw_dir = root / RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / RAW_CSV_FILENAME
    if not csv_path.exists() or csv_path.stat().st_size < 10_000_000:
        req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "retail-erp-ai/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, csv_path.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    return csv_path, _sha256_file(csv_path), csv_path.stat().st_size


def _parse_us_dt(raw: str) -> str:
    raw = raw.strip()
    for fmt in ("%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    raise ValueError(f"Unparseable InvoiceDate: {raw!r}")


def _is_non_product_sku(code: str) -> bool:
    u = code.strip().upper()
    if not u:
        return True
    if u in NON_PRODUCT_SKUS:
        return True
    return not u[0].isdigit()


def _parse_epoch_days(iso_ts: str) -> float:
    return datetime.strptime(iso_ts, "%Y-%m-%d %H:%M:%S").timestamp() / 86400.0


def build_warehouse(root: Path) -> dict[str, Any]:
    """Build Bronze -> Silver (quarantine/credit/sales) -> Gold snapshots in SQLite."""
    csv_path, csv_sha256, csv_bytes = ensure_dataset(root)
    results_dir = root / RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    db_path = results_dir / WAREHOUSE_FILENAME
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE bronze_erp_lines (
            line_id INTEGER PRIMARY KEY,
            invoice_no TEXT,
            stock_code TEXT,
            description TEXT,
            quantity INTEGER,
            invoice_ts TEXT,
            invoice_date TEXT,
            unit_price REAL,
            line_revenue REAL,
            customer_id TEXT,
            country TEXT,
            is_credit_note INTEGER,
            is_duplicate INTEGER
        );
        CREATE TABLE silver_quarantine (
            line_id INTEGER PRIMARY KEY,
            reason TEXT,
            invoice_no TEXT,
            stock_code TEXT,
            quantity INTEGER,
            unit_price REAL,
            line_revenue REAL,
            customer_id TEXT,
            country TEXT
        );
        CREATE TABLE silver_credit_notes (
            line_id INTEGER PRIMARY KEY,
            invoice_no TEXT,
            stock_code TEXT,
            quantity INTEGER,
            invoice_ts TEXT,
            unit_price REAL,
            line_revenue REAL,
            customer_id TEXT,
            country TEXT
        );
        CREATE TABLE silver_clean_sales (
            line_id INTEGER PRIMARY KEY,
            invoice_no TEXT,
            stock_code TEXT,
            quantity INTEGER,
            invoice_ts TEXT,
            unit_price REAL,
            line_revenue REAL,
            customer_id TEXT,
            country TEXT
        );
        CREATE TABLE gold_customer_snapshots (
            snapshot TEXT,
            cutoff_ts TEXT,
            outcome_end_ts TEXT,
            customer_id TEXT,
            country TEXT,
            last_feature_ts TEXT,
            spend_tier TEXT,
            hist_60d_rev_rate REAL,
            y_repurchase_60d INTEGER,
            PRIMARY KEY (snapshot, customer_id)
        );
        """
    )

    seen_exact: set[tuple[str, str, str, str, str, str, str, str]] = set()
    bronze_batch: list[tuple[Any, ...]] = []
    quar_batch: list[tuple[Any, ...]] = []
    credit_batch: list[tuple[Any, ...]] = []
    sales_batch: list[tuple[Any, ...]] = []

    quar_counts: dict[str, int] = defaultdict(int)
    quar_abs_gbp: dict[str, float] = defaultdict(float)

    # In-memory customer event histories for fast causal snapshot construction
    # cust -> list of (ts_str, epoch_days, invoice_no, stock_code, qty, rev, is_credit, country)
    cust_sales_events: dict[str, list[tuple[str, float, str, str, int, float, str]]] = defaultdict(list)
    cust_credit_events: dict[str, list[tuple[str, float, str, float]]] = defaultdict(list)

    # Anti-pattern: full-table unguarded RFM across ENTIRE 12-month dataset
    leak_inv: dict[str, set[str]] = defaultdict(set)
    leak_rev: dict[str, float] = defaultdict(float)
    leak_last: dict[str, float] = {}
    leak_first: dict[str, float] = {}
    max_global_ts = ""

    raw_gross_positive_gbp = 0.0
    raw_net_all_gbp = 0.0

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for line_id, row in enumerate(reader, start=1):
            inv = (row.get("InvoiceNo") or "").strip()
            code = (row.get("StockCode") or "").strip()
            desc = (row.get("Description") or "").strip()
            qty_s = (row.get("Quantity") or "0").strip()
            dt_s = (row.get("InvoiceDate") or "").strip()
            price_s = (row.get("UnitPrice") or "0").strip()
            cid = (row.get("CustomerID") or "").strip()
            if cid.endswith(".0"):
                cid = cid[:-2]
            country = (row.get("Country") or "").strip() or "Unknown"

            qty = int(float(qty_s)) if qty_s else 0
            price = float(price_s) if price_s else 0.0
            ts_iso = _parse_us_dt(dt_s)
            d_iso = ts_iso[:10]
            rev = round(qty * price, 4)
            is_credit = 1 if inv.upper().startswith("C") else 0

            if ts_iso > max_global_ts:
                max_global_ts = ts_iso

            if rev > 0:
                raw_gross_positive_gbp += rev
            raw_net_all_gbp += rev

            dedup_key = (inv, code, desc, qty_s, dt_s, price_s, cid, country)
            is_dup = 1 if dedup_key in seen_exact else 0
            if not is_dup:
                seen_exact.add(dedup_key)

            bronze_batch.append(
                (line_id, inv, code, desc, qty, ts_iso, d_iso, price, rev, cid, country, is_credit, is_dup)
            )

            # Explicit priority-ordered quarantine rules
            reason: str | None = None
            if not cid:
                reason = "MISSING_CUSTOMER_ID"
            elif is_dup:
                reason = "EXACT_DUPLICATE"
            elif _is_non_product_sku(code):
                reason = "NON_PRODUCT_SKU"
            elif price <= 0.0 or (qty <= 0 and not is_credit) or (qty >= 0 and is_credit):
                reason = "NON_POSITIVE_PRICE_OR_ADJ"

            if reason is not None:
                quar_counts[reason] += 1
                quar_abs_gbp[reason] += abs(rev)
                quar_batch.append((line_id, reason, inv, code, qty, price, rev, cid, country))
            elif is_credit:
                credit_batch.append((line_id, inv, code, qty, ts_iso, price, rev, cid, country))
                ep = _parse_epoch_days(ts_iso)
                cust_credit_events[cid].append((ts_iso, ep, inv, rev))
            else:
                sales_batch.append((line_id, inv, code, qty, ts_iso, price, rev, cid, country))
                ep = _parse_epoch_days(ts_iso)
                cust_sales_events[cid].append((ts_iso, ep, inv, code, qty, rev, country))
                leak_inv[cid].add(inv)
                leak_rev[cid] += rev
                if cid not in leak_last or ep > leak_last[cid]:
                    leak_last[cid] = ep
                if cid not in leak_first or ep < leak_first[cid]:
                    leak_first[cid] = ep

            if len(bronze_batch) >= 25_000:
                cur.executemany("INSERT INTO bronze_erp_lines VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", bronze_batch)
                bronze_batch.clear()
            if len(quar_batch) >= 10_000:
                cur.executemany("INSERT INTO silver_quarantine VALUES (?,?,?,?,?,?,?,?,?)", quar_batch)
                quar_batch.clear()
            if len(credit_batch) >= 10_000:
                cur.executemany("INSERT INTO silver_credit_notes VALUES (?,?,?,?,?,?,?,?,?)", credit_batch)
                credit_batch.clear()
            if len(sales_batch) >= 25_000:
                cur.executemany("INSERT INTO silver_clean_sales VALUES (?,?,?,?,?,?,?,?,?)", sales_batch)
                sales_batch.clear()

    if bronze_batch:
        cur.executemany("INSERT INTO bronze_erp_lines VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", bronze_batch)
    if quar_batch:
        cur.executemany("INSERT INTO silver_quarantine VALUES (?,?,?,?,?,?,?,?,?)", quar_batch)
    if credit_batch:
        cur.executemany("INSERT INTO silver_credit_notes VALUES (?,?,?,?,?,?,?,?,?)", credit_batch)
    if sales_batch:
        cur.executemany("INSERT INTO silver_clean_sales VALUES (?,?,?,?,?,?,?,?,?)", sales_batch)
    con.commit()

    # Build strictly causal rolling-origin snapshots
    global_max_ep = _parse_epoch_days(max_global_ts)
    snap_data: dict[str, dict[str, Any]] = {}
    gold_rows: list[tuple[Any, ...]] = []
    train_monetary_vals: list[float] = []
    train_rev_rates: list[float] = []

    raw_snap_records: dict[str, list[dict[str, Any]]] = {}
    for snap_name, cutoff_ts, outcome_end_ts in SNAPSHOTS:
        cutoff_ep = _parse_epoch_days(cutoff_ts)
        end_ep = _parse_epoch_days(outcome_end_ts)
        recs: list[dict[str, Any]] = []

        for cid, evs in cust_sales_events.items():
            # Strictly causal split: features < cutoff_ep, outcome in [cutoff_ep, end_ep)
            past = [e for e in evs if e[1] < cutoff_ep]
            if not past:
                continue
            future_any = any(cutoff_ep <= e[1] < end_ep for e in evs)
            y = 1 if future_any else 0

            inv_rev: dict[str, float] = defaultdict(float)
            inv_skus: dict[str, set[str]] = defaultdict(set)
            inv_ep: dict[str, float] = {}
            all_skus: set[str] = set()
            total_units = 0
            gross_gbp = 0.0
            last_ep = -1.0
            first_ep = 1e18
            last_ts = ""
            country = past[-1][6]
            price_sum = 0.0

            for ts_s, ep, inv, code, qty, rev, ctry in past:
                inv_rev[inv] += rev
                inv_skus[inv].add(code)
                if inv not in inv_ep or ep > inv_ep[inv]:
                    inv_ep[inv] = ep
                all_skus.add(code)
                total_units += qty
                gross_gbp += rev
                price_sum += rev
                if ep > last_ep:
                    last_ep = ep
                    last_ts = ts_s
                    country = ctry
                if ep < first_ep:
                    first_ep = ep

            # Past credit notes strictly < cutoff_ep
            past_cr = [c for c in cust_credit_events.get(cid, ()) if c[1] < cutoff_ep]
            cancel_invs = {c[2] for c in past_cr}
            cancel_gbp = sum(c[3] for c in past_cr)  # negative

            inv_count = len(inv_rev)
            recency_days = max(0.0, cutoff_ep - last_ep)
            tenure_days = max(0.0, cutoff_ep - first_ep)
            net_gbp = gross_gbp + cancel_gbp
            aov = gross_gbp / max(1, inv_count)
            max_ov = max(inv_rev.values())
            avg_basket_skus = sum(len(s) for s in inv_skus.values()) / max(1, inv_count)
            avg_unit_price = price_sum / max(1, total_units)
            orders_30 = sum(1 for ep in inv_ep.values() if (cutoff_ep - ep) <= 30.0)
            orders_60 = sum(1 for ep in inv_ep.values() if (cutoff_ep - ep) <= 60.0)
            spend_60 = sum(inv_rev[iv] for iv, ep in inv_ep.items() if (cutoff_ep - ep) <= 60.0)
            spend_60_ratio = spend_60 / max(1.0, gross_gbp)
            if inv_count >= 2:
                inter_days = max(0.0, (last_ep - first_ep) / (inv_count - 1))
            else:
                inter_days = recency_days
            cancel_ratio = min(2.0, abs(cancel_gbp) / max(1.0, gross_gbp))
            is_intl = 0.0 if country == "United Kingdom" else 1.0

            feats = [
                recency_days,
                tenure_days,
                float(inv_count),
                net_gbp,
                gross_gbp,
                aov,
                max_ov,
                float(total_units),
                float(len(all_skus)),
                avg_basket_skus,
                avg_unit_price,
                float(orders_30),
                float(orders_60),
                spend_60_ratio,
                inter_days,
                float(len(cancel_invs)),
                cancel_ratio,
                is_intl,
            ]
            # Anti-pattern leaky features (full 12-month table, ignores cutoff!)
            leak_feats = [
                max(0.0, global_max_ep - leak_last[cid]),
                float(len(leak_inv[cid])),
                leak_rev[cid],
            ]
            rev_rate_60d = max(0.0, net_gbp / max(1.0, tenure_days / 60.0))
            recs.append(
                {
                    "customer_id": cid,
                    "country": country,
                    "is_intl": int(is_intl),
                    "last_feature_ts": last_ts,
                    "cutoff_ts": cutoff_ts,
                    "outcome_end_ts": outcome_end_ts,
                    "features": feats,
                    "leak_features": leak_feats,
                    "monetary_net_gbp": net_gbp,
                    "rev_rate_60d_raw": rev_rate_60d,
                    "y": y,
                }
            )
            if snap_name in ("train_1", "train_2"):
                train_monetary_vals.append(net_gbp)
                train_rev_rates.append(rev_rate_60d)

        raw_snap_records[snap_name] = recs

    q1_cut, q2_cut, q3_cut = [float(v) for v in np.quantile(train_monetary_vals, [0.25, 0.50, 0.75])]
    rev_rate_cap = float(np.quantile(train_rev_rates, 0.95))

    def _tier(val: float) -> str:
        if val <= q1_cut:
            return "Q1_Micro"
        if val <= q2_cut:
            return "Q2_Small"
        if val <= q3_cut:
            return "Q3_Mid"
        return "Q4_VIP"

    for snap_name, cutoff_ts, outcome_end_ts in SNAPSHOTS:
        recs = raw_snap_records[snap_name]
        X = np.asarray([r["features"] for r in recs], dtype=np.float64)
        X_leak = np.asarray([r["leak_features"] for r in recs], dtype=np.float64)
        y = np.asarray([r["y"] for r in recs], dtype=np.int64)
        tiers = [_tier(r["monetary_net_gbp"]) for r in recs]
        is_intl = np.asarray([r["is_intl"] for r in recs], dtype=np.int64)
        capped_rev = np.asarray([min(rev_rate_cap, r["rev_rate_60d_raw"]) for r in recs], dtype=np.float64)
        cids = [r["customer_id"] for r in recs]
        countries = [r["country"] for r in recs]

        for r, tier, cap_v in zip(recs, tiers, capped_rev):
            gold_rows.append(
                (snap_name, cutoff_ts, outcome_end_ts, r["customer_id"], r["country"], r["last_feature_ts"], tier, float(cap_v), r["y"])
            )

        snap_data[snap_name] = {
            "X": X,
            "X_leak": X_leak,
            "y": y,
            "tiers": tiers,
            "is_intl": is_intl,
            "capped_60d_rev": capped_rev,
            "customer_ids": cids,
            "countries": countries,
            "cutoff_ts": cutoff_ts,
            "outcome_end_ts": outcome_end_ts,
        }

    cur.executemany("INSERT INTO gold_customer_snapshots VALUES (?,?,?,?,?,?,?,?,?)", gold_rows)
    con.commit()

    # Run 8 automated SQL integrity assertions
    bronze_count = cur.execute("SELECT COUNT(*) FROM bronze_erp_lines").fetchone()[0]
    min_d, max_d, n_countries = cur.execute(
        "SELECT MIN(invoice_date), MAX(invoice_date), COUNT(DISTINCT country) FROM bronze_erp_lines"
    ).fetchone()
    q_miss = cur.execute("SELECT COUNT(*) FROM silver_quarantine WHERE reason='MISSING_CUSTOMER_ID'").fetchone()[0]
    q_dup = cur.execute("SELECT COUNT(*) FROM silver_quarantine WHERE reason='EXACT_DUPLICATE'").fetchone()[0]
    q_nonprod = cur.execute("SELECT COUNT(*) FROM silver_quarantine WHERE reason='NON_PRODUCT_SKU'").fetchone()[0]
    q_price = cur.execute("SELECT COUNT(*) FROM silver_quarantine WHERE reason='NON_POSITIVE_PRICE_OR_ADJ'").fetchone()[0]
    credit_count, credit_gbp = cur.execute(
        "SELECT COUNT(*), COALESCE(SUM(line_revenue), 0.0) FROM silver_credit_notes"
    ).fetchone()
    clean_count, clean_gross_gbp, clean_customers, clean_invoices = cur.execute(
        "SELECT COUNT(*), COALESCE(SUM(line_revenue), 0.0), COUNT(DISTINCT customer_id), COUNT(DISTINCT invoice_no) FROM silver_clean_sales"
    ).fetchone()
    leak_violations = cur.execute(
        "SELECT COUNT(*) FROM gold_customer_snapshots WHERE last_feature_ts >= cutoff_ts"
    ).fetchone()[0]
    test_max_outcome = cur.execute(
        "SELECT MAX(outcome_end_ts) FROM gold_customer_snapshots WHERE snapshot='test'"
    ).fetchone()[0]
    top_countries = cur.execute(
        """
        SELECT country, COUNT(DISTINCT customer_id) AS custs, ROUND(SUM(line_revenue), 2) AS rev
        FROM silver_clean_sales
        GROUP BY country ORDER BY rev DESC LIMIT 8
        """
    ).fetchall()
    con.close()

    clean_net_gbp = clean_gross_gbp + credit_gbp
    gross_vs_net_gap_pct = (raw_gross_positive_gbp - clean_net_gbp) / max(1.0, raw_gross_positive_gbp) * 100.0

    assertions = [
        {"name": "bronze_raw_lines_541909", "value": int(bronze_count), "passed": bronze_count == 541_909},
        {"name": "date_span_2010_12_to_2011_12", "value": f"{min_d} -> {max_d}", "passed": min_d == "2010-12-01" and max_d == "2011-12-09"},
        {"name": "missing_customer_id_quarantined", "value": int(q_miss), "passed": q_miss > 130_000},
        {"name": "exact_duplicates_quarantined", "value": int(q_dup), "passed": q_dup > 4_000},
        {"name": "non_product_skus_quarantined", "value": int(q_nonprod), "passed": q_nonprod > 1_000},
        {"name": "credit_notes_isolated_gt_8000", "value": int(credit_count), "passed": credit_count > 8_000},
        {"name": "zero_temporal_leakage_in_gold", "value": int(leak_violations), "passed": leak_violations == 0},
        {
            "name": "zero_right_censoring_test_window",
            "value": f"end={test_max_outcome[:10]} <= {max_d} ({n_countries} countries)",
            "passed": test_max_outcome[:10] <= max_d and n_countries >= 37,
        },
    ]

    summary = {
        "bronze_raw_lines": int(bronze_count),
        "min_date": min_d,
        "max_date": max_d,
        "countries_count": int(n_countries),
        "csv_sha256": csv_sha256,
        "csv_bytes": int(csv_bytes),
        "quarantine_counts": {k: int(v) for k, v in sorted(quar_counts.items())},
        "quarantine_total_rows": int(q_miss + q_dup + q_nonprod + q_price),
        "quarantine_abs_gbp": {k: round(float(v), 2) for k, v in sorted(quar_abs_gbp.items())},
        "credit_notes_rows": int(credit_count),
        "credit_notes_gbp": round(float(credit_gbp), 2),
        "clean_sales_rows": int(clean_count),
        "clean_unique_customers": int(clean_customers),
        "clean_unique_invoices": int(clean_invoices),
        "raw_gross_positive_gbp": round(float(raw_gross_positive_gbp), 2),
        "raw_net_all_gbp": round(float(raw_net_all_gbp), 2),
        "clean_gross_gbp": round(float(clean_gross_gbp), 2),
        "clean_net_gbp": round(float(clean_net_gbp), 2),
        "gross_vs_clean_net_gap_pct": round(float(gross_vs_net_gap_pct), 2),
        "tier_cutoffs_gbp": [round(q1_cut, 2), round(q2_cut, 2), round(q3_cut, 2)],
        "rev_rate_60d_p95_cap_gbp": round(float(rev_rate_cap), 2),
        "top_countries": [{"country": c, "customers": int(cu), "gross_gbp": float(rv)} for c, cu, rv in top_countries],
        "feature_names": list(ERP_FEATURES),
        "snapshots": {
            k: {
                "rows": int(len(v["y"])),
                "repurchase_pos": int(v["y"].sum()),
                "repurchase_pct": round(float(v["y"].mean() * 100.0), 2),
                "churn_pct": round(float((1.0 - v["y"].mean()) * 100.0), 2),
                "uk_rows": int((v["is_intl"] == 0).sum()),
                "intl_rows": int((v["is_intl"] == 1).sum()),
                "cutoff_ts": v["cutoff_ts"],
                "outcome_end_ts": v["outcome_end_ts"],
            }
            for k, v in snap_data.items()
        },
    }

    return {"summary": summary, "sql_assertions": assertions, "snapshots": snap_data, "warehouse_path": str(db_path)}
