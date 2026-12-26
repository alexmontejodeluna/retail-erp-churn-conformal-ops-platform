"""Append-only SQLite SHA-256 hash-chained audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLedger:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _init(self) -> None:
        con = sqlite3.connect(self.db_path)
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger_events (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_ts TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL
            )
            """
        )
        con.commit()
        con.close()

    def reset(self) -> None:
        if self.db_path.exists():
            self.db_path.unlink()
        self._init()

    @staticmethod
    def _digest(seq_id: int, event_ts: str, event_type: str, payload_json: str, prev_hash: str) -> str:
        raw = f"{seq_id}|{event_ts}|{event_type}|{payload_json}|{prev_hash}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def append(self, event_type: str, payload: dict[str, Any]) -> str:
        con = sqlite3.connect(self.db_path)
        row = con.execute("SELECT seq_id, event_hash FROM ledger_events ORDER BY seq_id DESC LIMIT 1").fetchone()
        prev_hash = row[1] if row else "GENESIS"
        next_seq = (row[0] + 1) if row else 1
        event_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        ev_hash = self._digest(next_seq, event_ts, event_type, payload_json, prev_hash)
        con.execute(
            "INSERT INTO ledger_events (seq_id, event_ts, event_type, payload_json, prev_hash, event_hash) VALUES (?,?,?,?,?,?)",
            (next_seq, event_ts, event_type, payload_json, prev_hash, ev_hash),
        )
        con.commit()
        con.close()
        return ev_hash

    def verify(self) -> dict[str, Any]:
        con = sqlite3.connect(self.db_path)
        rows = con.execute(
            "SELECT seq_id, event_ts, event_type, payload_json, prev_hash, event_hash FROM ledger_events ORDER BY seq_id ASC"
        ).fetchall()
        con.close()
        expected_prev = "GENESIS"
        for seq_id, event_ts, event_type, payload_json, prev_hash, event_hash in rows:
            if prev_hash != expected_prev:
                return {"valid": False, "rows": len(rows), "broken_seq_id": seq_id, "reason": "prev_hash_mismatch"}
            calc = self._digest(seq_id, event_ts, event_type, payload_json, prev_hash)
            if calc != event_hash:
                return {"valid": False, "rows": len(rows), "broken_seq_id": seq_id, "reason": "event_hash_mismatch"}
            expected_prev = event_hash
        return {"valid": True, "rows": len(rows), "head_hash": expected_prev}
