"""Persistent Order Idempotency Ledger preventing duplicate clinical/portal submissions."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from services.common.schemas import PortalOrderReceipt


class OrderIdempotencyLedger:
    """SQLite-backed idempotency ledger (drop-in compatible with PostgreSQL in prod)."""

    def __init__(self, db_path: str | Path = "data/order_ledger.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS order_receipts (
                    idempotency_key TEXT PRIMARY KEY,
                    pathway_id      TEXT NOT NULL,
                    patient_id      TEXT NOT NULL,
                    portal          TEXT NOT NULL,
                    order_type      TEXT NOT NULL,
                    confirmation_id TEXT NOT NULL,
                    receipt_json    TEXT NOT NULL,
                    created_at      TEXT NOT NULL
                )
                """
            )

    def get(self, idempotency_key: str) -> PortalOrderReceipt | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM order_receipts WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        return PortalOrderReceipt.model_validate_json(row[0])

    def record(self, pathway_id: str, receipt: PortalOrderReceipt) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO order_receipts (
                    idempotency_key, pathway_id, patient_id, portal,
                    order_type, confirmation_id, receipt_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.idempotency_key,
                    pathway_id,
                    receipt.patient_id,
                    receipt.portal,
                    receipt.order_type,
                    receipt.confirmation_id,
                    receipt.model_dump_json(),
                    receipt.executed_at.isoformat(),
                ),
            )

    def count_for_pathway(self, pathway_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM order_receipts WHERE pathway_id = ?",
                (pathway_id,),
            ).fetchone()
        return int(row[0]) if row else 0

    def list_all(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT receipt_json FROM order_receipts ORDER BY created_at"
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def purge_patient(self, patient_id: str) -> int:
        """Delete patient-linked order receipts during HIPAA privacy erasure."""
        with self._connect() as conn:
            return int(
                conn.execute(
                    "DELETE FROM order_receipts WHERE patient_id = ?", (patient_id,)
                ).rowcount
            )
