"""Production PostgreSQL 16 + pgvector Bi-Temporal Clinical Memory Adapter.

Provides full API parity with `BiTemporalClinicalMemory` (SQLite local/CI backend)
so `CAREBRIDGE_BACKEND=docker|prod` uses ACID PostgreSQL + pgvector while zero-daemon
local tests run identically on SQLite.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from services.common.config import Settings
from services.common.schemas import MedicationBottleObservation, MedReconciliationDelta
from services.memory_events.bitemporal_kg import (
    BiTemporalClinicalMemory,
    ConsolidationReport,
    HIPAAErasureReceipt,
    UpsertResult,
    embed_clinical_text,
)

_SCHEMA_SQL_PATH = Path(__file__).with_name("postgres_schema.sql")


class PostgresBiTemporalMemory:
    """PostgreSQL 16 + pgvector adapter enforcing the same bi-temporal & HIPAA invariants."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self._psycopg: Any = None

    def _get_psycopg(self) -> Any:
        if self._psycopg is None:
            import psycopg  # type: ignore[import-not-found]
            from psycopg.rows import dict_row  # type: ignore[import-not-found]

            self._psycopg = (psycopg, dict_row)
        return self._psycopg

    def _connect(self) -> Any:
        psycopg, dict_row = self._get_psycopg()
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def init_schema(self) -> None:
        ddl = _SCHEMA_SQL_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.execute(ddl)

    def upsert_fact(
        self,
        *,
        patient_id: str,
        subject_id: str,
        predicate: str,
        object_value: dict[str, Any],
        source_event_id: str,
        valid_from: datetime,
        ingested_at: datetime | None = None,
        is_single_valued: bool = True,
        confidence: float = 1.0,
        expires_at: datetime | None = None,
        retention_class: Literal["PII_ERASABLE", "HIPAA_STATUTORY_LOCK"] = "PII_ERASABLE",
    ) -> UpsertResult:
        now = ingested_at or datetime.now(UTC)
        new_id = str(uuid.uuid4())
        superseded_id: str | None = None
        with self._connect() as conn:
            if is_single_valued:
                active = conn.execute(
                    """
                    SELECT edge_id FROM policy_med_kg_edges
                    WHERE patient_id = %s AND subject_id = %s AND predicate = %s
                      AND is_single_valued = TRUE
                      AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                    FOR UPDATE
                    """,
                    (patient_id, subject_id, predicate),
                ).fetchone()
                if active is not None:
                    superseded_id = str(active["edge_id"])
                    # Close active edge first so uq_active_single_fact allows the new insert;
                    # link superseded_by AFTER inserting new_id to satisfy the self-FK atomically.
                    conn.execute(
                        """
                        UPDATE policy_med_kg_edges
                        SET valid_to = %s, invalidated_at = %s
                        WHERE edge_id = %s
                        """,
                        (valid_from, now, superseded_id),
                    )
            conn.execute(
                """
                INSERT INTO policy_med_kg_edges (
                    edge_id, patient_id, subject_id, predicate, object_json,
                    is_single_valued, confidence, source_event_id,
                    valid_from, valid_to, ingested_at, invalidated_at, superseded_by,
                    expires_at, salience_score, last_accessed_at, retention_class, tombstoned_at
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, NULL, %s, NULL, NULL, %s, 1.0, %s, %s, NULL)
                """,
                (
                    new_id,
                    patient_id,
                    subject_id,
                    predicate,
                    json.dumps(object_value, sort_keys=True),
                    is_single_valued,
                    confidence,
                    source_event_id,
                    valid_from,
                    now,
                    expires_at,
                    now,
                    retention_class,
                ),
            )
            if superseded_id is not None:
                conn.execute(
                    """
                    UPDATE policy_med_kg_edges
                    SET superseded_by = %s
                    WHERE edge_id = %s
                    """,
                    (new_id, superseded_id),
                )
        return UpsertResult(new_id, superseded_id, superseded_id is not None)

    def query_as_of(
        self,
        patient_id: str,
        *,
        world_time: datetime,
        system_time: datetime | None = None,
        predicate: str | None = None,
        subject_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = [
            """
            SELECT * FROM policy_med_kg_edges
            WHERE patient_id = %s AND tombstoned_at IS NULL
              AND valid_from <= %s
              AND (valid_to IS NULL OR valid_to > %s)
              AND (expires_at IS NULL OR expires_at > %s)
            """
        ]
        params: list[Any] = [patient_id, world_time, world_time, world_time]
        if system_time is not None:
            sql.append("AND ingested_at <= %s AND (invalidated_at IS NULL OR invalidated_at > %s)")
            params.extend([system_time, system_time])
        if predicate is not None:
            sql.append("AND predicate = %s")
            params.append(predicate)
        if subject_id is not None:
            sql.append("AND subject_id = %s")
            params.append(subject_id)
        sql.append("ORDER BY valid_from DESC")
        with self._connect() as conn:
            rows = conn.execute(" ".join(sql), params).fetchall()
        return [
            {
                "edge_id": str(r["edge_id"]),
                "patient_id": r["patient_id"],
                "subject_id": r["subject_id"],
                "predicate": r["predicate"],
                "object": r["object_json"],
                "valid_from": r["valid_from"].isoformat(),
                "valid_to": r["valid_to"].isoformat() if r["valid_to"] else None,
                "ingested_at": r["ingested_at"].isoformat(),
                "invalidated_at": r["invalidated_at"].isoformat() if r["invalidated_at"] else None,
                "superseded_by": str(r["superseded_by"]) if r["superseded_by"] else None,
                "retention_class": r["retention_class"],
            }
            for r in rows
        ]

    def add_episodic_memory(
        self,
        *,
        patient_id: str,
        category: str,
        content_text: str,
        metadata: dict[str, Any] | None = None,
        salience_score: float = 1.0,
        created_at: datetime | None = None,
        expires_at: datetime | None = None,
    ) -> str:
        mem_id = str(uuid.uuid4())
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in embed_clinical_text(content_text)) + "]"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_memories (
                    memory_id, patient_id, category, content_text, metadata_json,
                    embedding, salience_score, created_at, expires_at, archived
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector, %s, %s, %s, FALSE)
                """,
                (
                    mem_id,
                    patient_id,
                    category,
                    content_text,
                    json.dumps(metadata or {}),
                    vec_literal,
                    salience_score,
                    created_at or datetime.now(UTC),
                    expires_at,
                ),
            )
        return mem_id

    def reconcile_pill_bottle(
        self,
        patient_id: str,
        observation: MedicationBottleObservation,
        *,
        now: datetime | None = None,
    ) -> MedReconciliationDelta:
        ts = now or datetime.now(UTC)
        rx_subject = f"rxnorm:{observation.rxnorm_ingredient.lower()}"
        active = self.query_as_of(
            patient_id, world_time=ts, predicate="active_medication_order", subject_id=rx_subject
        )
        if not active:
            return MedReconciliationDelta(
                patient_id=patient_id,
                rxnorm_ingredient=observation.rxnorm_ingredient,
                status="UNORDERED_DRUG",
                observed_dose_mg=observation.dose_mg,
                clinical_risk_note=f"Unordered drug {observation.drug_display_name} observed on camera.",
                requires_clinician_escalation=True,
            )
        active_dose = float(active[0]["object"]["dose_mg"])
        if abs(active_dose - observation.dose_mg) > 0.01:
            return MedReconciliationDelta(
                patient_id=patient_id,
                rxnorm_ingredient=observation.rxnorm_ingredient,
                status="STALE_BOTTLE_DOSE_CONFLICT",
                observed_dose_mg=observation.dose_mg,
                active_dose_mg=active_dose,
                clinical_risk_note=f"Bottle shows {observation.dose_mg}mg vs active order {active_dose}mg.",
                requires_clinician_escalation=True,
            )
        return MedReconciliationDelta(
            patient_id=patient_id,
            rxnorm_ingredient=observation.rxnorm_ingredient,
            status="MATCH",
            observed_dose_mg=observation.dose_mg,
            active_dose_mg=active_dose,
            clinical_risk_note="Physical bottle matches active discharge medication order.",
            requires_clinician_escalation=False,
        )

    def hipaa_dual_retention_erase(
        self, patient_id: str, *, reason: str = "patient_privacy_revocation"
    ) -> HIPAAErasureReceipt:
        now = datetime.now(UTC)
        pseudonym = (
            "HIPAA-PSEUDO-"
            + hashlib.sha256(f"hipaa-statutory:{patient_id}".encode()).hexdigest()[:12].upper()
        )
        retention_until = now + timedelta(days=365 * 6)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE policy_med_kg_edges
                SET tombstoned_at = %s, object_json = '{"redacted": true}'::jsonb
                WHERE patient_id = %s AND retention_class = 'HIPAA_STATUTORY_LOCK'
                """,
                (now, patient_id),
            )
            purged_kg = conn.execute(
                "DELETE FROM policy_med_kg_edges WHERE patient_id = %s AND retention_class = 'PII_ERASABLE'",
                (patient_id,),
            ).rowcount
            purged_ep = conn.execute(
                "DELETE FROM episodic_memories WHERE patient_id = %s",
                (patient_id,),
            ).rowcount
            purged_media = conn.execute(
                "DELETE FROM patient_media_blobs WHERE patient_id = %s",
                (patient_id,),
            ).rowcount
            conn.execute("DELETE FROM procedural_playbooks WHERE patient_id = %s", (patient_id,))
            conn.execute(
                """
                INSERT INTO hipaa_statutory_tombstones (
                    patient_pseudonym, action_type, clinical_summary, retention_until, created_at
                ) VALUES (%s, 'HIPAA_ERASURE_AUDIT', %s, %s, %s)
                """,
                (
                    pseudonym,
                    f"reason={reason}|purged_kg={purged_kg}|purged_ep={purged_ep}|purged_media={purged_media}",
                    retention_until,
                    now,
                ),
            )
            tomb_row = conn.execute(
                "SELECT COUNT(*) AS c FROM hipaa_statutory_tombstones WHERE patient_pseudonym = %s",
                (pseudonym,),
            ).fetchone()
            tomb_count = int(tomb_row["c"]) if tomb_row else 1
        return HIPAAErasureReceipt(
            patient_id, pseudonym, purged_kg, purged_ep, purged_media, tomb_count, now
        )

    def store_media_blob(self, patient_id: str, media_kind: str, payload: bytes) -> str:
        blob_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patient_media_blobs (blob_id, patient_id, media_kind, payload_bytes, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (blob_id, patient_id, media_kind, payload, datetime.now(UTC)),
            )
        return blob_id

    def search_episodic(
        self, patient_id: str, query: str, *, top_k: int = 5
    ) -> list[dict[str, Any]]:
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in embed_clinical_text(query)) + "]"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, category, content_text, metadata_json, salience_score, created_at,
                       (1.0 - (embedding <=> %s::vector)) * (0.7 + 0.3 * salience_score) AS score
                FROM episodic_memories
                WHERE patient_id = %s AND archived = FALSE
                ORDER BY score DESC
                LIMIT %s
                """,
                (vec_literal, patient_id, top_k),
            ).fetchall()
        return [
            {
                "memory_id": str(r["memory_id"]),
                "category": r["category"],
                "content_text": r["content_text"],
                "metadata": r["metadata_json"],
                "score": round(float(r["score"]), 4),
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]

    def count_active_single_valued_conflicts(self, patient_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS c FROM (
                    SELECT subject_id, predicate, COUNT(*) AS cnt
                    FROM policy_med_kg_edges
                    WHERE patient_id = %s AND is_single_valued = TRUE
                      AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                    GROUP BY subject_id, predicate
                    HAVING COUNT(*) > 1
                ) sub
                """,
                (patient_id,),
            ).fetchone()
        return int(row["c"]) if row else 0

    def sweep_ttl_and_consolidate(self, now: datetime | None = None) -> ConsolidationReport:
        import math

        ts = now or datetime.now(UTC)
        expired_ttl = 0
        decayed = 0
        archived = 0
        playbooks_upserted = 0
        with self._connect() as conn:
            expired_ttl = conn.execute(
                """
                UPDATE policy_med_kg_edges
                SET valid_to = COALESCE(valid_to, expires_at),
                    invalidated_at = COALESCE(invalidated_at, %s)
                WHERE expires_at IS NOT NULL AND expires_at <= %s
                  AND valid_to IS NULL AND tombstoned_at IS NULL
                """,
                (ts, ts),
            ).rowcount
            rows = conn.execute(
                "SELECT memory_id, patient_id, category, content_text, salience_score, created_at "
                "FROM episodic_memories WHERE archived = FALSE"
            ).fetchall()
            grouped: dict[tuple[str, str], list[str]] = {}
            for r in rows:
                age_days = max(0.0, (ts - r["created_at"]).total_seconds() / 86400.0)
                new_sal = round(float(r["salience_score"]) * math.exp(-0.08 * age_days), 4)
                is_arch = new_sal < 0.25
                conn.execute(
                    "UPDATE episodic_memories SET salience_score = %s, archived = %s WHERE memory_id = %s",
                    (new_sal, is_arch, r["memory_id"]),
                )
                decayed += 1
                archived += int(is_arch)
                grouped.setdefault((r["patient_id"], r["category"]), []).append(r["content_text"])

            for (pid, cat), texts in grouped.items():
                if len(texts) >= 2:
                    summary = (
                        f"Consolidated {cat} playbook ({len(texts)} episodes): {texts[-1][:180]}"
                    )
                    conn.execute(
                        """
                        INSERT INTO procedural_playbooks (
                            patient_id, pattern_key, summary_text, evidence_count, success_rate, updated_at
                        ) VALUES (%s, %s, %s, %s, 1.0, %s)
                        ON CONFLICT (patient_id, pattern_key) DO UPDATE SET
                            summary_text = EXCLUDED.summary_text,
                            evidence_count = EXCLUDED.evidence_count,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (pid, cat, summary, len(texts), ts),
                    )
                    playbooks_upserted += 1
        return ConsolidationReport(expired_ttl, decayed, archived, playbooks_upserted)

    def get_procedural_playbooks(self, patient_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT pattern_key, summary_text, evidence_count, success_rate, updated_at "
                "FROM procedural_playbooks WHERE patient_id = %s ORDER BY evidence_count DESC",
                (patient_id,),
            ).fetchall()
        return [
            {
                "pattern_key": r["pattern_key"],
                "summary_text": r["summary_text"],
                "evidence_count": r["evidence_count"],
                "success_rate": r["success_rate"],
                "updated_at": r["updated_at"].isoformat(),
            }
            for r in rows
        ]

    def count_residual_pii(self, patient_id: str) -> dict[str, int]:
        with self._connect() as conn:
            kg = conn.execute(
                "SELECT COUNT(*) AS c FROM policy_med_kg_edges WHERE patient_id = %s AND tombstoned_at IS NULL",
                (patient_id,),
            ).fetchone()["c"]
            ep = conn.execute(
                "SELECT COUNT(*) AS c FROM episodic_memories WHERE patient_id = %s",
                (patient_id,),
            ).fetchone()["c"]
            med = conn.execute(
                "SELECT COUNT(*) AS c FROM patient_media_blobs WHERE patient_id = %s",
                (patient_id,),
            ).fetchone()["c"]
        return {"active_kg_edges": int(kg), "episodic_memories": int(ep), "media_blobs": int(med)}

    def list_patients_with_refill_gap(
        self, *, max_days_remaining: int = 3, now: datetime | None = None
    ) -> list[dict[str, Any]]:
        ts = now or datetime.now(UTC)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT patient_id, subject_id, object_json
                FROM policy_med_kg_edges
                WHERE predicate = 'active_medication_order'
                  AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                  AND (expires_at IS NULL OR expires_at > %s)
                """,
                (ts,),
            ).fetchall()
        hits: list[dict[str, Any]] = []
        for r in rows:
            obj = r["object_json"]
            rem = obj.get("days_supply_remaining")
            if rem is not None and int(rem) <= max_days_remaining:
                hits.append(
                    {
                        "patient_id": r["patient_id"],
                        "rxnorm": r["subject_id"].removeprefix("rxnorm:"),
                        "drug": obj.get("drug_name", r["subject_id"]),
                        "dose_mg": obj.get("dose_mg"),
                        "days_supply_remaining": int(rem),
                    }
                )
        return hits


def create_memory_store(
    settings: Settings,
) -> BiTemporalClinicalMemory | PostgresBiTemporalMemory:
    """Factory selecting PostgreSQL+pgvector in docker/prod or SQLite locally."""
    if settings.carebridge_backend in ("docker", "prod"):
        pg = PostgresBiTemporalMemory(settings.database_url)
        try:
            pg.init_schema()
            return pg
        except Exception:
            # Fail-open only in dev/local; fail-closed in prod
            if settings.carebridge_env == "prod":
                raise
    return BiTemporalClinicalMemory(settings.sqlite_path)
