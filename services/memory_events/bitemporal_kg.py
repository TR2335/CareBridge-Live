"""Graphiti-Style Bi-Temporal Clinical Knowledge Graph & HIPAA Dual-Retention Engine.

Implements:
- Bi-temporal edges: World Time (`valid_from`, `valid_to`) + System Time (`ingested_at`, `invalidated_at`)
- Structural partial unique index preventing conflicting active single-valued clinical orders
- Atomic transactional supersession (`superseded_by` audit chain)
- Point-in-time `as-of` clinical queries (both world-time and system-time)
- Medication Reconciliation against live camera pill-bottle observations
- TTL expiration, Ebbinghaus salience decay, and nightly Procedural Playbook consolidation
- HIPAA Dual-Retention Erasure (hard purge of PII/audio/frames/embeddings while preserving
  pseudonymized 6-year statutory clinical audit tombstones)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

from services.common.schemas import MedicationBottleObservation, MedReconciliationDelta

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

# Lightweight clinical synonym bridge so offline lexical-hash vectors still retrieve key concepts
_CLINICAL_SYNONYM_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("syn_dyspnea", ("dyspnea", "shortness", "breath", "breathless", "orthopnea")),
    ("syn_edema", ("edema", "swelling", "swollen", "ankles", "fluid", "retention")),
    ("syn_syncope", ("syncope", "faint", "fainted", "dizzy", "lightheaded")),
    ("syn_diuretic", ("furosemide", "lasix", "diuretic", "bumetanide", "torsemide")),
    ("syn_hypoglycemia", ("hypoglycemia", "hypoglycemic", "low_sugar", "glucose", "cgm")),
    ("syn_pill_vision", ("bottle", "label", "font", "print", "pill", "tablet")),
]


def compute_hipaa_pseudonym(patient_id: str, secret: str | None = None) -> str:
    """Compute a keyed HMAC-SHA256 HIPAA statutory pseudonym (prevents MRN dictionary reversal)."""
    key = (secret or os.getenv("AUTH_HMAC_SECRET") or "dev-only-insecure-hmac-secret-key").encode(
        "utf-8"
    )
    digest = hmac.new(key, f"hipaa-statutory:{patient_id}".encode(), hashlib.sha256).hexdigest()
    return f"HIPAA-PSEUDO-{digest[:16].upper()}"


def embedding_backend_name() -> str:
    """Report honestly whether an external embedding API or local lexical-hash fallback is active."""
    if os.getenv("EMBEDDING_BASE_URL") and os.getenv("EMBEDDING_API_KEY"):
        return "openai_compat_embeddings"
    return "lexical_hash_synonym_fallback"


def embed_clinical_text(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic 128-dim L2-normalized clinical bag-of-ngrams + synonym-bridged fallback vector.

    Honestly tagged `lexical_hash_synonym_fallback` when no external dense embedding endpoint
    (`EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY`) is configured.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    tok_set = set(tokens)
    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for syn_tag, triggers in _CLINICAL_SYNONYM_GROUPS:
        if any(t in tok_set for t in triggers):
            features.append(syn_tag)
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def synthesize_procedural_playbook(category: str, episode_texts: list[str]) -> str:
    """Synthesize a deduplicated, structured operational playbook from recurring patient episodes."""
    unique_notes: list[str] = []
    seen_norm: set[str] = set()
    for raw in episode_texts:
        cleaned = " ".join(raw.strip().split())
        norm = cleaned.lower()
        if cleaned and norm not in seen_norm:
            seen_norm.add(norm)
            unique_notes.append(cleaned[:140])
    bullet_str = " | ".join(unique_notes[-3:])
    return f"Playbook[{category}] ({len(episode_texts)} episodes): {bullet_str}"


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _from_iso(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


@dataclass(slots=True)
class UpsertResult:
    edge_id: str
    superseded_edge_id: str | None
    conflict_resolved: bool


@dataclass(slots=True)
class ConsolidationReport:
    expired_ttl_edges: int
    decayed_episodes: int
    archived_low_salience: int
    playbooks_upserted: int


@dataclass(slots=True)
class HIPAAErasureReceipt:
    patient_id: str
    patient_pseudonym: str
    purged_kg_pii_edges: int
    purged_episodic_records: int
    purged_media_blobs: int
    preserved_statutory_tombstones: int
    erased_at: datetime


class BiTemporalClinicalMemory:
    """Dual-backend bi-temporal clinical memory store (SQLite local parity with Postgres DDL)."""

    def __init__(self, db_path: str | Path = "data/carebridge_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS policy_med_kg_edges (
                    edge_id          TEXT PRIMARY KEY,
                    patient_id       TEXT NOT NULL,
                    subject_id       TEXT NOT NULL,
                    predicate        TEXT NOT NULL,
                    object_json      TEXT NOT NULL,
                    is_single_valued INTEGER NOT NULL DEFAULT 1,
                    confidence       REAL NOT NULL,
                    source_event_id  TEXT NOT NULL,
                    valid_from       TEXT NOT NULL,
                    valid_to         TEXT,
                    ingested_at      TEXT NOT NULL,
                    invalidated_at   TEXT,
                    superseded_by    TEXT,
                    expires_at       TEXT,
                    salience_score   REAL NOT NULL DEFAULT 1.0,
                    last_accessed_at TEXT NOT NULL,
                    retention_class  TEXT NOT NULL DEFAULT 'PII_ERASABLE',
                    tombstoned_at    TEXT
                );

                CREATE UNIQUE INDEX IF NOT EXISTS uq_active_single_fact
                ON policy_med_kg_edges (patient_id, subject_id, predicate)
                WHERE is_single_valued = 1
                  AND valid_to IS NULL
                  AND invalidated_at IS NULL
                  AND tombstoned_at IS NULL;

                CREATE INDEX IF NOT EXISTS idx_kg_patient_world_time
                ON policy_med_kg_edges (patient_id, predicate, valid_from DESC)
                WHERE tombstoned_at IS NULL;

                CREATE INDEX IF NOT EXISTS idx_kg_expires_at
                ON policy_med_kg_edges (expires_at)
                WHERE expires_at IS NOT NULL AND valid_to IS NULL AND tombstoned_at IS NULL;

                CREATE TABLE IF NOT EXISTS episodic_memories (
                    memory_id       TEXT PRIMARY KEY,
                    patient_id      TEXT NOT NULL,
                    category        TEXT NOT NULL,
                    content_text    TEXT NOT NULL,
                    metadata_json   TEXT NOT NULL,
                    embedding_blob  BLOB NOT NULL,
                    salience_score  REAL NOT NULL DEFAULT 1.0,
                    created_at      TEXT NOT NULL,
                    expires_at      TEXT,
                    archived        INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_episodic_patient_active
                ON episodic_memories (patient_id, archived);

                CREATE TABLE IF NOT EXISTS patient_media_blobs (
                    blob_id         TEXT PRIMARY KEY,
                    patient_id      TEXT NOT NULL,
                    media_kind      TEXT NOT NULL,
                    payload_bytes   BLOB NOT NULL,
                    created_at      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS procedural_playbooks (
                    playbook_id     TEXT PRIMARY KEY,
                    patient_id      TEXT NOT NULL,
                    pattern_key     TEXT NOT NULL,
                    summary_text    TEXT NOT NULL,
                    evidence_count  INTEGER NOT NULL DEFAULT 1,
                    success_rate    REAL NOT NULL DEFAULT 1.0,
                    updated_at      TEXT NOT NULL,
                    UNIQUE (patient_id, pattern_key)
                );

                CREATE TABLE IF NOT EXISTS hipaa_statutory_tombstones (
                    tombstone_id        TEXT PRIMARY KEY,
                    patient_pseudonym   TEXT NOT NULL,
                    action_type         TEXT NOT NULL,
                    clinical_summary    TEXT NOT NULL,
                    retention_until     TEXT NOT NULL,
                    created_at          TEXT NOT NULL
                );
                """
            )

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
        """Atomically insert a bi-temporal fact, superseding any conflicting active edge."""
        now = ingested_at or datetime.now(UTC)
        new_id = str(uuid.uuid4())
        superseded_id: str | None = None

        with self._connect() as conn:
            if is_single_valued:
                active = conn.execute(
                    """
                    SELECT edge_id FROM policy_med_kg_edges
                    WHERE patient_id = ? AND subject_id = ? AND predicate = ?
                      AND is_single_valued = 1
                      AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                    """,
                    (patient_id, subject_id, predicate),
                ).fetchone()
                if active is not None:
                    superseded_id = str(active["edge_id"])
                    conn.execute(
                        """
                        UPDATE policy_med_kg_edges
                        SET valid_to = ?, invalidated_at = ?, superseded_by = ?
                        WHERE edge_id = ?
                        """,
                        (_to_iso(valid_from), _to_iso(now), new_id, superseded_id),
                    )

            conn.execute(
                """
                INSERT INTO policy_med_kg_edges (
                    edge_id, patient_id, subject_id, predicate, object_json,
                    is_single_valued, confidence, source_event_id,
                    valid_from, valid_to, ingested_at, invalidated_at, superseded_by,
                    expires_at, salience_score, last_accessed_at, retention_class, tombstoned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, NULL, ?, 1.0, ?, ?, NULL)
                """,
                (
                    new_id,
                    patient_id,
                    subject_id,
                    predicate,
                    json.dumps(object_value, sort_keys=True),
                    1 if is_single_valued else 0,
                    confidence,
                    source_event_id,
                    _to_iso(valid_from),
                    _to_iso(now),
                    _to_iso(expires_at),
                    _to_iso(now),
                    retention_class,
                ),
            )

        return UpsertResult(
            edge_id=new_id,
            superseded_edge_id=superseded_id,
            conflict_resolved=(superseded_id is not None),
        )

    def query_as_of(
        self,
        patient_id: str,
        *,
        world_time: datetime,
        system_time: datetime | None = None,
        predicate: str | None = None,
        subject_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Bi-temporal point-in-time query: facts valid at `world_time` as known at `system_time`."""
        wt = _to_iso(world_time)
        st = _to_iso(system_time) if system_time is not None else None

        sql = [
            """
            SELECT * FROM policy_med_kg_edges
            WHERE patient_id = ?
              AND tombstoned_at IS NULL
              AND valid_from <= ?
              AND (valid_to IS NULL OR valid_to > ?)
              AND (expires_at IS NULL OR expires_at > ?)
            """
        ]
        params: list[Any] = [patient_id, wt, wt, wt]

        if st is not None:
            sql.append("AND ingested_at <= ? AND (invalidated_at IS NULL OR invalidated_at > ?)")
            params.extend([st, st])
        if predicate is not None:
            sql.append("AND predicate = ?")
            params.append(predicate)
        if subject_id is not None:
            sql.append("AND subject_id = ?")
            params.append(subject_id)

        sql.append("ORDER BY valid_from DESC")
        with self._connect() as conn:
            rows = conn.execute(" ".join(sql), params).fetchall()

        return [
            {
                "edge_id": r["edge_id"],
                "patient_id": r["patient_id"],
                "subject_id": r["subject_id"],
                "predicate": r["predicate"],
                "object": json.loads(r["object_json"]),
                "valid_from": r["valid_from"],
                "valid_to": r["valid_to"],
                "ingested_at": r["ingested_at"],
                "invalidated_at": r["invalidated_at"],
                "superseded_by": r["superseded_by"],
                "expires_at": r["expires_at"],
                "retention_class": r["retention_class"],
            }
            for r in rows
        ]

    def count_active_single_valued_conflicts(self, patient_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT subject_id, predicate, COUNT(*) AS c
                    FROM policy_med_kg_edges
                    WHERE patient_id = ? AND is_single_valued = 1
                      AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                    GROUP BY subject_id, predicate
                    HAVING c > 1
                )
                """,
                (patient_id,),
            ).fetchone()
        return int(row[0]) if row else 0

    def reconcile_pill_bottle(
        self,
        patient_id: str,
        observation: MedicationBottleObservation,
        *,
        now: datetime | None = None,
    ) -> MedReconciliationDelta:
        """Compare physical pill-bottle held on camera against active bi-temporal medication order."""
        ts = now or datetime.now(UTC)
        rx_subject = f"rxnorm:{observation.rxnorm_ingredient.lower()}"
        active = self.query_as_of(
            patient_id,
            world_time=ts,
            predicate="active_medication_order",
            subject_id=rx_subject,
        )
        with self._connect() as conn:
            hist_count = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM policy_med_kg_edges
                    WHERE patient_id = ? AND subject_id = ? AND predicate = 'active_medication_order'
                      AND superseded_by IS NOT NULL
                    """,
                    (patient_id, rx_subject),
                ).fetchone()[0]
            )

        if not active:
            return MedReconciliationDelta(
                patient_id=patient_id,
                rxnorm_ingredient=observation.rxnorm_ingredient,
                status="UNORDERED_DRUG",
                observed_dose_mg=observation.dose_mg,
                active_dose_mg=None,
                superseded_chain_length=hist_count,
                clinical_risk_note=(
                    f"Patient holds {observation.drug_display_name} {observation.dose_mg}mg "
                    "which is NOT on the active discharge medication list."
                ),
                requires_clinician_escalation=True,
            )

        active_edge = active[0]
        active_dose = float(active_edge["object"]["dose_mg"])
        active_valid_from = _from_iso(active_edge["valid_from"])
        if abs(active_dose - observation.dose_mg) > 0.01:
            return MedReconciliationDelta(
                patient_id=patient_id,
                rxnorm_ingredient=observation.rxnorm_ingredient,
                status="STALE_BOTTLE_DOSE_CONFLICT",
                observed_dose_mg=observation.dose_mg,
                active_dose_mg=active_dose,
                active_valid_from=active_valid_from,
                superseded_chain_length=hist_count,
                clinical_risk_note=(
                    f"MEDICATION RECONCILIATION CONFLICT: Bottle in camera shows "
                    f"{observation.dose_mg}mg, but active clinical order (effective "
                    f"{active_edge['valid_from']}) is {active_dose}mg "
                    f"(superseded {hist_count} time(s)). Escalate to nurse before next dose."
                ),
                requires_clinician_escalation=True,
            )

        return MedReconciliationDelta(
            patient_id=patient_id,
            rxnorm_ingredient=observation.rxnorm_ingredient,
            status="MATCH",
            observed_dose_mg=observation.dose_mg,
            active_dose_mg=active_dose,
            active_valid_from=active_valid_from,
            superseded_chain_length=hist_count,
            clinical_risk_note="Physical bottle matches active discharge medication order.",
            requires_clinician_escalation=False,
        )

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
        ts = created_at or datetime.now(UTC)
        emb = embed_clinical_text(content_text).tobytes()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_memories (
                    memory_id, patient_id, category, content_text, metadata_json,
                    embedding_blob, salience_score, created_at, expires_at, archived
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    mem_id,
                    patient_id,
                    category,
                    content_text,
                    json.dumps(metadata or {}),
                    emb,
                    salience_score,
                    _to_iso(ts),
                    _to_iso(expires_at),
                ),
            )
        return mem_id

    def store_media_blob(self, patient_id: str, media_kind: str, payload: bytes) -> str:
        blob_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patient_media_blobs (blob_id, patient_id, media_kind, payload_bytes, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (blob_id, patient_id, media_kind, payload, _to_iso(datetime.now(UTC))),
            )
        return blob_id

    def search_episodic(
        self, patient_id: str, query: str, *, top_k: int = 5
    ) -> list[dict[str, Any]]:
        q_vec = embed_clinical_text(query)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, category, content_text, metadata_json, embedding_blob,
                       salience_score, created_at
                FROM episodic_memories
                WHERE patient_id = ? AND archived = 0
                """,
                (patient_id,),
            ).fetchall()
        if not rows:
            return []

        # Vectorized BLAS batch cosine similarity weighted by memory salience
        mat = np.vstack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in rows])
        sims = mat @ q_vec
        salience = np.asarray([float(r["salience_score"]) for r in rows], dtype=np.float32)
        scores = sims * (0.7 + 0.3 * salience)
        top_indices = np.argsort(-scores)[:top_k]

        return [
            {
                "memory_id": rows[int(idx)]["memory_id"],
                "category": rows[int(idx)]["category"],
                "content_text": rows[int(idx)]["content_text"],
                "metadata": json.loads(rows[int(idx)]["metadata_json"]),
                "score": round(float(scores[int(idx)]), 4),
                "created_at": rows[int(idx)]["created_at"],
            }
            for idx in top_indices
        ]

    def sweep_ttl_and_consolidate(self, now: datetime | None = None) -> ConsolidationReport:
        """Hard-expire TTL edges, decay episodic salience, and consolidate procedural playbooks."""
        ts = now or datetime.now(UTC)
        ts_iso = _to_iso(ts)
        expired_ttl = 0
        decayed = 0
        archived = 0
        playbooks_upserted = 0

        with self._connect() as conn:
            # 1. Hard-expire TTL edges (e.g., 14-day visiting nurse auth / temporary watch)
            cur = conn.execute(
                """
                UPDATE policy_med_kg_edges
                SET valid_to = COALESCE(valid_to, expires_at),
                    invalidated_at = COALESCE(invalidated_at, ?)
                WHERE expires_at IS NOT NULL AND expires_at <= ?
                  AND valid_to IS NULL AND tombstoned_at IS NULL
                """,
                (ts_iso, ts_iso),
            )
            expired_ttl = cur.rowcount

            # 2. Ebbinghaus salience decay on episodic memories
            rows = conn.execute(
                "SELECT memory_id, patient_id, category, content_text, salience_score, created_at "
                "FROM episodic_memories WHERE archived = 0"
            ).fetchall()
            grouped: dict[tuple[str, str], list[str]] = {}
            for r in rows:
                created = _from_iso(r["created_at"]) or ts
                age_days = max(0.0, (ts - created).total_seconds() / 86400.0)
                new_salience = round(float(r["salience_score"]) * math.exp(-0.08 * age_days), 4)
                is_archive = 1 if new_salience < 0.25 else 0
                conn.execute(
                    "UPDATE episodic_memories SET salience_score = ?, archived = ? WHERE memory_id = ?",
                    (new_salience, is_archive, r["memory_id"]),
                )
                decayed += 1
                archived += is_archive
                grouped.setdefault((r["patient_id"], r["category"]), []).append(r["content_text"])

            # 3. Consolidate recurring clinical/communication patterns (>=2 episodes) into Procedural Playbooks
            for (pid, cat), texts in grouped.items():
                if len(texts) >= 2:
                    summary = synthesize_procedural_playbook(cat, texts)
                    conn.execute(
                        """
                        INSERT INTO procedural_playbooks (
                            playbook_id, patient_id, pattern_key, summary_text,
                            evidence_count, success_rate, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 1.0, ?)
                        ON CONFLICT(patient_id, pattern_key) DO UPDATE SET
                            summary_text = excluded.summary_text,
                            evidence_count = excluded.evidence_count,
                            updated_at = excluded.updated_at
                        """,
                        (str(uuid.uuid4()), pid, cat, summary, len(texts), ts_iso),
                    )
                    playbooks_upserted += 1

        return ConsolidationReport(
            expired_ttl_edges=expired_ttl,
            decayed_episodes=decayed,
            archived_low_salience=archived,
            playbooks_upserted=playbooks_upserted,
        )

    def get_procedural_playbooks(self, patient_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT pattern_key, summary_text, evidence_count, success_rate, updated_at "
                "FROM procedural_playbooks WHERE patient_id = ? ORDER BY evidence_count DESC",
                (patient_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def hipaa_dual_retention_erase(
        self, patient_id: str, *, reason: str = "patient_privacy_revocation"
    ) -> HIPAAErasureReceipt:
        """HIPAA Dual-Retention Erasure:
        - Hard-deletes raw audio/camera media blobs, episodic transcripts/vectors, and PII_ERASABLE KG facts.
        - Preserves pseudonymized immutable 6-year clinical audit tombstones for HIPAA_STATUTORY_LOCK facts.
        """
        now = datetime.now(UTC)
        pseudonym = compute_hipaa_pseudonym(patient_id)
        retention_until = now + timedelta(days=365 * 6)

        with self._connect() as conn:
            # 1. Preserve pseudonymized statutory tombstones before tombstoning KG rows
            locked_rows = conn.execute(
                """
                SELECT subject_id, predicate, valid_from, valid_to
                FROM policy_med_kg_edges
                WHERE patient_id = ? AND retention_class = 'HIPAA_STATUTORY_LOCK'
                  AND tombstoned_at IS NULL
                """,
                (patient_id,),
            ).fetchall()
            for r in locked_rows:
                conn.execute(
                    """
                    INSERT INTO hipaa_statutory_tombstones (
                        tombstone_id, patient_pseudonym, action_type,
                        clinical_summary, retention_until, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        pseudonym,
                        "STATUTORY_CLINICAL_RECORD_PRESERVED",
                        f"subject={r['subject_id']}|predicate={r['predicate']}|window={r['valid_from']}..{r['valid_to']}",
                        _to_iso(retention_until),
                        _to_iso(now),
                    ),
                )

            # Tombstone locked KG rows AND replace direct patient_id with keyed pseudonym so 0 raw MRNs remain
            conn.execute(
                """
                UPDATE policy_med_kg_edges
                SET patient_id = ?, tombstoned_at = ?, object_json = '{"redacted": true}'
                WHERE patient_id = ? AND retention_class = 'HIPAA_STATUTORY_LOCK'
                """,
                (pseudonym, _to_iso(now), patient_id),
            )

            # 2. Hard-delete PII_ERASABLE KG facts, episodic memories, and media blobs
            purged_kg = conn.execute(
                "DELETE FROM policy_med_kg_edges WHERE patient_id = ? AND retention_class = 'PII_ERASABLE'",
                (patient_id,),
            ).rowcount
            purged_ep = conn.execute(
                "DELETE FROM episodic_memories WHERE patient_id = ?",
                (patient_id,),
            ).rowcount
            purged_media = conn.execute(
                "DELETE FROM patient_media_blobs WHERE patient_id = ?",
                (patient_id,),
            ).rowcount
            conn.execute("DELETE FROM procedural_playbooks WHERE patient_id = ?", (patient_id,))

            # Always write at least one erasure audit tombstone
            conn.execute(
                """
                INSERT INTO hipaa_statutory_tombstones (
                    tombstone_id, patient_pseudonym, action_type,
                    clinical_summary, retention_until, created_at
                ) VALUES (?, ?, 'HIPAA_ERASURE_AUDIT', ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    pseudonym,
                    f"reason={reason}|purged_kg={purged_kg}|purged_ep={purged_ep}|purged_media={purged_media}",
                    _to_iso(retention_until),
                    _to_iso(now),
                ),
            )

            tombstone_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM hipaa_statutory_tombstones WHERE patient_pseudonym = ?",
                    (pseudonym,),
                ).fetchone()[0]
            )

        return HIPAAErasureReceipt(
            patient_id=patient_id,
            patient_pseudonym=pseudonym,
            purged_kg_pii_edges=purged_kg,
            purged_episodic_records=purged_ep,
            purged_media_blobs=purged_media,
            preserved_statutory_tombstones=tombstone_count,
            erased_at=now,
        )

    def count_residual_pii(self, patient_id: str) -> dict[str, int]:
        """Audit verification helper confirming 0 residual active PII/media after erasure."""
        with self._connect() as conn:
            kg_active = int(
                conn.execute(
                    "SELECT COUNT(*) FROM policy_med_kg_edges WHERE patient_id = ? AND tombstoned_at IS NULL",
                    (patient_id,),
                ).fetchone()[0]
            )
            episodic = int(
                conn.execute(
                    "SELECT COUNT(*) FROM episodic_memories WHERE patient_id = ?",
                    (patient_id,),
                ).fetchone()[0]
            )
            media = int(
                conn.execute(
                    "SELECT COUNT(*) FROM patient_media_blobs WHERE patient_id = ?",
                    (patient_id,),
                ).fetchone()[0]
            )
        return {"active_kg_edges": kg_active, "episodic_memories": episodic, "media_blobs": media}

    def list_patients_with_refill_gap(
        self, *, max_days_remaining: int = 3, now: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Identify active medications approaching a refill gap for proactive cron outreach."""
        ts = _to_iso(now or datetime.now(UTC))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT patient_id, subject_id, object_json, valid_from
                FROM policy_med_kg_edges
                WHERE predicate = 'active_medication_order'
                  AND valid_to IS NULL AND invalidated_at IS NULL AND tombstoned_at IS NULL
                  AND (expires_at IS NULL OR expires_at > ?)
                """,
                (ts,),
            ).fetchall()
        hits: list[dict[str, Any]] = []
        for r in rows:
            obj = json.loads(r["object_json"])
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
