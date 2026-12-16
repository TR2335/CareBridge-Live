-- Production PostgreSQL 16 + pgvector schema for CareBridge Live Bi-Temporal Memory
-- Mirrors the exact invariants enforced in SQLite local/CI mode.

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policy_med_kg_edges (
    edge_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id       TEXT NOT NULL,
    subject_id       TEXT NOT NULL,
    predicate        TEXT NOT NULL,
    object_json      JSONB NOT NULL,
    is_single_valued BOOLEAN NOT NULL DEFAULT TRUE,
    confidence       REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    source_event_id  TEXT NOT NULL,
    valid_from       TIMESTAMPTZ NOT NULL,
    valid_to         TIMESTAMPTZ,
    ingested_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    invalidated_at   TIMESTAMPTZ,
    superseded_by    UUID REFERENCES policy_med_kg_edges(edge_id),
    expires_at       TIMESTAMPTZ,
    salience_score   REAL NOT NULL DEFAULT 1.0,
    last_accessed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    retention_class  TEXT NOT NULL DEFAULT 'PII_ERASABLE'
                     CHECK (retention_class IN ('PII_ERASABLE', 'HIPAA_STATUTORY_LOCK')),
    tombstoned_at    TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_single_fact
ON policy_med_kg_edges (patient_id, subject_id, predicate)
WHERE is_single_valued = TRUE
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
    memory_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id      TEXT NOT NULL,
    category        TEXT NOT NULL,
    content_text    TEXT NOT NULL,
    metadata_json   JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding       vector(128) NOT NULL,
    salience_score  REAL NOT NULL DEFAULT 1.0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at      TIMESTAMPTZ,
    archived        BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS procedural_playbooks (
    playbook_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id      TEXT NOT NULL,
    pattern_key     TEXT NOT NULL,
    summary_text    TEXT NOT NULL,
    evidence_count  INT NOT NULL DEFAULT 1,
    success_rate    REAL NOT NULL DEFAULT 1.0,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (patient_id, pattern_key)
);

CREATE TABLE IF NOT EXISTS hipaa_statutory_tombstones (
    tombstone_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_pseudonym   TEXT NOT NULL,
    action_type         TEXT NOT NULL,
    clinical_summary    TEXT NOT NULL,
    retention_until     TIMESTAMPTZ NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS patient_media_blobs (
    blob_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id      TEXT NOT NULL,
    media_kind      TEXT NOT NULL,
    payload_bytes   BYTEA NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
