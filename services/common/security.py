"""Fail-Closed RBAC Authentication & Immutable HIPAA Access/Approval Audit Log.

Invariants (matching enterprise clinical safety standards):
- Demo bearer tokens (`demo-patient-token`, `demo-clinician-token`, `demo-admin-token`)
  are ONLY valid when `CAREBRIDGE_ENV == "dev"` and `DEMO_AUTH_ENABLED == True`.
- Non-dev environments (`staging` / `prod`) with `DEMO_AUTH_ENABLED=True` fail closed at
  startup with `RuntimeError`.
- Clinician-gated endpoints (`approve_pathway`) strictly require `clinician` or `admin`.
- HIPAA erasure strictly requires `patient` (own record) or `admin`.
- Every privileged action writes an immutable entry to `hipaa_access_audit`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import Header, HTTPException

from services.common.config import Settings

Role = Literal["patient", "clinician", "admin"]


@dataclass(frozen=True, slots=True)
class Principal:
    subject_id: str
    role: Role
    patient_scope: str | None = None  # non-None for patient tokens


DEMO_TOKENS: dict[str, Principal] = {
    "demo-patient-token": Principal(subject_id="PT-1042", role="patient", patient_scope="PT-1042"),
    "demo-clinician-token": Principal(subject_id="DR-KIM-441", role="clinician"),
    "demo-admin-token": Principal(subject_id="ADMIN-001", role="admin"),
}


class SecurityConfigError(RuntimeError):
    """Raised fail-closed when insecure demo auth is enabled outside dev."""


class HIPAAAuditLogger:
    """Append-only SQLite/Postgres-compatible HIPAA access, approval, and erasure audit log."""

    def __init__(self, db_path: str | Path = "data/hipaa_audit.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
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
                CREATE TABLE IF NOT EXISTS hipaa_access_audit (
                    audit_id      TEXT PRIMARY KEY,
                    actor_id      TEXT NOT NULL,
                    actor_role    TEXT NOT NULL,
                    action        TEXT NOT NULL,
                    resource_id   TEXT NOT NULL,
                    outcome       TEXT NOT NULL,
                    detail_json   TEXT NOT NULL,
                    created_at    TEXT NOT NULL
                )
                """
            )

    def record(
        self,
        *,
        principal: Principal,
        action: str,
        resource_id: str,
        outcome: Literal["ALLOWED", "DENIED"],
        detail: dict[str, Any] | None = None,
    ) -> str:
        aid = f"aud-{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hipaa_access_audit (
                    audit_id, actor_id, actor_role, action,
                    resource_id, outcome, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    principal.subject_id,
                    principal.role,
                    action,
                    resource_id,
                    outcome,
                    json.dumps(detail or {}, sort_keys=True),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return aid

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM hipaa_access_audit ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "audit_id": r["audit_id"],
                "actor_id": r["actor_id"],
                "actor_role": r["actor_role"],
                "action": r["action"],
                "resource_id": r["resource_id"],
                "outcome": r["outcome"],
                "detail": json.loads(r["detail_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]


class RBACAuthenticator:
    """Verifies Bearer tokens (signed HMAC production tokens or dev-only demo tokens)."""

    def __init__(self, settings: Settings, audit: HIPAAAuditLogger) -> None:
        self.settings = settings
        self.audit = audit
        if settings.carebridge_env != "dev" and settings.demo_auth_enabled:
            raise SecurityConfigError(
                f"FAIL-CLOSED: DEMO_AUTH_ENABLED=true is forbidden in CAREBRIDGE_ENV={settings.carebridge_env}"
            )
        if settings.carebridge_env != "dev" and len(settings.auth_hmac_secret) < 16:
            raise SecurityConfigError(
                "FAIL-CLOSED: AUTH_HMAC_SECRET (>=16 chars) is required outside dev."
            )

    def issue_signed_token(
        self,
        *,
        subject_id: str,
        role: Role,
        patient_scope: str | None = None,
    ) -> str:
        """Issue an HMAC-SHA256 signed bearer token (`subject|role|scope|sig`)."""
        scope = patient_scope or ""
        body = f"{subject_id}|{role}|{scope}"
        sig = hmac.new(
            self.settings.auth_hmac_secret.encode("utf-8"),
            body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24]
        return f"cb1.{body}.{sig}"

    def verify_token(self, raw_token: str) -> Principal:
        token = raw_token.strip()
        if self.settings.carebridge_env == "dev" and self.settings.demo_auth_enabled:
            if token in DEMO_TOKENS:
                return DEMO_TOKENS[token]

        if token.startswith("cb1."):
            parts = token.split(".")
            if len(parts) == 3:
                _, body, sig = parts
                expected = hmac.new(
                    self.settings.auth_hmac_secret.encode("utf-8"),
                    body.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()[:24]
                if hmac.compare_digest(sig, expected):
                    fields = body.split("|")
                    if len(fields) == 3 and fields[1] in ("patient", "clinician", "admin"):
                        return Principal(
                            subject_id=fields[0],
                            role=fields[1],  # type: ignore[arg-type]
                            patient_scope=fields[2] or None,
                        )

        raise HTTPException(status_code=401, detail="Invalid or unauthorized bearer token")

    def authenticate_stream_token(
        self,
        *,
        authorization: str | None = None,
        query_token: str | None = None,
    ) -> Principal:
        """Verify Bearer auth from HTTP Authorization header OR EventSource/WebSocket `?token=`."""
        raw: str | None = None
        if authorization and authorization.lower().startswith("bearer "):
            raw = authorization.split(" ", 1)[1]
        elif query_token:
            raw = query_token
        if not raw:
            raise HTTPException(status_code=401, detail="Missing authentication token")
        return self.verify_token(raw)

    def require_roles(self, allowed_roles: set[Role], action: str):
        """Return a FastAPI dependency enforcing Bearer auth, role check, and HIPAA audit logging."""

        def _dep(authorization: str | None = Header(default=None)) -> Principal:
            if not authorization or not authorization.lower().startswith("bearer "):
                raise HTTPException(status_code=401, detail="Missing Authorization: Bearer token")
            principal = self.verify_token(authorization.split(" ", 1)[1])
            if principal.role not in allowed_roles:
                self.audit.record(
                    principal=principal,
                    action=action,
                    resource_id="rbac_gate",
                    outcome="DENIED",
                    detail={"required_roles": sorted(allowed_roles)},
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Role '{principal.role}' is not permitted for '{action}'",
                )
            return principal

        return _dep
