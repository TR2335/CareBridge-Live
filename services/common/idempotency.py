"""Deterministic idempotency keys preventing duplicate clinical/portal orders across crashes."""

from __future__ import annotations

import hashlib


def make_order_idempotency_key(
    *,
    pathway_id: str,
    order_type: str,
    patient_id: str,
    item_code: str,
    cycle: str = "v1",
) -> str:
    """Generate a domain-separated SHA-256 idempotency key for portal order submission."""
    canonical = f"carebridge:order:v1|{pathway_id}|{order_type}|{patient_id}|{item_code}|{cycle}"
    return "cbk_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
