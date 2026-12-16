"""Proactive Event-Driven Dispatcher (RPM / EHR Webhooks + Refill-Gap Cron Watchdog).

Implements deduplication by `event_id`, flap suppression cooldowns per `(patient_id, event_type)`,
automatic bi-temporal memory updates, and proactive pathway dispatch (<3s) without user prompts.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from services.common.schemas import RPMEvent
from services.memory_events.bitemporal_kg import BiTemporalClinicalMemory

PathwayLauncher = Callable[[RPMEvent, dict[str, Any]], Awaitable[str]]


@dataclass(slots=True)
class DispatchResult:
    event_id: str
    status: str  # "dispatched" | "memory_updated" | "deduplicated" | "flap_suppressed" | "erased"
    latency_ms: float
    pathway_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


class ProactiveEventBus:
    """Ingests RPM/EHR webhooks and cron triggers, updates bi-temporal KG, and launches pathways."""

    def __init__(
        self,
        memory: BiTemporalClinicalMemory,
        *,
        pathway_launcher: PathwayLauncher | None = None,
        flap_cooldown_seconds: float = 300.0,
    ) -> None:
        self.memory = memory
        self.pathway_launcher = pathway_launcher
        self.flap_cooldown_seconds = flap_cooldown_seconds
        self._seen_event_ids: set[str] = set()
        self._last_dispatch_ts: dict[tuple[str, str], datetime] = {}
        self.dispatch_log: list[DispatchResult] = []

    async def ingest(self, event: RPMEvent) -> DispatchResult:
        t0 = time.perf_counter()

        # 1. Strict event_id deduplication
        if event.event_id in self._seen_event_ids:
            res = DispatchResult(
                event_id=event.event_id,
                status="deduplicated",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self.dispatch_log.append(res)
            return res
        self._seen_event_ids.add(event.event_id)

        # 2. Handle HIPAA privacy revocation immediately (never suppressed)
        if event.event_type == "hipaa.privacy_revocation":
            receipt = self.memory.hipaa_dual_retention_erase(
                event.patient_id,
                reason=str(event.payload.get("reason", "patient_revocation")),
            )
            res = DispatchResult(
                event_id=event.event_id,
                status="erased",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail={
                    "pseudonym": receipt.patient_pseudonym,
                    "purged_kg": receipt.purged_kg_pii_edges,
                    "preserved_tombstones": receipt.preserved_statutory_tombstones,
                },
            )
            self.dispatch_log.append(res)
            return res

        # 3. Flap suppression for noisy RPM sensor spikes
        if event.event_type.startswith("rpm."):
            key = (event.patient_id, event.event_type)
            last_ts = self._last_dispatch_ts.get(key)
            if last_ts is not None and (
                (event.occurred_at - last_ts).total_seconds() < self.flap_cooldown_seconds
            ):
                res = DispatchResult(
                    event_id=event.event_id,
                    status="flap_suppressed",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                self.dispatch_log.append(res)
                return res
            self._last_dispatch_ts[key] = event.occurred_at

        # 4. Update Bi-Temporal Clinical KG according to event semantics
        detail: dict[str, Any] = {}
        should_launch = False

        if event.event_type == "ehr.med_order_updated":
            rxnorm = str(event.payload["rxnorm_ingredient"]).lower()
            up = self.memory.upsert_fact(
                patient_id=event.patient_id,
                subject_id=f"rxnorm:{rxnorm}",
                predicate="active_medication_order",
                object_value={
                    "drug_name": event.payload.get("drug_name", rxnorm),
                    "dose_mg": float(event.payload["dose_mg"]),
                    "frequency": event.payload.get("frequency", "daily"),
                    "days_supply_remaining": event.payload.get("days_supply_remaining", 30),
                },
                source_event_id=event.event_id,
                valid_from=event.occurred_at,
                retention_class="HIPAA_STATUTORY_LOCK",
            )
            detail = {
                "edge_id": up.edge_id,
                "superseded_edge_id": up.superseded_edge_id,
                "conflict_resolved": up.conflict_resolved,
            }
        elif event.event_type == "ehr.lab_potassium_critical":
            up = self.memory.upsert_fact(
                patient_id=event.patient_id,
                subject_id="lab:potassium",
                predicate="latest_serum_potassium",
                object_value={
                    "value_meq_l": float(event.payload["potassium_meq_l"]),
                    "creatinine_mg_dl": event.payload.get("creatinine_mg_dl"),
                },
                source_event_id=event.event_id,
                valid_from=event.occurred_at,
                retention_class="HIPAA_STATUTORY_LOCK",
            )
            detail = {"edge_id": up.edge_id}
            should_launch = True
        elif event.event_type == "ehr.patient_discharged":
            exp = event.occurred_at + timedelta(days=int(event.payload.get("pathway_days", 30)))
            self.memory.upsert_fact(
                patient_id=event.patient_id,
                subject_id="care_plan:post_discharge",
                predicate="discharge_enrollment",
                object_value={
                    "readmission_risk": float(event.payload.get("readmission_risk", 0.5)),
                    "diagnosis": event.payload.get("diagnosis", "Heart Failure"),
                },
                source_event_id=event.event_id,
                valid_from=event.occurred_at,
                expires_at=exp,
                retention_class="HIPAA_STATUTORY_LOCK",
            )
            should_launch = float(event.payload.get("readmission_risk", 0.0)) >= 0.5
        elif event.event_type in (
            "rpm.weight_spike",
            "rpm.cgm_hypoglycemia",
            "rpm.spo2_drop",
            "cron.refill_gap_watchdog",
        ):
            self.memory.add_episodic_memory(
                patient_id=event.patient_id,
                category=event.event_type,
                content_text=f"Proactive clinical trigger {event.event_type}: {event.payload}",
                metadata=event.payload,
                created_at=event.occurred_at,
            )
            should_launch = True

        pathway_id: str | None = None
        if should_launch and self.pathway_launcher is not None:
            pathway_id = await self.pathway_launcher(event, detail)
            status = "dispatched"
        else:
            status = "dispatched" if should_launch else "memory_updated"

        res = DispatchResult(
            event_id=event.event_id,
            status=status,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            pathway_id=pathway_id,
            detail=detail,
        )
        self.dispatch_log.append(res)
        return res

    async def run_refill_gap_watchdog(
        self, *, max_days_remaining: int = 3, now: datetime | None = None
    ) -> list[DispatchResult]:
        """Scheduled cron watchdog proactively detecting imminent medication refill gaps."""
        ts = now or datetime.now(UTC)
        gaps = self.memory.list_patients_with_refill_gap(
            max_days_remaining=max_days_remaining, now=ts
        )
        results: list[DispatchResult] = []
        for g in gaps:
            evt = RPMEvent(
                event_id=f"cron-refill-{g['patient_id']}-{g['rxnorm']}-{int(ts.timestamp())}",
                event_type="cron.refill_gap_watchdog",
                patient_id=g["patient_id"],
                occurred_at=ts,
                payload=g,
            )
            results.append(await self.ingest(evt))
        return results
